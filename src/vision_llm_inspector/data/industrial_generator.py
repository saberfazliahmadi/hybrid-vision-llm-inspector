"""Seeded procedural generator for machined aluminium plate inspection images.

Every image contains the same CAD-defined features so that classical CV can verify
them deterministically:

* a milled rectangular plate border (straight lines -> Hough line transform),
* four drilled mounting holes at known reference coordinates (-> Hough circles),
* four distinct, asymmetric high-contrast corner fiducials (-> SIFT + RANSAC).

Four inspection classes are synthesised on top of a brushed-metal texture with a
directional lighting gradient: ``pass_ok``, ``surface_scratch``, ``pit_corrosion``
and ``geometric_defect``. Factory conditions (salt-and-pepper sensor noise, pose
misalignment and illumination drift) are injected by dedicated helpers.

All arithmetic happens in ``float64`` and results are clipped back to ``uint8``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

CLASS_NAMES: tuple[str, ...] = ("pass_ok", "surface_scratch", "pit_corrosion", "geometric_defect")

_BACKGROUND_LEVEL = 34.0
_PLATE_LEVEL = 168.0
_PLATE_MARGIN = 0.08
_HOLE_REL_CENTERS: tuple[tuple[float, float], ...] = (
    (0.27, 0.27),
    (0.73, 0.27),
    (0.27, 0.73),
    (0.73, 0.73),
)
_HOLE_REL_RADIUS = 0.055
_FIDUCIAL_REL_CENTERS: tuple[tuple[float, float], ...] = (
    (0.15, 0.15),
    (0.85, 0.15),
    (0.15, 0.85),
    (0.85, 0.85),
)
_FIDUCIAL_REL_SIZE = 0.075
# Four mutually distinct, rotation-asymmetric 3x3 binary patterns.
_FIDUCIAL_PATTERNS: tuple[NDArray[np.int_], ...] = (
    np.array([[1, 0, 1], [0, 1, 1], [1, 0, 0]]),
    np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]),
    np.array([[0, 1, 1], [1, 1, 0], [1, 0, 1]]),
    np.array([[1, 0, 0], [1, 1, 1], [0, 1, 0]]),
)
_RGB_TINT = np.array([0.985, 1.0, 1.025])


@dataclass
class PartSample:
    """A single generated inspection image with full ground truth.

    Attributes:
        image: RGB ``uint8`` image of shape ``(H, W, 3)``.
        label: Integer class index into :data:`CLASS_NAMES`.
        class_name: Human readable class name.
        defect_mask: Boolean ground-truth defect mask ``(H, W)``.
        hole_centers: ``(4, 2)`` array of ``(x, y)`` hole centres in image coordinates.
        hole_radius: Nominal hole radius in pixels.
        transform: ``3x3`` matrix mapping reference coordinates to image coordinates.
        defect_subtype: Fine-grained defect description.
        conditions: Injected factory conditions (noise, pose, drift parameters).
    """

    image: NDArray[np.uint8]
    label: int
    class_name: str
    defect_mask: NDArray[np.bool_]
    hole_centers: NDArray[np.float64]
    hole_radius: float
    transform: NDArray[np.float64]
    defect_subtype: str = "none"
    conditions: dict[str, Any] = field(default_factory=dict)


def _to_uint8(image: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Round and clip a floating point image into the ``uint8`` range."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _gray_to_rgb(gray: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Convert a float grayscale plate image to a slightly tinted RGB ``uint8`` image."""
    rgb = gray[..., None].astype(np.float64) * _RGB_TINT[None, None, :]
    return _to_uint8(rgb)


def add_salt_pepper(
    image: NDArray[np.uint8], amount: float, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Inject salt-and-pepper sensor noise.

    Args:
        image: ``uint8`` grayscale or RGB image.
        amount: Fraction of pixels corrupted (half salt, half pepper).
        rng: Random generator for reproducibility.

    Returns:
        A noisy copy of ``image``.
    """
    noisy = image.copy()
    h, w = image.shape[:2]
    n = int(round(amount * h * w))
    if n == 0:
        return noisy
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    values = np.where(rng.random(n) < 0.5, 0, 255).astype(np.uint8)
    noisy[ys, xs] = values[:, None] if image.ndim == 3 else values
    return noisy


def misalignment_matrix(
    size: tuple[int, int], angle_deg: float, shift_xy: tuple[float, float]
) -> NDArray[np.float64]:
    """Build the ``3x3`` rigid transform used by :func:`apply_misalignment`.

    Args:
        size: Image ``(height, width)``.
        angle_deg: Rotation about the image centre in degrees (counter-clockwise).
        shift_xy: Translation ``(dx, dy)`` in pixels applied after rotation.

    Returns:
        Homogeneous matrix mapping reference pixel coordinates to warped coordinates.
    """
    h, w = size
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    affine = cv2.getRotationMatrix2D(center, angle_deg, 1.0).astype(np.float64)
    affine[0, 2] += shift_xy[0]
    affine[1, 2] += shift_xy[1]
    return np.vstack([affine, [0.0, 0.0, 1.0]])


def apply_misalignment(
    image: NDArray[np.uint8],
    angle_deg: float,
    shift_xy: tuple[float, float],
    border_value: float = _BACKGROUND_LEVEL,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Rotate and translate an image to simulate fixture/pose misalignment.

    Args:
        image: Input image (``uint8``, grayscale or RGB, or boolean mask as ``uint8``).
        angle_deg: Rotation in degrees (the dataset uses up to +-15 deg).
        shift_xy: Pixel translation (the dataset uses up to +-12 px).
        border_value: Fill value for pixels moved in from outside the frame.
        interpolation: OpenCV interpolation flag.

    Returns:
        Tuple of the warped image and the ``3x3`` reference->image transform.
    """
    matrix = misalignment_matrix(image.shape[:2], angle_deg, shift_xy)
    border = (border_value,) * 3 if image.ndim == 3 else border_value
    warped = cv2.warpAffine(
        image,
        matrix[:2],
        (image.shape[1], image.shape[0]),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )
    return warped, matrix


def apply_illumination_drift(
    image: NDArray[np.uint8],
    gain: float = 1.0,
    bias: float = 0.0,
    gradient_strength: float = 0.0,
    gradient_angle_deg: float = 0.0,
) -> NDArray[np.uint8]:
    """Simulate camera exposure drift and uneven lighting.

    The model is ``I' = gain * I * (1 + g * ramp) + bias`` where ``ramp`` is a
    linear ramp in ``[-0.5, 0.5]`` along ``gradient_angle_deg``.

    Args:
        image: ``uint8`` image.
        gain: Global multiplicative gain.
        bias: Global additive offset in grey levels.
        gradient_strength: Relative strength ``g`` of the lighting ramp.
        gradient_angle_deg: Direction of the lighting ramp.

    Returns:
        Drifted ``uint8`` image.
    """
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    theta = np.deg2rad(gradient_angle_deg)
    ramp = (xx / max(w - 1, 1) - 0.5) * np.cos(theta) + (yy / max(h - 1, 1) - 0.5) * np.sin(theta)
    factor = gain * (1.0 + gradient_strength * ramp)
    img = image.astype(np.float64)
    if img.ndim == 3:
        factor = factor[..., None]
    return _to_uint8(img * factor + bias)


class IndustrialPartGenerator:
    """Deterministic generator of machined aluminium plate inspection images.

    Args:
        size: Square image side length in pixels (128 for training, 256 for demos).
        seed: Base seed; every sample derives its own independent stream from it.
    """

    def __init__(self, size: int = 128, seed: int = 0) -> None:
        if size < 64:
            raise ValueError("size must be >= 64 for the geometric features to be resolvable")
        self.size = int(size)
        self.seed = int(seed)

    # ------------------------------------------------------------------ geometry
    @property
    def hole_radius(self) -> float:
        """Nominal mounting hole radius in pixels."""
        return _HOLE_REL_RADIUS * self.size

    def reference_hole_centers(self) -> NDArray[np.float64]:
        """Return the ``(4, 2)`` CAD reference ``(x, y)`` hole centres in pixels."""
        return np.array(_HOLE_REL_CENTERS, dtype=np.float64) * (self.size - 1)

    def reference_fiducial_centers(self) -> NDArray[np.float64]:
        """Return the ``(4, 2)`` reference ``(x, y)`` fiducial centres in pixels."""
        return np.array(_FIDUCIAL_REL_CENTERS, dtype=np.float64) * (self.size - 1)

    def plate_bounds(self) -> tuple[int, int]:
        """Return the inclusive ``(lo, hi)`` pixel bounds of the square plate."""
        lo = int(round(_PLATE_MARGIN * self.size))
        return lo, self.size - 1 - lo

    def design_feature_mask(self, dilation_px: int | None = None) -> NDArray[np.bool_]:
        """Mask of CAD features (holes, fiducials, plate edge) that are *expected* contrast.

        Used to suppress designed geometry from anomaly saliency.

        Args:
            dilation_px: Safety margin; defaults to ``2% of size + 2`` pixels.

        Returns:
            Boolean mask of shape ``(size, size)``.
        """
        s = self.size
        margin = int(round(0.02 * s + 2)) if dilation_px is None else dilation_px
        mask = np.zeros((s, s), dtype=bool)
        yy, xx = np.mgrid[0:s, 0:s]
        r = self.hole_radius * 1.35 + margin
        for cx, cy in self.reference_hole_centers():
            mask |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
        half = _FIDUCIAL_REL_SIZE * s / 2 + margin
        for cx, cy in self.reference_fiducial_centers():
            mask |= (np.abs(xx - cx) <= half) & (np.abs(yy - cy) <= half)
        lo, hi = self.plate_bounds()
        edge = margin + int(round(0.035 * s)) + 2
        inner = (xx >= lo + edge) & (xx <= hi - edge) & (yy >= lo + edge) & (yy <= hi - edge)
        mask |= ~inner
        return mask

    # ------------------------------------------------------------------ rendering
    def _rng(self, *keys: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, *keys]))

    def _base_plate(self, rng: np.random.Generator, neutral: bool = False) -> NDArray[np.float64]:
        """Render the defect-free plate (float64 grey levels)."""
        s = self.size
        scale = s / 128.0
        img = np.full((s, s), _BACKGROUND_LEVEL, dtype=np.float64)
        lo, hi = self.plate_bounds()

        # Brushed texture: white noise smoothed strongly along x -> horizontal streaks.
        streaks = ndimage.gaussian_filter(rng.standard_normal((s, s)), sigma=(0.35, 7.0 * scale))
        streaks /= streaks.std() + 1e-12
        fine = ndimage.gaussian_filter(rng.standard_normal((s, s)), sigma=0.6)
        fine /= fine.std() + 1e-12
        plate = _PLATE_LEVEL + 7.0 * streaks + 1.8 * fine

        # Directional lighting gradient.
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
        angle = 0.6 if neutral else rng.uniform(0.0, np.pi)
        strength = 0.10 if neutral else rng.uniform(0.06, 0.14)
        ramp = (xx / (s - 1) - 0.5) * np.cos(angle) + (yy / (s - 1) - 0.5) * np.sin(angle)
        plate *= 1.0 + strength * ramp

        img[lo : hi + 1, lo : hi + 1] = plate[lo : hi + 1, lo : hi + 1]

        # Milled chamfer line inset from the plate edge.
        inset = int(round(0.035 * s))
        thick = max(1, int(round(scale)))
        cv2.rectangle(
            img,
            (lo + inset, lo + inset),
            (hi - inset, hi - inset),
            color=_PLATE_LEVEL - 48.0,
            thickness=thick,
            lineType=cv2.LINE_AA,
        )

        for cx, cy in self.reference_hole_centers():
            self._draw_hole(img, (cx, cy), self.hole_radius, self.hole_radius)
        for idx, (cx, cy) in enumerate(self.reference_fiducial_centers()):
            self._draw_fiducial(img, (cx, cy), _FIDUCIAL_PATTERNS[idx])
        return img

    def _draw_hole(
        self,
        img: NDArray[np.float64],
        center: tuple[float, float],
        rx: float,
        ry: float,
        angle_rad: float = 0.0,
    ) -> None:
        """Draw a drilled hole (dark bore + bright machined rim) in place."""
        s = self.size
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
        dx, dy = xx - center[0], yy - center[1]
        c, si = np.cos(angle_rad), np.sin(angle_rad)
        u, v = dx * c + dy * si, -dx * si + dy * c
        rho = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
        rim_width = max(1.2, 0.18 * min(rx, ry)) / min(rx, ry)
        rim = (rho >= 1.0) & (rho < 1.0 + rim_width)
        img[rim] = 222.0
        bore = rho < 1.0
        img[bore] = 26.0 + 10.0 * rho[bore]

    def _draw_fiducial(
        self, img: NDArray[np.float64], center: tuple[float, float], pattern: NDArray[np.int_]
    ) -> None:
        """Draw a high-contrast 3x3 binary fiducial marker with a dark frame."""
        size = _FIDUCIAL_REL_SIZE * self.size
        cell = size / 3.0
        x0, y0 = center[0] - size / 2.0, center[1] - size / 2.0
        frame = max(1.0, 0.12 * cell)
        xa, ya = int(round(x0 - frame)), int(round(y0 - frame))
        xb, yb = int(round(x0 + size + frame)), int(round(y0 + size + frame))
        img[ya:yb, xa:xb] = 18.0
        for r in range(3):
            for col in range(3):
                if pattern[r, col]:
                    ys, xs = int(round(y0 + r * cell)), int(round(x0 + col * cell))
                    ye, xe = int(round(y0 + (r + 1) * cell)), int(round(x0 + (col + 1) * cell))
                    img[ys:ye, xs:xe] = 246.0

    # ------------------------------------------------------------------ defects
    def _interior_point(self, rng: np.random.Generator, lo: float, hi: float) -> NDArray:
        return rng.uniform(lo, hi, size=2) * (self.size - 1)

    def _add_scratch(
        self, img: NDArray[np.float64], rng: np.random.Generator
    ) -> tuple[NDArray[np.bool_], str]:
        s = self.size
        scale = s / 128.0
        p0 = self._interior_point(rng, 0.33, 0.67)
        length = rng.uniform(0.28, 0.5) * s
        theta = rng.uniform(0, np.pi)
        direction = np.array([np.cos(theta), np.sin(theta)])
        p2 = p0 + direction * length
        p0 = p0 - direction * length * 0.35
        p2 = p2 - direction * length * 0.35
        normal = np.array([-direction[1], direction[0]])
        curved = rng.random() < 0.5
        bend = rng.uniform(-0.25, 0.25) * length if curved else 0.0
        p1 = (p0 + p2) / 2 + normal * bend
        t = np.linspace(0.0, 1.0, 200)[:, None]
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
        lo, hi = self.plate_bounds()
        pts = np.clip(pts, lo + 0.06 * s, hi - 0.06 * s)
        canvas = np.zeros((s, s), dtype=np.float64)
        width = max(1, int(round(rng.uniform(1.0, 1.8) * scale)))
        cv2.polylines(
            canvas,
            [np.round(pts * 16).astype(np.int32)],
            isClosed=False,
            color=1.0,
            thickness=width,
            lineType=cv2.LINE_AA,
            shift=4,
        )
        canvas = np.clip(canvas, 0.0, 1.0)
        bright = rng.random() < 0.6
        amp = rng.uniform(65.0, 90.0)
        img += (amp if bright else -amp) * canvas
        subtype = ("curved" if curved else "linear") + ("_bright" if bright else "_dark")
        return canvas > 0.25, subtype

    def _add_corrosion(
        self, img: NDArray[np.float64], rng: np.random.Generator
    ) -> tuple[NDArray[np.bool_], str]:
        s = self.size
        center = self._interior_point(rng, 0.36, 0.64)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
        field_ = ndimage.gaussian_filter(rng.standard_normal((s, s)), sigma=1.2 * s / 128.0)
        field_ /= field_.std() + 1e-12
        mask = np.zeros((s, s), dtype=bool)
        n_blobs = int(rng.integers(5, 12))
        for _ in range(n_blobs):
            offset = rng.normal(0.0, 0.055 * s, size=2)
            c = center + offset
            r = rng.uniform(0.012, 0.032) * s
            dist = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2)
            mask |= dist + 0.35 * r * field_ < r
        soft = ndimage.gaussian_filter(mask.astype(np.float64), sigma=0.7 * s / 128.0)
        darkness = rng.uniform(0.38, 0.55)
        speckle = 1.0 + 0.12 * field_
        img *= 1.0 - (1.0 - darkness * speckle) * soft
        return soft > 0.3, f"{n_blobs}_pits"

    def _add_geometric(
        self, img: NDArray[np.float64], rng: np.random.Generator, texture_rng: np.random.Generator
    ) -> tuple[NDArray[np.bool_], str]:
        s = self.size
        subtype = ("missing_hole", "deformed_hole", "edge_chip")[int(rng.integers(0, 3))]
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
        if subtype in ("missing_hole", "deformed_hole"):
            idx = int(rng.integers(0, 4))
            cx, cy = self.reference_hole_centers()[idx]
            r = self.hole_radius
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            region = dist2 <= (1.45 * r) ** 2
            # Re-fill the hole area with plate texture (undrilled bore).
            streak = ndimage.gaussian_filter(
                texture_rng.standard_normal((s, s)), sigma=(0.35, 7.0 * s / 128.0)
            )
            streak /= streak.std() + 1e-12
            ring = (~region) & (dist2 <= (2.4 * r) ** 2) & (img > 90.0)
            local_level = float(np.median(img[ring])) if ring.any() else _PLATE_LEVEL
            img[region] = local_level + 7.0 * streak[region]
            if subtype == "deformed_hole":
                rx = r * rng.uniform(1.45, 1.75)
                ry = r * rng.uniform(0.45, 0.6)
                shift = rng.uniform(-0.6, 0.6, size=2) * r
                self._draw_hole(img, (cx + shift[0], cy + shift[1]), rx, ry, rng.uniform(0, np.pi))
                region = (xx - cx - shift[0]) ** 2 + (yy - cy - shift[1]) ** 2 <= (1.3 * rx) ** 2
            return region, f"{subtype}_{idx}"

        lo, hi = self.plate_bounds()
        side = int(rng.integers(0, 4))
        t = rng.uniform(0.38, 0.62) * (s - 1)
        depth = rng.uniform(0.07, 0.11) * s
        half_w = rng.uniform(0.06, 0.1) * s
        if side == 0:
            poly = [(t - half_w, lo - 2), (t + half_w, lo - 2), (t + 0.2 * half_w, lo + depth)]
        elif side == 1:
            poly = [(t - half_w, hi + 2), (t + half_w, hi + 2), (t - 0.2 * half_w, hi - depth)]
        elif side == 2:
            poly = [(lo - 2, t - half_w), (lo - 2, t + half_w), (lo + depth, t + 0.2 * half_w)]
        else:
            poly = [(hi + 2, t - half_w), (hi + 2, t + half_w), (hi - depth, t - 0.2 * half_w)]
        mask_u8 = np.zeros((s, s), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [np.round(np.array(poly)).astype(np.int32)], 1)
        region = mask_u8.astype(bool)
        img[region] = _BACKGROUND_LEVEL
        return region, f"edge_chip_side{side}"

    # ------------------------------------------------------------------ public API
    def golden_reference(self) -> NDArray[np.uint8]:
        """Return the clean, perfectly aligned golden reference template (RGB ``uint8``)."""
        rng = self._rng(999_999)
        return _gray_to_rgb(self._base_plate(rng, neutral=True))

    def generate(
        self,
        class_name: str | int,
        index: int = 0,
        *,
        misalign: bool | tuple[float, float, float] = False,
        noise: float = 0.0,
        drift: bool | tuple[float, float] = False,
    ) -> PartSample:
        """Generate one deterministic sample.

        Args:
            class_name: Class name or integer label.
            index: Sample index; ``(class, index, seed)`` fully determines the output.
            misalign: ``True`` for a random pose (+-15 deg, +-12 px at 128 px scale),
                or an explicit ``(angle_deg, dx, dy)`` tuple.
            noise: Salt-and-pepper corruption fraction (0 disables).
            drift: ``True`` for random illumination drift or explicit ``(gain, bias)``.

        Returns:
            A :class:`PartSample` with image and ground truth.
        """
        label = CLASS_NAMES.index(class_name) if isinstance(class_name, str) else int(class_name)
        if not 0 <= label < len(CLASS_NAMES):
            raise ValueError(f"unknown class {class_name!r}")
        rng = self._rng(label, index)
        texture_rng = self._rng(label, index, 1)
        img = self._base_plate(rng)
        mask = np.zeros((self.size, self.size), dtype=bool)
        subtype = "none"
        name = CLASS_NAMES[label]
        if name == "surface_scratch":
            mask, subtype = self._add_scratch(img, rng)
        elif name == "pit_corrosion":
            mask, subtype = self._add_corrosion(img, rng)
        elif name == "geometric_defect":
            mask, subtype = self._add_geometric(img, rng, texture_rng)
        img += rng.normal(0.0, 1.5, size=img.shape)
        image = _gray_to_rgb(img)

        conditions: dict[str, Any] = {}
        transform = np.eye(3)
        if misalign is not False:
            if misalign is True:
                scale = self.size / 128.0
                angle = float(rng.uniform(-15.0, 15.0))
                dx, dy = (float(v) for v in rng.uniform(-12.0, 12.0, size=2) * scale)
            else:
                angle, dx, dy = (float(v) for v in misalign)
            image, transform = apply_misalignment(image, angle, (dx, dy))
            mask_u8, _ = apply_misalignment(
                mask.astype(np.uint8),
                angle,
                (dx, dy),
                border_value=0,
                interpolation=cv2.INTER_NEAREST,
            )
            mask = mask_u8.astype(bool)
            conditions["misalignment"] = {"angle_deg": angle, "shift_px": [dx, dy]}
        if drift is not False:
            if drift is True:
                gain, bias = float(rng.uniform(0.8, 1.2)), float(rng.uniform(-18.0, 18.0))
            else:
                gain, bias = (float(v) for v in drift)
            grad = float(rng.uniform(0.0, 0.2))
            image = apply_illumination_drift(image, gain, bias, grad, float(rng.uniform(0, 360)))
            conditions["illumination_drift"] = {"gain": gain, "bias": bias, "gradient": grad}
        if noise > 0:
            image = add_salt_pepper(image, noise, rng)
            conditions["salt_pepper"] = noise

        ref_centers = self.reference_hole_centers()
        homog = np.hstack([ref_centers, np.ones((4, 1))]) @ transform.T
        return PartSample(
            image=image,
            label=label,
            class_name=name,
            defect_mask=mask,
            hole_centers=homog[:, :2],
            hole_radius=self.hole_radius,
            transform=transform,
            defect_subtype=subtype,
            conditions=conditions,
        )

    def generate_dataset(
        self,
        n_per_class: int,
        *,
        offset: int = 0,
        augment: bool = True,
        p_misalign: float = 0.6,
        p_noise: float = 0.3,
        p_drift: float = 0.5,
    ) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
        """Generate a balanced dataset.

        Args:
            n_per_class: Samples per class.
            offset: Index offset so train/test splits never share samples.
            augment: Randomly inject factory conditions.
            p_misalign: Probability of pose misalignment.
            p_noise: Probability of salt-and-pepper noise (1-3 % of pixels).
            p_drift: Probability of illumination drift.

        Returns:
            ``(X, y)`` with ``X`` of shape ``(N, H, W, 3)`` ``uint8`` and ``y`` ``int64``.
        """
        images: list[NDArray[np.uint8]] = []
        labels: list[int] = []
        for label in range(len(CLASS_NAMES)):
            for i in range(n_per_class):
                idx = offset + i
                aug_rng = self._rng(label, idx, 2)
                kwargs: dict[str, Any] = {}
                if augment:
                    kwargs["misalign"] = bool(aug_rng.random() < p_misalign)
                    kwargs["noise"] = (
                        float(aug_rng.uniform(0.01, 0.03)) if aug_rng.random() < p_noise else 0.0
                    )
                    kwargs["drift"] = bool(aug_rng.random() < p_drift)
                sample = self.generate(label, idx, **kwargs)
                images.append(sample.image)
                labels.append(label)
        return np.stack(images), np.asarray(labels, dtype=np.int64)
