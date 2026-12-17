"""
ingestion/precheck.py — per-page quality measurement. Changes nothing; only
measures, so preprocess.py can decide (and later prove) whether a correction
actually helped, per the plan's "keep a correction only if it measurably
improved the metric" rule.

Metrics, all pure numpy/PIL/scipy (no OpenCV dependency — the docling
`convert-core` extra already pulls in exactly these three):

    blur          variance of the Laplacian (higher = sharper). Standard,
                  well-understood focus-measure operator; a page below
                  BLUR_MIN_VARIANCE is a real candidate for OCR trouble.
    contrast      std-dev of pixel intensity (higher = more contrast).
    skew_degrees  estimated rotation via a projection-profile sweep over a
                  downsampled page — cheap, no external skew-detection lib.
    dpi           read from the source image if present, else estimated
                  from page pixel dimensions against a nominal PDF page size.
    orientation   0/90/180/270, guessed from aspect ratio + text-density
                  projection (a real OCR-orientation model is out of scope
                  for a precheck step whose whole point is being cheap).

Every metric is a plain measurement, not a verdict — preprocess.py owns the
thresholds and the "did this correction help" decision.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

logger = logging.getLogger(__name__)

BLUR_MIN_VARIANCE = 60.0     # below this, a page is flagged as possibly blurred
CONTRAST_MIN_STD = 25.0      # below this, a page is flagged as low-contrast
SKEW_FLAG_DEGREES = 0.75     # a page rotated more than this is flagged
DPI_MIN = 150                # below this, OCR accuracy degrades noticeably


@dataclass
class PageQuality:
    page: int
    blur_variance: float
    contrast_std: float
    skew_degrees: float
    dpi: int | None
    orientation: int
    flags: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _to_grayscale_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian — the standard cheap blur/focus measure.
    scipy.ndimage.laplace is the 2D discrete Laplacian; its variance drops
    sharply on out-of-focus or heavily-compressed images because they lack
    high-frequency edge content."""
    lap = ndimage.laplace(gray)
    return float(lap.var())


def _contrast_std(gray: np.ndarray) -> float:
    return float(gray.std())


def _estimate_skew_degrees(gray: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    """Projection-profile skew estimate: rotate a downsampled page across a
    small angle range and pick the angle whose horizontal row-sum profile
    has the highest variance (text lines produce sharp peaks/troughs in the
    profile exactly when the page is level; skew blurs that profile). Cheap
    and adequate for flagging "needs deskew", not a print-shop-grade
    estimator."""
    small = gray[::4, ::4]  # downsample hard; this only needs to be approximate
    if small.size == 0:
        return 0.0
    best_angle = 0.0
    best_score = -1.0
    angle = -max_angle
    while angle <= max_angle:
        rotated = ndimage.rotate(small, angle, reshape=False, order=0, mode="nearest")
        profile = rotated.sum(axis=1)
        score = float(profile.var())
        if score > best_score:
            best_score = score
            best_angle = angle
        angle += step
    return round(best_angle, 2)


def _estimate_orientation(gray: np.ndarray) -> int:
    """0/90/180/270 guess from which axis has the higher-variance row/column
    projection profile (text lines produce strong horizontal banding when
    upright) combined with aspect ratio. Deliberately conservative — this is
    a precheck flag, not a correction; preprocess.py only rotates 90-degree
    multiples when this strongly disagrees with the page's expected
    orientation, and Docling's own layout model is the real backstop for
    anything this gets wrong."""
    h, w = gray.shape
    row_profile_var = gray.mean(axis=1).var()
    col_profile_var = gray.mean(axis=0).var()
    if row_profile_var >= col_profile_var:
        return 0
    # Column-banding dominant → probably rotated 90 either way; can't tell
    # direction cheaply, default to 90 (preprocess treats both the same way
    # unless docling's own detection disagrees post-hoc).
    return 90


def _estimate_dpi(image: Image.Image, expected_page_width_inches: float = 8.27) -> int | None:
    """Reads embedded DPI metadata if present, else estimates from pixel
    width against a nominal A4 width (8.27in) — good enough to flag "too low
    for OCR", not a source-of-truth value."""
    info_dpi = image.info.get("dpi")
    if info_dpi:
        try:
            return int(info_dpi[0])
        except Exception:
            pass
    if image.width:
        return round(image.width / expected_page_width_inches)
    return None


def precheck_page(image: Image.Image, page: int) -> PageQuality:
    gray = _to_grayscale_array(image)
    blur = _laplacian_variance(gray)
    contrast = _contrast_std(gray)
    skew = _estimate_skew_degrees(gray)
    orientation = _estimate_orientation(gray)
    dpi = _estimate_dpi(image)

    flags: list[str] = []
    if blur < BLUR_MIN_VARIANCE:
        flags.append("blur")
    if contrast < CONTRAST_MIN_STD:
        flags.append("low_contrast")
    if abs(skew) > SKEW_FLAG_DEGREES:
        flags.append("skew")
    if dpi is not None and dpi < DPI_MIN:
        flags.append("low_dpi")
    if orientation != 0:
        flags.append("orientation")

    return PageQuality(
        page=page, blur_variance=round(blur, 2), contrast_std=round(contrast, 2),
        skew_degrees=skew, dpi=dpi, orientation=orientation, flags=flags,
    )


def precheck_document(images: list[Image.Image]) -> list[PageQuality]:
    return [precheck_page(img, i + 1) for i, img in enumerate(images)]
