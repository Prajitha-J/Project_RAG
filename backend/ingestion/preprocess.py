"""
ingestion/preprocess.py — applies ONLY the corrections precheck.py flagged,
and keeps each correction ONLY if it measurably improved the metric it
targeted. This is the one piece of the finance-LLM design's precheck/
preprocess split explicitly called out in the plan as worth keeping
unmodified: it's what stops "enhancement" from making OCR worse than doing
nothing, which is a real, easy failure mode for naive auto-contrast/
auto-deskew pipelines (over-sharpening amplifies noise into fake edges;
deskewing a page precheck mis-measured just tilts it the other way).

Corrections available, each independently gated:
    deskew        rotate by the measured skew angle (flags: "skew")
    contrast      CLAHE-style local contrast stretch (flags: "low_contrast")
    sharpen       unsharp mask (flags: "blur")
    orientation   rotate by a 90-degree multiple (flags: "orientation")

Each correction is applied to a COPY, re-measured with the same precheck
metric, and kept only if that metric improved past a minimum margin —
otherwise the original page is kept and the attempt is recorded (not
silently dropped) in the returned PreprocessResult, so the quality report
can show "tried, didn't help" rather than nothing.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

from ingestion.precheck import (
    PageQuality, _contrast_std, _laplacian_variance, _to_grayscale_array,
)

logger = logging.getLogger(__name__)

# Minimum relative improvement required to keep a correction -- a correction
# that "helps" by 0.5% is noise, not a real improvement; this guards against
# keeping a change that only marginally moved the metric by chance.
MIN_IMPROVEMENT_RATIO = 0.05


@dataclass
class CorrectionAttempt:
    name: str
    applied: bool          # True only if kept (measurably helped)
    before: float
    after: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PreprocessResult:
    page: int
    image: Image.Image
    attempts: list[CorrectionAttempt]

    def to_report_dict(self) -> dict:
        return {"page": self.page, "attempts": [a.to_dict() for a in self.attempts]}


def _try_deskew(image: Image.Image, skew_degrees: float) -> tuple[Image.Image, CorrectionAttempt]:
    """skew_degrees, as returned by precheck._estimate_skew_degrees, is
    already the angle scipy.ndimage.rotate needs to CORRECT the skew (that
    function returns the sweep angle with the highest row-profile variance,
    i.e. the best-corrected angle, not the page's own tilt). PIL's
    Image.rotate uses the same rotation-direction convention as
    scipy.ndimage.rotate (confirmed empirically: undoing a PIL
    image.rotate(+5) requires PIL image.rotate(-5), and scipy's own sweep
    picks -5 as that same best-correcting angle for that image) — so this
    must pass skew_degrees THROUGH unchanged, not negated. An earlier
    version negated it, which applied the correction in the wrong
    direction; the improvement gate below caught that (it never measured an
    improvement, so it was silently never applied) rather than corrupting a
    page, but the gate should not be the only thing standing between a sign
    bug and a corrupted page, so it's fixed here."""
    before_gray = _to_grayscale_array(image)
    before_profile_var = float(before_gray.mean(axis=1).var())

    corrected = image.rotate(skew_degrees, expand=False, fillcolor="white", resample=Image.BICUBIC)
    after_gray = _to_grayscale_array(corrected)
    after_profile_var = float(after_gray.mean(axis=1).var())

    improved = after_profile_var > before_profile_var * (1 + MIN_IMPROVEMENT_RATIO)
    attempt = CorrectionAttempt(
        name="deskew", applied=improved, before=before_profile_var, after=after_profile_var,
        reason="row-profile variance increased" if improved else "no measurable improvement — kept original",
    )
    return (corrected if improved else image), attempt


def _try_contrast(image: Image.Image) -> tuple[Image.Image, CorrectionAttempt]:
    before = _contrast_std(_to_grayscale_array(image))
    corrected = ImageOps.autocontrast(image, cutoff=1)
    after = _contrast_std(_to_grayscale_array(corrected))

    improved = after > before * (1 + MIN_IMPROVEMENT_RATIO)
    attempt = CorrectionAttempt(
        name="contrast", applied=improved, before=before, after=after,
        reason="contrast std-dev increased" if improved else "no measurable improvement — kept original",
    )
    return (corrected if improved else image), attempt


def _try_sharpen(image: Image.Image) -> tuple[Image.Image, CorrectionAttempt]:
    before = _laplacian_variance(_to_grayscale_array(image))
    corrected = image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=2))
    after = _laplacian_variance(_to_grayscale_array(corrected))

    improved = after > before * (1 + MIN_IMPROVEMENT_RATIO)
    attempt = CorrectionAttempt(
        name="sharpen", applied=improved, before=before, after=after,
        reason="Laplacian variance increased" if improved else "no measurable improvement — kept original",
    )
    return (corrected if improved else image), attempt


def _try_orientation(image: Image.Image, orientation: int) -> tuple[Image.Image, CorrectionAttempt]:
    """Only rotates on a strong signal (orientation != 0 from precheck);
    "improvement" here is measured as row-profile variance the same way
    deskew is, since a correctly-oriented page of horizontal text lines has
    much sharper row banding than a 90-degree-rotated one."""
    before_gray = _to_grayscale_array(image)
    before_score = float(before_gray.mean(axis=1).var())

    corrected = image.rotate(-orientation, expand=True, fillcolor="white")
    after_gray = _to_grayscale_array(corrected)
    after_score = float(after_gray.mean(axis=1).var())

    improved = after_score > before_score * (1 + MIN_IMPROVEMENT_RATIO)
    attempt = CorrectionAttempt(
        name="orientation", applied=improved, before=before_score, after=after_score,
        reason="row-profile variance increased after rotation" if improved else "no measurable improvement — kept original",
    )
    return (corrected if improved else image), attempt


def preprocess_page(image: Image.Image, quality: PageQuality) -> PreprocessResult:
    """Applies only the corrections `quality.flags` names, in a fixed order
    (orientation -> deskew -> contrast -> sharpen) so later corrections see
    the already-improved page, not the raw one — each step's "before" is
    still measured on ITS OWN input (the possibly-already-corrected image
    from the prior step), so each decision is still a fair before/after
    comparison of what that specific correction did."""
    current = image
    attempts: list[CorrectionAttempt] = []

    if "orientation" in quality.flags:
        current, attempt = _try_orientation(current, quality.orientation)
        attempts.append(attempt)
    if "skew" in quality.flags:
        current, attempt = _try_deskew(current, quality.skew_degrees)
        attempts.append(attempt)
    if "low_contrast" in quality.flags:
        current, attempt = _try_contrast(current)
        attempts.append(attempt)
    if "blur" in quality.flags:
        current, attempt = _try_sharpen(current)
        attempts.append(attempt)

    return PreprocessResult(page=quality.page, image=current, attempts=attempts)


def preprocess_document(images: list[Image.Image], qualities: list[PageQuality]) -> list[PreprocessResult]:
    assert len(images) == len(qualities), "images/qualities length mismatch"
    return [preprocess_page(img, q) for img, q in zip(images, qualities)]
