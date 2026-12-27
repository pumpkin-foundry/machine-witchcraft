"""M1-E: skin_hf must not pass partial-mask grain, upscaled grain or a JPEG saved as PNG."""

from __future__ import annotations

import io

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from agent.qa import MetricResult, MetricThresholdConfig
from agent.qa.skin_hf import compute_skin_hf

H = W = 768
RNG = np.random.default_rng(1)
MASK = np.zeros((H, W), dtype=bool)
MASK[100:700, 100:700] = True


def _run(img: NDArray[np.float64], fmt: str = "PNG") -> MetricResult:
    rgb = np.stack([img] * 3, axis=-1).clip(0, 255).astype(np.uint8)
    return compute_skin_hf(
        rgb, MASK, source_format=fmt, wardrobe_mode="nude", config=MetricThresholdConfig()
    )


def _pores(density: float = 0.02, amp: float = 40.0) -> NDArray[np.float64]:
    """Real-texture-like: sparse pore dots on smooth, slowly varying skin."""
    dots = (RNG.random((H, W)) < density) * RNG.normal(amp, 10, (H, W))
    im = Image.fromarray((dots + 128).clip(0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.8)
    )
    low = np.asarray(
        Image.fromarray(RNG.integers(90, 160, (12, 12)).astype(np.uint8)).resize(
            (W, H), Image.Resampling.BICUBIC
        ),
        dtype=np.float64,
    )
    return np.asarray(im, dtype=np.float64) + low - 128.0


def test_real_texture_like_synthetic_still_passes() -> None:
    r = _run(_pores())
    assert r.verdict == "pass"
    assert r.reasons == []
    assert r.details["exclude_from_calibration"] is False


def test_plastic_smooth_still_warns_below_band() -> None:
    r = _run(np.full((H, W), 128.0) + RNG.normal(0, 0.3, (H, W)))
    assert r.verdict == "warn"
    assert "below_hf_band" in r.reasons


def test_grain_on_half_the_mask_does_not_pass() -> None:
    img = np.full((H, W), 128.0)
    img[:, 400:] += RNG.normal(0, 2.5, (H, W - 400))
    r = _run(img)
    assert r.verdict == "warn"
    assert "grain_dominated" in r.reasons  # whole-mask ratio was ~0; tiles expose it
    assert r.details["grain_ratio"] < 0.5 < r.details["tile_grain_p90"]


def test_two_x_nearest_upscaled_grain_does_not_pass() -> None:
    img = np.kron(RNG.normal(0, 3, (H // 2, W // 2)), np.ones((2, 2))) + 128.0
    r = _run(img)
    assert r.verdict == "warn"
    assert "upscaled_source" in r.reasons


def test_white_pixel_scale_noise_is_flagged_by_the_two_scale_check() -> None:
    r = _run(128.0 + RNG.normal(0, 2.5, (H, W)))
    assert r.verdict == "warn"
    assert "pixel_scale_noise" in r.reasons
    assert r.details["two_scale_ratio"] >= 3.0


def test_jpeg_saved_as_png_is_flagged_lossy_and_excluded_from_calibration() -> None:
    base = _pores().clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(base).save(buf, "JPEG", quality=25)
    buf.seek(0)
    decoded = np.asarray(Image.open(buf).convert("L"), dtype=np.float64)
    r = _run(decoded, fmt="PNG")  # the container lies
    assert "lossy_source" in r.reasons
    assert "jpeg_blockiness_detected" in r.reasons
    assert r.details["exclude_from_calibration"] is True
    assert r.verdict != "pass"
    clean = _run(base.astype(np.float64), fmt="PNG")
    assert clean.details["exclude_from_calibration"] is False
