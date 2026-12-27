"""H2-E: clothing_leak counts garments over the whole body extent, not only the torso rows."""

from __future__ import annotations

import numpy as np

from agent.garment_regions import FASHN_PROFILE
from agent.qa import MetricThresholdConfig, evaluate_clothing_leak

ID2LABEL = dict(FASHN_PROFILE.id2label)
C = {n: i for i, n in ID2LABEL.items()}
CFG = MetricThresholdConfig()


def _body() -> np.ndarray:
    m = np.zeros((800, 400), dtype=np.uint8)
    m[40:120, 160:240] = C["face"]
    m[120:400, 150:250] = C["torso"]
    m[120:400, 100:150] = C["arms"]
    m[400:760, 160:240] = C["legs"]
    return m


def _run(m: np.ndarray, mode: str = "nude"):  # type: ignore[no-untyped-def]
    return evaluate_clothing_leak(m, ID2LABEL, wardrobe_mode=mode, config=CFG)  # type: ignore[arg-type]


def test_skirt_below_the_torso_is_not_a_pass() -> None:
    m = _body()
    m[520:680, 150 : 430 - 160] = C["skirt"]  # 160 rows x 90 cols of garment below the torso
    r = _run(m)
    assert r.verdict != "pass"
    assert "clothing_leak_detected" in r.reasons
    assert r.value is not None
    assert r.value > 0.05


def test_full_length_jeans_are_not_a_pass() -> None:
    m = _body()
    m[400:760, 160:240] = C["pants"]  # legs fully covered
    assert _run(m).verdict != "pass"


def test_belt_alone_passes() -> None:
    m = _body()
    m[395:410, 150:250] = C["belt"]
    assert _run(m).verdict == "pass"


def test_jewelry_alone_passes() -> None:
    m = _body()
    m[300:320, 190:210] = C["jewelry"]
    assert _run(m).verdict == "pass"


def test_clean_body_passes() -> None:
    assert _run(_body()).verdict == "pass"


def test_garment_pixels_above_the_body_are_dropped() -> None:
    m = _body()
    m[0:30, 160:240] = C["scarf"]  # above the highest body pixel
    r = _run(m)
    assert r.verdict == "pass"
    assert r.details["garment_px_full"] > 0
    assert r.details["garment_px_window"] == 0


def test_nude_draped_and_clothed_semantics_unchanged() -> None:
    m = _body()
    m[520:680, 150:250] = C["skirt"]
    for mode in ("nude_draped", "clothed"):
        r = _run(m, mode)
        assert r.verdict == "skip"
        assert r.reasons == [f"skipped_for_{mode}"]
