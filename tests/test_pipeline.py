"""Tests for pipeline.py, the verb-dispatch CLI wrapper around the four
standalone pipeline scripts.

All subprocess invocations are mocked -- these tests never spawn a real
Python subprocess, connect to ComfyUI, or run the underlying scripts.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import pipeline  # noqa: E402


@pytest.mark.parametrize(
    ("verb", "expected_script"),
    [
        ("generate", "generate_from_json.py"),
        ("refine-skin", "refine_skin_from_json.py"),
        ("upscale", "upscale_from_json.py"),
        ("swap-garment", "garment_swap_from_json.py"),
    ],
)
def test_resolve_script_path_maps_verb_to_correct_script(verb: str, expected_script: str) -> None:
    resolved = pipeline.resolve_script_path(verb)
    assert resolved == pipeline._SCRIPT_DIR / expected_script
    # Resolution must be anchored to pipeline.py's own directory, not CWD.
    assert resolved.parent == Path(__file__).parent.parent


@pytest.mark.parametrize(
    ("verb", "expected_script"),
    [
        ("generate", "generate_from_json.py"),
        ("refine-skin", "refine_skin_from_json.py"),
        ("upscale", "upscale_from_json.py"),
        ("swap-garment", "garment_swap_from_json.py"),
    ],
)
def test_dispatch_passes_args_through_unchanged(verb: str, expected_script: str) -> None:
    passthrough = ["--config", "foo.json", "--workflow", "configs/flux_api_pod.json"]
    mock_result = MagicMock(returncode=0)
    with patch("pipeline.subprocess.run", return_value=mock_result) as mock_run:
        exit_code = pipeline.dispatch(verb, passthrough)

    mock_run.assert_called_once()
    (command,), _kwargs = mock_run.call_args
    assert command == [
        sys.executable,
        str(pipeline._SCRIPT_DIR / expected_script),
        *passthrough,
    ]
    assert exit_code == 0


def test_dispatch_passes_through_empty_args_list() -> None:
    mock_result = MagicMock(returncode=0)
    with patch("pipeline.subprocess.run", return_value=mock_result) as mock_run:
        pipeline.dispatch("generate", [])

    (command,), _kwargs = mock_run.call_args
    assert command == [
        sys.executable,
        str(pipeline._SCRIPT_DIR / "generate_from_json.py"),
    ]


@pytest.mark.parametrize("returncode", [1, 2, 137])
def test_main_exit_code_matches_mocked_subprocess_returncode(returncode: int) -> None:
    mock_result = MagicMock(returncode=returncode)
    with patch("pipeline.subprocess.run", return_value=mock_result):
        exit_code = pipeline.main(["generate", "--config", "foo.json"])

    assert exit_code == returncode


def test_main_exit_code_zero_on_success() -> None:
    mock_result = MagicMock(returncode=0)
    with patch("pipeline.subprocess.run", return_value=mock_result):
        exit_code = pipeline.main(["upscale", "--config", "foo.json"])

    assert exit_code == 0


def test_main_forwards_args_after_verb_for_each_script() -> None:
    mock_result = MagicMock(returncode=0)
    with patch("pipeline.subprocess.run", return_value=mock_result) as mock_run:
        pipeline.main(["swap-garment", "--config", "swap.json", "--workflow", "w.json"])

    (command,), _kwargs = mock_run.call_args
    assert command == [
        sys.executable,
        str(pipeline._SCRIPT_DIR / "garment_swap_from_json.py"),
        "--config",
        "swap.json",
        "--workflow",
        "w.json",
    ]


def test_main_unknown_verb_raises_systemexit_not_traceback() -> None:
    with pytest.raises(SystemExit) as exc_info:
        pipeline.main(["not-a-real-verb"])

    assert exc_info.value.code == 2


def test_main_no_verb_raises_systemexit() -> None:
    with pytest.raises(SystemExit) as exc_info:
        pipeline.main([])

    assert exc_info.value.code == 2


def test_main_help_flag_raises_systemexit_zero() -> None:
    with pytest.raises(SystemExit) as exc_info:
        pipeline.main(["--help"])

    assert exc_info.value.code == 0


def test_main_unknown_verb_does_not_invoke_subprocess() -> None:
    with patch("pipeline.subprocess.run") as mock_run:
        with pytest.raises(SystemExit):
            pipeline.main(["not-a-real-verb"])

    mock_run.assert_not_called()
