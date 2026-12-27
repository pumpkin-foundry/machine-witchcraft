"""Tests for Inc 1 pod Docker package, lockfile, self-tests, and object_info parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agent.graph import APPLY_PULID_REQUIRED_INPUTS

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKER_DIR = REPO_ROOT / "docker"
OBJECT_INFO_LOCKED = REPO_ROOT / "tests" / "fixtures" / "object_info_locked.json"


def test_mw_watchdog_and_mw_hash_self_tests_pass() -> None:
    for script in ("mw-watchdog", "mw-hash"):
        res = subprocess.run(
            [sys.executable, str(DOCKER_DIR / script), "--self-test"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert "PASSED" in res.stdout


def test_comfy_lock_pins_balazik_pulid_and_excludes_comfyui_manager() -> None:
    lock = json.loads((DOCKER_DIR / "comfy.lock").read_text(encoding="utf-8"))
    assert len(lock["comfyui"]["commit"]) == 40
    assert lock["client_prompt_id_supported"] is True

    nodes = lock["custom_nodes"]
    assert "ComfyUI-Manager" not in nodes
    assert "balazik/ComfyUI-PuLID-Flux" in nodes["ComfyUI-PuLID-Flux"]["repo"]
    for name, spec in nodes.items():
        assert len(spec["commit"]) == 40, f"{name} commit not pinned to full 40-char SHA"
        for patch_rel in spec["patches"]:
            assert (DOCKER_DIR / patch_rel).exists(), f"missing patch {patch_rel}"


def test_apply_pulid_inputs_match_locked_object_info() -> None:
    """Spec 4.3 / 7.2: injector input keys must equal required inputs in object_info_locked.json."""
    locked = json.loads(OBJECT_INFO_LOCKED.read_text(encoding="utf-8"))
    required_keys = set(locked["ApplyPulidFlux"]["input"]["required"].keys())
    assert required_keys == set(APPLY_PULID_REQUIRED_INPUTS)


def test_extra_model_paths_and_dockerfile_security_invariants() -> None:
    yaml_text = (DOCKER_DIR / "extra_model_paths.yaml").read_text(encoding="utf-8")
    for folder in (
        "unet",
        "clip",
        "vae",
        "loras",
        "controlnet",
        "ultralytics",
        "insightface",
        "pulid",
        "upscale_models",
    ):
        assert f"{folder}:" in yaml_text, f"{folder} missing from extra_model_paths.yaml"

    dockerfile = (DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    expose_lines = [
        line.strip() for line in dockerfile.splitlines() if line.strip().startswith("EXPOSE")
    ]
    assert expose_lines == ["EXPOSE 22"]  # never expose ComfyUI port 8188 publicly
    assert "tini" in dockerfile
    assert "onnxruntime-gpu" in dockerfile

    entrypoint = (DOCKER_DIR / "entrypoint.sh").read_text(encoding="utf-8")
    assert "--listen 127.0.0.1" in entrypoint
    assert "custom_nodes" not in entrypoint or "NEVER symlink custom_nodes" in entrypoint


# --- Fix pass 1 (H6/H7): entrypoint ordering, ssh host keys, python3 on PATH ----------------


def _run_instructions(dockerfile: str) -> list[str]:
    """Dockerfile RUN instructions with backslash continuations joined (comments dropped)."""
    joined: list[str] = []
    buf = ""
    for raw in dockerfile.splitlines():
        line = raw.strip()
        if not buf and (not line or line.startswith("#")):
            continue
        buf = f"{buf} {line.removesuffix(chr(92)).strip()}" if buf else line.removesuffix(chr(92))
        if not line.endswith("\\"):
            joined.append(buf.strip())
            buf = ""
    return [i for i in joined if i.startswith("RUN ")]


def _entrypoint() -> str:
    return (DOCKER_DIR / "entrypoint.sh").read_text(encoding="utf-8")


def test_entrypoint_is_valid_bash() -> None:
    res = subprocess.run(
        ["bash", "-n", str(DOCKER_DIR / "entrypoint.sh")],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr


def test_watchdog_starts_first_and_logs_off_the_network_volume() -> None:
    text = _entrypoint()
    wd = text.index("/usr/local/bin/mw-watchdog")
    mkdir_run = text.index("mkdir -p /run/mw")
    assert mkdir_run < wd < text.index("/workspace/mw/")  # before ANY volume access
    assert wd < text.index("/usr/sbin/sshd")
    assert wd < text.index("ssh-keygen")
    assert "/run/mw/watchdog.log" in text
    # the watchdog must never be redirected into the network volume
    for line in text.splitlines():
        if "mw-watchdog" in line and ">>" in line:
            assert "/workspace" not in line
    for line in text.splitlines():
        if "watchdog.log" in line:
            assert "/workspace" not in line


def test_volume_mkdir_and_sshd_are_non_fatal() -> None:
    lines = _entrypoint().splitlines()
    mkdir_line = next(ln for ln in lines if "mkdir -p /workspace/mw" in ln)
    assert "||" in mkdir_line
    sshd_line = next(ln for ln in lines if ln.strip().startswith("/usr/sbin/sshd"))
    assert "||" in sshd_line


def test_watchdog_is_supervised_and_restarted() -> None:
    text = _entrypoint()
    assert "run_watchdog" in text
    body = text[text.index("run_watchdog()") :].split("\n}\n", 1)[0]
    assert "while true" in body
    assert "restarting" in body
    assert "run_watchdog &" in text


def test_host_keys_removed_in_image_and_regenerated_at_boot() -> None:
    runs = _run_instructions((DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8"))
    apt = next(r for r in runs if "openssh-server" in r)
    assert "rm -f /etc/ssh/ssh_host_*" in apt  # same layer as the install: never baked in
    assert apt.index("openssh-server") < apt.index("rm -f /etc/ssh/ssh_host_")
    text = _entrypoint()
    assert text.index("ssh-keygen -A") < text.index("/usr/sbin/sshd")


def test_python3_is_reachable_from_ssh_sessions() -> None:
    dockerfile = (DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    runs = _run_instructions(dockerfile)
    wrapper = next(r for r in runs if "/usr/local/bin/python3" in r)
    assert "exec /opt/venv/bin/python3" in wrapper  # a venv python must be exec'd, not symlinked
    assert "ln -s" not in wrapper
    assert "/etc/environment" in wrapper
    assert "/opt/venv/bin" in wrapper.split("/etc/environment", 1)[1]
    assert "SetEnv PATH=/opt/venv/bin" in wrapper
    assert "/etc/profile.d/" in wrapper


def test_ultralytics_and_dill_are_installed_in_the_venv() -> None:
    runs = _run_instructions((DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8"))
    joined = " ".join(runs)
    assert "ultralytics" in joined
    assert "dill" in joined


def test_controlnet_aux_is_not_in_the_image() -> None:
    """controlnet_aux was dropped (2026-12-14).

    Spec 3.1 listed it, but no validated graph uses ComfyUI preprocessors: the runners feed
    pre-drawn skeleton PNGs straight into the ControlNet. Dropping it removes an unbuilt layer
    and avoids opencv/mediapipe/onnxruntime resolver conflicts with the GPU-only onnxruntime.
    """
    lock = json.loads((DOCKER_DIR / "comfy.lock").read_text(encoding="utf-8"))
    assert not [n for n in lock["custom_nodes"] if "controlnet_aux" in n.lower()]
    assert "controlnet_aux" not in json.dumps(lock)
    assert "controlnet_aux" not in (DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8")


def test_ssh_helpers_call_the_venv_python_explicitly() -> None:
    sshexec = (REPO_ROOT / "agent" / "pod" / "sshexec.py").read_text(encoding="utf-8")
    manager = (REPO_ROOT / "agent" / "pod" / "manager.py").read_text(encoding="utf-8")
    assert '"python3"' not in sshexec
    assert '"python3"' not in manager
    assert "/opt/venv/bin/python3" in sshexec
    assert "REMOTE_PYTHON" in manager


def test_comfy_lock_pins_validated_comfyui_v0_30_0_with_provenance() -> None:
    lock = json.loads((DOCKER_DIR / "comfy.lock").read_text(encoding="utf-8"))
    assert lock["comfyui"]["commit"] == "b1693ecba9f5b65f8c80ab36b195ab963ec92413"  # v0.30.0
    assert "v0.30.0" in lock["comfyui"]["provenance"]
    for name, spec in lock["custom_nodes"].items():
        assert spec.get("provenance"), f"{name} lacks a provenance note"
    kj = lock["custom_nodes"]["ComfyUI-KJNodes"]
    assert kj["commit"] == "d3cfe21625e5170126ce06fbfcfe1d88108688c3"
    assert "2026-09-18" in kj["provenance"]


def test_pulid_patch_targets_only_the_pack_file_not_comfyui_core() -> None:
    """The patch must not depend on ComfyUI core line numbers (the core pin changed)."""
    patch = (DOCKER_DIR / "patches" / "ComfyUI-PuLID-Flux.patch").read_text(encoding="utf-8")
    files = [ln.split(" b/")[-1] for ln in patch.splitlines() if ln.startswith("diff --git")]
    assert files == ["pulidflux.py"]
    assert "comfy/ldm" not in patch
