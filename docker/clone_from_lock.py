#!/usr/bin/env python3
"""Clone pinned ComfyUI + custom nodes from docker/comfy.lock and apply patches."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def clone_and_patch(repo: str, commit: str, dest: Path, patches: list[str]) -> None:
    subprocess.run(["git", "clone", "--filter=blob:none", repo, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
    for patch in patches:
        subprocess.run(["git", "-C", str(dest), "apply", str(Path("/opt") / patch)], check=True)


def main() -> int:
    lock = json.loads(Path("/opt/comfy.lock").read_text(encoding="utf-8"))
    clone_and_patch(
        lock["comfyui"]["repo"],
        lock["comfyui"]["commit"],
        Path("/opt/ComfyUI"),
        lock["comfyui"]["patches"],
    )
    for name, spec in lock["custom_nodes"].items():
        clone_and_patch(
            spec["repo"],
            spec["commit"],
            Path("/opt/ComfyUI/custom_nodes") / name,
            spec["patches"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
