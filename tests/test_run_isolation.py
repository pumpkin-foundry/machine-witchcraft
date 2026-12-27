"""H2-D: a later run that reuses a run_id must never adopt an earlier run's output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import render_cli
from agent.comfy import ComfyUISubmitOutcomeUnknownError
from agent.pod.models import OutputRef
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import StageOutcomeUnknownError, run_recipe
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


class SharedServerClient(FakeComfyRunnerClient):
    """One 'pod disk' shared across runs: every submit leaves <prefix>_00001_.png on it."""

    def __init__(self, disk: dict[str, bytes]) -> None:
        super().__init__()
        self.disk = disk
        self.lose_response = False
        self.downloaded: list[str] = []

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        prefix = workflow["9"]["inputs"]["filename_prefix"]
        if self.lose_response:
            self.lose_response = False
            self.submitted.append(workflow)
            self.client_ids.append(client_id)
            raise ComfyUISubmitOutcomeUnknownError("lost")  # the pod never ran it
        self.disk[f"{prefix}_00001_.png"] = f"RUN:{prefix}".encode()
        return await super().submit(workflow, client_id=client_id)

    async def find_outputs(
        self, filename_prefix: str, *, client_id: str | None = None
    ) -> list[OutputRef]:
        out = []
        for name in sorted(self.disk):
            if name.startswith(filename_prefix + "_") and name[len(filename_prefix) + 1].isdigit():
                sub, _, fn = name.rpartition("/")
                out.append(OutputRef(filename=fn, subfolder=sub))
        return out

    async def download(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes:
        self.downloaded.append(f"{subfolder}/{filename}")
        return await super().download(filename, subfolder, folder_type)


def _call(root: Path, client: FakeComfyRunnerClient, run_id: str, **kw: Any) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=root,
        seed=1,
        run_id=run_id,
        **kw,
    )


async def test_reused_run_id_under_another_root_never_adopts_the_first_runs_output(
    tmp_path: Path,
) -> None:
    disk: dict[str, bytes] = {}
    first = SharedServerClient(disk)
    await _call(tmp_path / "a", first, "x")
    assert any(k.endswith("_00001_.png") for k in disk)

    second = SharedServerClient(disk)
    second.lose_response = True
    with pytest.raises(ComfyUISubmitOutcomeUnknownError):
        await _call(tmp_path / "b", second, "x")
    with pytest.raises(StageOutcomeUnknownError):
        await _call(tmp_path / "b", second, "x", resume=True)
    assert second.downloaded == []  # nothing from run one was fetched


async def test_prefix_has_a_per_attempt_nonce_and_is_persisted_before_submit(
    tmp_path: Path,
) -> None:
    c1, c2 = SharedServerClient({}), SharedServerClient({})
    await _call(tmp_path / "a", c1, "x")
    await _call(tmp_path / "b", c2, "x")
    p1 = c1.submitted[0]["9"]["inputs"]["filename_prefix"]
    p2 = c2.submitted[0]["9"]["inputs"]["filename_prefix"]
    assert p1 != p2
    assert p1.startswith("mw/s-x_0_1_")
    state = json.loads((tmp_path / "a" / "runs" / "x" / "0_pose_lock.stage.json").read_text())
    assert state["filename_prefix"] == p1


def test_outputs_matching_prefix_filters_history_by_prompt_client_id() -> None:
    def entry(cid: str) -> dict[str, Any]:
        return {
            "prompt": [1, "pid", {}, {"client_id": cid}, ["9"]],
            "outputs": {"9": {"images": [{"filename": "p_00001_.png", "subfolder": "mw"}]}},
        }

    history = {"a": entry("mine"), "b": entry("someone-else")}
    assert len(render_cli.outputs_matching_prefix(history, "mw/p")) == 2
    mine = render_cli.outputs_matching_prefix(history, "mw/p", client_id="mine")
    assert len(mine) == 1
    assert render_cli.outputs_matching_prefix(history, "mw/p", client_id="nobody") == []
