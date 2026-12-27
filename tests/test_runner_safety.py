"""M6/M11 runner safety: resume checks, run_id validation, atomic PNGs, experiment registry."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from agent.qa import QAReport
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, RenderRecipe, load_lora_catalog
from agent.runner import (
    InvalidRunIdError,
    RecipeInvariantViolationError,
    RecipeMismatchError,
    RunAlreadyExistsError,
    RunNotFoundError,
    RunStateFile,
    StageStateFile,
    run_recipe,
    validate_run_id,
)
from tests.recipe_helpers import seed_run_json
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


async def _run(
    tmp_path: Path,
    run_id: str,
    *,
    client: FakeComfyRunnerClient | None = None,
    recipe: RenderRecipe | None = None,
    **kw: Any,
) -> RunStateFile:
    return await run_recipe(
        recipe or _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client or FakeComfyRunnerClient(),
        output_root=tmp_path,
        seed=1,
        run_id=run_id,
        **kw,
    )


def _run_dir(tmp_path: Path, run_id: str) -> Path:
    return tmp_path / "runs" / run_id


@pytest.mark.parametrize(
    "bad", ["../../x", "a/b", "", ".", "..", "a..b", "-x", "a b", "x" * 65, "a\\b", "/abs"]
)
def test_validate_run_id_rejects_traversal_and_junk(bad: str) -> None:
    with pytest.raises(InvalidRunIdError):
        validate_run_id(bad)


@pytest.mark.parametrize("good", ["agy-batch_1.v2", str(uuid.uuid4()), "a", "A" * 64, "run.1"])
def test_validate_run_id_accepts_safe_slugs_and_uuids(good: str) -> None:
    assert validate_run_id(good) == good


async def test_run_recipe_rejects_traversal_run_id_before_touching_disk(tmp_path: Path) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(InvalidRunIdError):
        await _run(tmp_path, "../../escape", client=client)
    assert not (tmp_path / "runs").exists()
    assert client.submitted == []


async def test_named_run_id_works_and_siblings_get_distinct_prefixes(tmp_path: Path) -> None:
    c1, c2 = FakeComfyRunnerClient(), FakeComfyRunnerClient()
    await _run(tmp_path, "agy-batch-1", client=c1)
    await _run(tmp_path, "agy-batch-2", client=c2)
    p1 = c1.submitted[0]["9"]["inputs"]["filename_prefix"]
    p2 = c2.submitted[0]["9"]["inputs"]["filename_prefix"]
    assert p1 != p2
    assert (_run_dir(tmp_path, "agy-batch-1") / "0_pose_lock.png").exists()


async def test_auto_generated_run_id_is_uuid4(tmp_path: Path) -> None:
    manifest = await run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=FakeComfyRunnerClient(),
        output_root=tmp_path,
        seed=1,
    )
    assert uuid.UUID(manifest.run_id).version == 4


async def test_resume_with_a_different_recipe_is_refused(tmp_path: Path) -> None:
    await _run(tmp_path, "r1")
    other = _h6_recipe().model_copy(update={"character_id": "someone_else"})
    client = FakeComfyRunnerClient()
    with pytest.raises(RecipeMismatchError, match="different recipe"):
        await _run(tmp_path, "r1", recipe=other, client=client, resume=True)
    assert client.submitted == []


async def test_fresh_run_never_overwrites_an_existing_run_dir(tmp_path: Path) -> None:
    await _run(tmp_path, "r1")
    before = (_run_dir(tmp_path, "r1") / "0_pose_lock.png").read_bytes()
    client = FakeComfyRunnerClient()
    with pytest.raises(RunAlreadyExistsError):
        await _run(tmp_path, "r1", client=client)
    assert client.submitted == []
    assert (_run_dir(tmp_path, "r1") / "0_pose_lock.png").read_bytes() == before


async def test_resume_preserves_created_at(tmp_path: Path) -> None:
    await _run(tmp_path, "r1")
    path = _run_dir(tmp_path, "r1") / "run.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["created_at"] = "2020-01-02T03:04:05Z"
    data["status"] = "failed"
    path.write_text(json.dumps(data), encoding="utf-8")
    manifest = await _run(tmp_path, "r1", resume=True)
    assert manifest.created_at == "2020-01-02T03:04:05Z"
    assert manifest.status == "completed"
    assert json.loads(path.read_text(encoding="utf-8"))["created_at"] == "2020-01-02T03:04:05Z"


async def test_resumed_short_circuited_run_does_not_render_stage_1(tmp_path: Path) -> None:
    await _run(tmp_path, "r1")
    rd = _run_dir(tmp_path, "r1")
    data = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    data.update(short_circuited=True, status="aborted")
    (rd / "run.json").write_text(json.dumps(data), encoding="utf-8")
    (rd / "1_krea_refine.png").unlink()
    (rd / "1_krea_refine.stage.json").unlink()

    client = FakeComfyRunnerClient()
    manifest = await _run(tmp_path, "r1", client=client, resume=True)
    assert manifest.short_circuited is True
    assert manifest.status == "aborted"
    assert client.submitted == []
    assert not (rd / "1_krea_refine.png").exists()
    saved = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    assert saved["short_circuited"] is True

    # An explicit override continues past the short-circuit.
    cont = FakeComfyRunnerClient()
    manifest2 = await _run(tmp_path, "r1", client=cont, resume=True, continue_on_identity_fail=True)
    assert manifest2.status == "completed"
    assert len(cont.submitted) == 1  # stage 1 only


async def test_stage_recovered_from_submitted_gets_meta_and_qa(tmp_path: Path) -> None:
    run_id = "r-recovered"
    rd = _run_dir(tmp_path, run_id)
    seed_run_json(tmp_path, run_id, _h6_recipe())
    token = f"s-{run_id}"
    (rd / "0_pose_lock.stage.json").write_text(
        json.dumps(
            StageStateFile(
                stage_index=0,
                stage_name="pose_lock",
                state="submitted",
                prompt_id="lost",
                filename_prefix=f"mw/{token}_0_1",
                updated_at="2026-12-14T10:00:00Z",
            ).model_dump(mode="json")
        ),
        encoding="utf-8",
    )
    client = FakeComfyRunnerClient()
    client.wait_raises = True
    from agent.pod.models import OutputRef

    client.disk_outputs[f"mw/{token}_0_1"] = [OutputRef(filename="x_00001_.png", subfolder="mw")]
    seen: list[int] = []

    async def _hook(_p: Path, idx: int) -> QAReport | None:
        seen.append(idx)
        return None

    await _run(tmp_path, run_id, client=client, resume=True, qa_hook=_hook)
    meta = json.loads((rd / "0_pose_lock.meta.json").read_text(encoding="utf-8"))
    assert meta["recovered"] is True
    assert meta["stage_name"] == "pose_lock"
    assert meta["triggers_prepended"] is not None
    assert seen == [0, 1]  # QA ran for the recovered stage too


async def test_downloaded_stage_without_qa_gets_qa_on_resume(tmp_path: Path) -> None:
    await _run(tmp_path, "r1")
    rd = _run_dir(tmp_path, "r1")
    st = StageStateFile.model_validate_json((rd / "1_krea_refine.stage.json").read_text("utf-8"))
    st.state = "downloaded"
    (rd / "1_krea_refine.stage.json").write_text(json.dumps(st.model_dump(mode="json")), "utf-8")
    seen: list[int] = []

    async def _hook(_p: Path, idx: int) -> QAReport | None:
        seen.append(idx)
        return None

    client = FakeComfyRunnerClient()
    await _run(tmp_path, "r1", client=client, resume=True, qa_hook=_hook)
    assert seen == [0, 1]  # a run without QA leaves every stage 'downloaded'
    assert client.submitted == []
    assert (
        StageStateFile.model_validate_json(
            (rd / "1_krea_refine.stage.json").read_text("utf-8")
        ).state
        == "qa_done"
    )


async def test_png_writes_are_atomic_tmp_then_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replaced.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy)
    await _run(tmp_path, "r1")
    pngs = [(s, d) for s, d in replaced if d.endswith(".png")]
    assert len(pngs) == 2
    assert all(".tmp." in s and s != d for s, d in pngs)
    assert not list(_run_dir(tmp_path, "r1").glob("*.tmp.*"))


def _exp_recipe(exp_id: str, arm: str) -> RenderRecipe:
    data = _h6_recipe().model_dump(mode="json")
    data["experiment"] = {"id": exp_id, "arm": arm, "pair_key": "k"}
    return RenderRecipe.model_validate(data)


REGISTRY = {"E2": {"arms": {"h6_baseline": {}}}}


async def test_unknown_experiment_id_or_arm_is_a_violation(tmp_path: Path) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(RecipeInvariantViolationError, match="experiment_unknown"):
        await _run(
            tmp_path, "e1", recipe=_exp_recipe("NOPE", "x"), client=client, experiments=REGISTRY
        )
    with pytest.raises(RecipeInvariantViolationError, match="experiment_arm_unknown"):
        await _run(
            tmp_path, "e2", recipe=_exp_recipe("E2", "zz"), client=client, experiments=REGISTRY
        )
    assert client.submitted == []
    manifest = await _run(
        tmp_path, "e3", recipe=_exp_recipe("E2", "h6_baseline"), experiments=REGISTRY
    )
    assert manifest.status == "completed"


async def test_resume_with_missing_run_json_raises_instead_of_a_silent_fresh_run(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(RunNotFoundError, match="run.json"):
        await _run(tmp_path, "nothing-here", client=client, resume=True)
    assert client.submitted == []


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(3)])
async def test_interrupt_leaves_run_json_interrupted_not_running(
    tmp_path: Path, exc: BaseException
) -> None:
    client = FakeComfyRunnerClient()
    client.submit_error = exc  # type: ignore[assignment]
    with pytest.raises(type(exc)):
        await _run(tmp_path, "r-int", client=client)
    data = json.loads((_run_dir(tmp_path, "r-int") / "run.json").read_text(encoding="utf-8"))
    assert data["status"] == "interrupted"


def test_ledger_maps_interrupted_run_status_to_aborted(tmp_path: Path) -> None:
    from agent.ledger import ingest, open_ledger_reader

    out = tmp_path / "output"
    rd = out / "runs" / "r1"
    rd.mkdir(parents=True)
    (rd / "run.json").write_text(
        json.dumps({"run_id": "r1", "recipe_sha256": "a" * 64, "status": "interrupted"}),
        encoding="utf-8",
    )
    db = tmp_path / "l.db"
    ingest(db, output_root=out, state_dir=tmp_path / "state")
    conn = open_ledger_reader(db)
    try:
        assert conn.execute("SELECT status FROM runs").fetchone()[0] == "aborted"
        assert conn.execute("SELECT count(*) FROM ingest_issues").fetchone()[0] == 0
    finally:
        conn.close()
