-- Machine Witchcraft experiment ledger schema v1 (normative DDL from Phase 1 Inc 5).
-- Executed statement-by-statement (split on ';') inside a single migration txn.
-- Never uses executescript() or triggers.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version      INTEGER PRIMARY KEY,
    applied_at   TEXT    NOT NULL,
    description  TEXT    NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS file_hash_cache (
    path         TEXT    NOT NULL PRIMARY KEY,
    size         INTEGER NOT NULL,
    mtime_ns     INTEGER NOT NULL,
    sha256       TEXT    NOT NULL CHECK (length(sha256) = 64)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS ingest_issues (
    issue_id     INTEGER PRIMARY KEY,
    source_path  TEXT    NOT NULL,
    line_no      INTEGER,
    code         TEXT    NOT NULL,
    detail       TEXT,
    seen_at      TEXT    NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS ix_ingest_issues_code ON ingest_issues (code, source_path);

CREATE TABLE IF NOT EXISTS wardrobe_modes (
    mode TEXT NOT NULL PRIMARY KEY
) STRICT, WITHOUT ROWID;
INSERT OR IGNORE INTO wardrobe_modes (mode) VALUES ('clothed'), ('nude'), ('nude_draped');

CREATE TABLE IF NOT EXISTS images (
    image_sha256  TEXT    NOT NULL PRIMARY KEY CHECK (length(image_sha256) = 64),
    width         INTEGER CHECK (width  > 0),
    height        INTEGER CHECK (height > 0),
    byte_size     INTEGER,
    path_hint     TEXT
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS pod_sessions (
    session_id      TEXT NOT NULL PRIMARY KEY
                    CHECK (length(session_id) = 36 AND session_id = lower(session_id)),
    pod_name        TEXT NOT NULL UNIQUE,
    pod_id          TEXT,
    state           TEXT NOT NULL CHECK (state IN
                      ('creating','booting','ready','degraded','terminating','terminated','failed')),
    gpu_type_id     TEXT,
    datacenter_id   TEXT,
    image_ref       TEXT,
    price_per_hr    REAL CHECK (price_per_hr >= 0),
    cap_usd         REAL CHECK (cap_usd > 0),
    created_at      TEXT NOT NULL,
    ready_at        TEXT,
    ended_at        TEXT,
    end_reason      TEXT,
    ended_at_source TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (ended_at_source IN ('mac','watchdog_log','runpod_api','unknown')),
    billed_usd      REAL CHECK (billed_usd >= 0),
    est_cost_usd    REAL GENERATED ALWAYS AS (
        CASE WHEN ended_at IS NOT NULL AND price_per_hr IS NOT NULL
             THEN round(price_per_hr * (julianday(ended_at) - julianday(created_at)) * 24.0, 4) END
    ) VIRTUAL,
    CHECK (ended_at IS NULL OR ended_at >= created_at)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS ux_pod_sessions_pod_id ON pod_sessions (pod_id) WHERE pod_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_pod_sessions_created ON pod_sessions (created_at);

CREATE TABLE IF NOT EXISTS pod_events (
    event_id     INTEGER PRIMARY KEY,
    event_key    TEXT NOT NULL UNIQUE CHECK (length(event_key) = 64),
    session_id   TEXT NOT NULL REFERENCES pod_sessions (session_id) DEFERRABLE INITIALLY DEFERRED,
    ts           TEXT NOT NULL,
    kind         TEXT NOT NULL,
    detail_json  TEXT CHECK (detail_json IS NULL OR json_valid(detail_json))
) STRICT;
CREATE INDEX IF NOT EXISTS ix_pod_events_kind_ts ON pod_events (kind, ts);
CREATE INDEX IF NOT EXISTS ix_pod_events_session ON pod_events (session_id, ts);

CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT NOT NULL PRIMARY KEY
                   CHECK (length(run_id) = 36 AND run_id = lower(run_id)),
    recipe_name    TEXT NOT NULL,
    recipe_sha256  TEXT NOT NULL CHECK (length(recipe_sha256) = 64),
    character_id   TEXT NOT NULL,
    wardrobe_mode  TEXT NOT NULL REFERENCES wardrobe_modes (mode),
    git_commit     TEXT,
    git_dirty      INTEGER CHECK (git_dirty IN (0,1)),
    created_at     TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'running'
                   CHECK (status IN ('running','completed','failed','aborted')),
    overrides_json TEXT CHECK (overrides_json IS NULL OR json_valid(overrides_json))
) STRICT;
CREATE INDEX IF NOT EXISTS ix_runs_recipe ON runs (recipe_sha256);
CREATE INDEX IF NOT EXISTS ix_runs_created ON runs (created_at);

CREATE TABLE IF NOT EXISTS stages (
    stage_id           TEXT NOT NULL PRIMARY KEY
                       CHECK (length(stage_id) = 36 AND stage_id = lower(stage_id)),
    run_id             TEXT REFERENCES runs (run_id) DEFERRABLE INITIALLY DEFERRED,
    stage_index        INTEGER NOT NULL CHECK (stage_index >= 0),
    stage_name         TEXT NOT NULL,
    attempt            INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    kind               TEXT NOT NULL CHECK (kind IN ('txt2img','img2img')),
    parent_stage_id    TEXT REFERENCES stages (stage_id) DEFERRABLE INITIALLY DEFERRED,
    input_image_sha256 TEXT CHECK (input_image_sha256 IS NULL OR length(input_image_sha256) = 64),
    parent_link_basis  TEXT NOT NULL DEFAULT 'none'
                       CHECK (parent_link_basis IN ('meta','legacy_mode_text','input_hash','none')),
    session_id         TEXT REFERENCES pod_sessions (session_id) DEFERRABLE INITIALLY DEFERRED,
    prompt_id          TEXT,
    state              TEXT NOT NULL CHECK (state IN
                         ('planned','submitted','completed','downloaded','qa_done','failed')),
    error              TEXT,
    seed               INTEGER,
    character_id       TEXT,
    wardrobe_mode      TEXT REFERENCES wardrobe_modes (mode),
    pose_id            TEXT,
    scene_group        TEXT,
    image_sha256       TEXT REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    image_path         TEXT,
    workflow_path      TEXT,
    meta_path          TEXT NOT NULL,
    qa_path            TEXT,
    workflow_sha256    TEXT CHECK (workflow_sha256 IS NULL OR length(workflow_sha256) = 64),
    prompt_sha256      TEXT CHECK (prompt_sha256 IS NULL OR length(prompt_sha256) = 64),
    stage_spec_json    TEXT NOT NULL CHECK (json_valid(stage_spec_json)),
    spec_origin        TEXT NOT NULL CHECK (spec_origin IN ('recipe','legacy')),
    meta_schema_version INTEGER,
    hash_status        TEXT CHECK (hash_status IN ('ok','partial','unavailable')),
    gpu_seconds        REAL CHECK (gpu_seconds >= 0),
    started_at         TEXT,
    finished_at        TEXT,
    source_meta_sha256 TEXT NOT NULL CHECK (length(source_meta_sha256) = 64),
    unet               TEXT GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.unet')) VIRTUAL,
    denoise            REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.denoise')) VIRTUAL,
    steps              INTEGER GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.sampler.steps')) VIRTUAL,
    guidance           REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.sampler.guidance')) VIRTUAL,
    pulid_weight       REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.pulid.weight')) VIRTUAL,
    controlnet_strength REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.controlnet.strength')) VIRTUAL,
    face_detailer_denoise REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.face_detailer.denoise')) VIRTUAL,
    patch_msd          INTEGER GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.patch_model_sampling_dims')) VIRTUAL,
    UNIQUE (run_id, stage_index, attempt),
    CHECK (state NOT IN ('downloaded','qa_done') OR image_sha256 IS NOT NULL),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS ux_stages_prompt_id  ON stages (prompt_id) WHERE prompt_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_image   ON stages (image_sha256)    WHERE image_sha256 IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_parent  ON stages (parent_stage_id) WHERE parent_stage_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_session ON stages (session_id)      WHERE session_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_recent  ON stages (finished_at DESC) WHERE image_sha256 IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_preset  ON stages (character_id, wardrobe_mode, pose_id, stage_name, finished_at DESC)
    WHERE image_sha256 IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_kind_gpu ON stages (kind, gpu_seconds) WHERE gpu_seconds IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_scene   ON stages (scene_group, stage_index) WHERE scene_group IS NOT NULL;

CREATE TABLE IF NOT EXISTS stage_loras (
    stage_id    TEXT    NOT NULL REFERENCES stages (stage_id) ON DELETE CASCADE,
    path_kind   TEXT    NOT NULL CHECK (path_kind IN ('body','face')),
    position    INTEGER NOT NULL CHECK (position >= 0),
    lora_name   TEXT    NOT NULL,
    strength    REAL    NOT NULL,
    sha256      TEXT    CHECK (sha256 IS NULL OR length(sha256) = 64),
    PRIMARY KEY (stage_id, path_kind, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_stage_loras_name ON stage_loras (lora_name, strength);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT NOT NULL PRIMARY KEY,
    title         TEXT NOT NULL,
    knob          TEXT NOT NULL,
    hypothesis    TEXT,
    status        TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','decided','abandoned')),
    decision      TEXT
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS experiment_arms (
    experiment_id TEXT NOT NULL REFERENCES experiments (experiment_id) ON DELETE CASCADE,
    arm           TEXT NOT NULL,
    description   TEXT,
    is_baseline   INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0,1)),
    PRIMARY KEY (experiment_id, arm)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS experiment_members (
    experiment_id TEXT NOT NULL,
    arm           TEXT NOT NULL,
    stage_id      TEXT NOT NULL REFERENCES stages (stage_id) DEFERRABLE INITIALLY DEFERRED,
    pair_key      TEXT NOT NULL,
    PRIMARY KEY (experiment_id, stage_id),
    UNIQUE (experiment_id, pair_key, arm),
    FOREIGN KEY (experiment_id, arm) REFERENCES experiment_arms (experiment_id, arm) ON DELETE CASCADE
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_expmem_stage ON experiment_members (stage_id);

CREATE TABLE IF NOT EXISTS qa_reports (
    qa_id              INTEGER PRIMARY KEY,
    image_sha256       TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    evaluator_version  TEXT NOT NULL,
    thresholds_sha256  TEXT NOT NULL CHECK (length(thresholds_sha256) = 64),
    stage_id           TEXT REFERENCES stages (stage_id) DEFERRABLE INITIALLY DEFERRED,
    wardrobe_mode      TEXT REFERENCES wardrobe_modes (mode),
    overall            TEXT NOT NULL CHECK (overall IN ('pass','warn','fail','incomplete')),
    computed_at        TEXT NOT NULL,
    errors_json        TEXT CHECK (errors_json IS NULL OR json_valid(errors_json)),
    source_path        TEXT NOT NULL,
    UNIQUE (image_sha256, evaluator_version, thresholds_sha256)
) STRICT;
CREATE INDEX IF NOT EXISTS ix_qa_reports_latest ON qa_reports (image_sha256, computed_at DESC, qa_id DESC);
CREATE INDEX IF NOT EXISTS ix_qa_reports_stage  ON qa_reports (stage_id) WHERE stage_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS qa_metrics (
    qa_id       INTEGER NOT NULL REFERENCES qa_reports (qa_id) ON DELETE CASCADE,
    metric      TEXT    NOT NULL,
    value       REAL,
    verdict     TEXT    NOT NULL CHECK (verdict IN ('pass','warn','fail','skip','error')),
    gating      INTEGER NOT NULL CHECK (gating     IN (0,1)),
    calibrated  INTEGER NOT NULL CHECK (calibrated IN (0,1)),
    band_json   TEXT    CHECK (band_json    IS NULL OR json_valid(band_json)),
    details_json TEXT   CHECK (details_json IS NULL OR json_valid(details_json)),
    PRIMARY KEY (qa_id, metric),
    CHECK (verdict <> 'fail' OR (gating = 1 AND calibrated = 1)),
    CHECK (verdict IN ('skip','error') OR value IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_qa_metrics_metric ON qa_metrics (metric, qa_id, value, verdict);

CREATE TABLE IF NOT EXISTS vision_critiques (
    image_sha256  TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    model         TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL CHECK (length(prompt_sha256) = 64),
    created_at    TEXT NOT NULL,
    calibrated    INTEGER NOT NULL DEFAULT 0 CHECK (calibrated IN (0,1)),
    result_json   TEXT NOT NULL CHECK (json_valid(result_json)),
    face_pasted   INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.face_looks_pasted_or_mismatched')) VIRTUAL,
    plastic_1_10  INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.skin_plastic_1_to_10')) VIRTUAL,
    hands_bad     INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.hands_defective')) VIRTUAL,
    body_ok       INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.body_matches_brief')) VIRTUAL,
    PRIMARY KEY (image_sha256, model, prompt_sha256)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS labels (
    image_sha256 TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    rater        TEXT NOT NULL,
    field        TEXT NOT NULL,
    ts           TEXT NOT NULL,
    value        TEXT,
    path_hint    TEXT,
    PRIMARY KEY (image_sha256, rater, field, ts)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_labels_field ON labels (field, image_sha256, rater, ts, value);

CREATE VIEW IF NOT EXISTS v_labels_current AS
SELECT l.image_sha256, l.rater, l.field, l.value, l.ts
FROM labels l
WHERE l.value IS NOT NULL
  AND l.ts = (SELECT max(m.ts) FROM labels m
              WHERE m.image_sha256 = l.image_sha256 AND m.rater = l.rater AND m.field = l.field);

CREATE VIEW IF NOT EXISTS v_qa_current AS
SELECT r.*
FROM qa_reports r
WHERE r.qa_id = (SELECT r2.qa_id FROM qa_reports r2
                 WHERE r2.image_sha256 = r.image_sha256
                 ORDER BY r2.computed_at DESC, r2.qa_id DESC LIMIT 1);

CREATE VIEW IF NOT EXISTS v_stage_cost AS
SELECT s.stage_id, s.run_id, s.session_id,
       s.gpu_seconds,
       round(s.gpu_seconds * p.price_per_hr / 3600.0, 5) AS est_stage_usd
FROM stages s JOIN pod_sessions p ON p.session_id = s.session_id
WHERE s.gpu_seconds IS NOT NULL AND p.price_per_hr IS NOT NULL;
