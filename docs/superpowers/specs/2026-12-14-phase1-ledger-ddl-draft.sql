-- =============================================================================
-- Machine Witchcraft -- experiment ledger, DDL DRAFT v1   (2026-12-14)
-- Author: sql-schema-expert.  Status: DRAFT for Phase 1 Inc 5.  NOT a migration,
-- NOT wired into code.  Loaded and smoke-tested against SQLite 3.53 in memory.
--
-- WHAT THIS IS: a DERIVED INDEX over sidecar files.  ledger.db may be deleted at
-- any time and rebuilt.  The ONLY non-derivable inputs are file-based:
--     output/labels.jsonl          (human judgements -- IRREPLACEABLE, back it up)
--     logs/pod_sessions.jsonl      (pod lifecycle/cost -- IRREPLACEABLE)
--     configs/experiments.json     (experiment/arm definitions, tracked in git)
-- Everything else comes from <name>.meta.json / .qa.json / .workflow.json.
--
-- REQUIRES SQLite >= 3.38 (STRICT 3.37, generated cols 3.31, json_* built in).
-- The opener must assert sqlite3.sqlite_version_info >= (3, 38, 0) and refuse
-- to open otherwise.  (Python 3.14 on macOS ships far newer; this is a guard.)
--
-- CONVENTIONS
--   * Every table STRICT.  Booleans are INTEGER CHECK (x IN (0,1)).
--   * Timestamps: TEXT, UTC, ISO-8601 with trailing Z (julianday()/date() read it).
--   * UUIDs: lowercase, hyphenated, 36 chars, CHECKed.  (The engram-era
--     hex-vs-dashed session_id join bug dies at INSERT time here.)
--   * Hashes: lowercase hex sha256, 64 chars, CHECKed.  TEXT not BLOB so
--     `sqlite3 ledger.db` is human-readable; scale is thousands of rows, the
--     2x key width is irrelevant.
--   * Stable enums (verdict, state, kind) use CHECK.  Enums that WILL grow
--     (wardrobe_mode) use a lookup table + FK: growing them is an INSERT, not
--     a table rebuild.
--   * Cross-table FKs that ingest may resolve out of order are
--     DEFERRABLE INITIALLY DEFERRED; ingest runs one transaction per run/file.
--   * No triggers (keeps the file splittable on ';' for conn.execute() per repo
--     convention -- never executescript() in production code).
-- =============================================================================

-- ---- connection preamble: run on EVERY connection (not part of a migration) --
-- journal_mode is persistent in the file header, the rest are per-connection.
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;        -- WAL+NORMAL: durable across app crash; may lose last txn on power loss. Fine: derived data.
PRAGMA foreign_keys = ON;           -- per connection, off by default!
PRAGMA busy_timeout = 5000;         -- MILLISECONDS here. (sqlite3.connect(timeout=5.0) is SECONDS; set one, not both wrong.)
PRAGMA temp_store = MEMORY;
PRAGMA journal_size_limit = 67108864;   -- cap the -wal file at 64 MB after checkpoint
-- Writers: sqlite3.connect(path, isolation_level=None) and issue explicit
--   BEGIN IMMEDIATE ... COMMIT   (avoids deferred read->write upgrade SQLITE_BUSY)
-- Readers (contact sheet, sheet --last N): connect("file:ledger.db?mode=ro", uri=True)
--   then PRAGMA query_only = ON.  Keep read txns short (snapshot rows into memory,
--   then render HTML) so they never pin the WAL and starve checkpoints.

-- =============================================================================
-- 0. Schema versioning
-- =============================================================================
-- PRAGMA user_version is AUTHORITATIVE (matches the spec).  schema_migrations is
-- the human-readable log.  Both are written inside the same migration txn, and
-- user_version is transactional in SQLite, so they cannot disagree.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version      INTEGER PRIMARY KEY,
    applied_at   TEXT    NOT NULL,
    description  TEXT    NOT NULL
) STRICT;

-- Ingest bookkeeping (survives rebuild-in-place; safe to drop any time).
CREATE TABLE IF NOT EXISTS file_hash_cache (
    path         TEXT    NOT NULL PRIMARY KEY,   -- repo-relative
    size         INTEGER NOT NULL,
    mtime_ns     INTEGER NOT NULL,
    sha256       TEXT    NOT NULL CHECK (length(sha256) = 64)
) STRICT, WITHOUT ROWID;

-- Things ingest tolerated instead of crashing on (legacy sidecars, unknown
-- label fields, unresolved parents, session ids absent from the JSONL...).
-- `ledger verify` reports from here.  Truncated at the start of each rebuild.
CREATE TABLE IF NOT EXISTS ingest_issues (
    issue_id     INTEGER PRIMARY KEY,
    source_path  TEXT    NOT NULL,
    line_no      INTEGER,
    code         TEXT    NOT NULL,   -- 'legacy_no_workflow','parent_unresolved','unknown_session','bad_json',...
    detail       TEXT,
    seen_at      TEXT    NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS ix_ingest_issues_code ON ingest_issues (code, source_path);

-- =============================================================================
-- 1. Lookups
-- =============================================================================
CREATE TABLE IF NOT EXISTS wardrobe_modes (
    mode TEXT NOT NULL PRIMARY KEY
) STRICT, WITHOUT ROWID;
INSERT OR IGNORE INTO wardrobe_modes (mode) VALUES ('clothed'), ('nude'), ('nude_draped');

-- =============================================================================
-- 2. Images: registry of content hashes (any PNG we score/label, run or not)
-- =============================================================================
-- A row exists for every sha256 referenced by stages/qa/labels/critiques, so
-- historical renders (hero5), gold references and fixtures are first-class.
-- Identical bytes from two renders collapse to one image row (deterministic
-- re-runs on the same GPU do produce byte-identical PNGs).  Never assume 1 image = 1 stage.
CREATE TABLE IF NOT EXISTS images (
    image_sha256  TEXT    NOT NULL PRIMARY KEY CHECK (length(image_sha256) = 64),
    width         INTEGER CHECK (width  > 0),
    height        INTEGER CHECK (height > 0),
    byte_size     INTEGER,
    path_hint     TEXT                           -- last known repo-relative path; NOT a key
) STRICT, WITHOUT ROWID;

-- =============================================================================
-- 3. Pod sessions and cost  (source: logs/pod_sessions.jsonl, folded in file order)
-- =============================================================================
CREATE TABLE IF NOT EXISTS pod_sessions (
    session_id      TEXT NOT NULL PRIMARY KEY
                    CHECK (length(session_id) = 36 AND session_id = lower(session_id)),
    pod_name        TEXT NOT NULL UNIQUE,            -- idempotency key from the spec
    pod_id          TEXT,                            -- NULL until create returns
    state           TEXT NOT NULL CHECK (state IN
                      ('creating','booting','ready','degraded','terminating','terminated','failed')),
    gpu_type_id     TEXT,
    datacenter_id   TEXT,
    image_ref       TEXT,
    price_per_hr    REAL CHECK (price_per_hr >= 0),  -- from the create response, never hardcoded
    cap_usd         REAL CHECK (cap_usd > 0),
    created_at      TEXT NOT NULL,                   -- billing starts here, not at ready_at
    ready_at        TEXT,
    ended_at        TEXT,
    end_reason      TEXT,                            -- operator_down|idle_watchdog|cap|boot_timeout|recovery_replace|...
    -- A pod killed by its OWN watchdog never tells the Mac when it died.  Say how
    -- much to trust ended_at instead of pretending.
    ended_at_source TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (ended_at_source IN ('mac','watchdog_log','runpod_api','unknown')),
    billed_usd      REAL CHECK (billed_usd >= 0),    -- reconciled from RunPod billing, authoritative when present
    -- Estimate: only when we know both ends.  Still-running / unknown-end sessions
    -- are NULL here and handled explicitly by the spend queries.
    est_cost_usd    REAL GENERATED ALWAYS AS (
        CASE WHEN ended_at IS NOT NULL AND price_per_hr IS NOT NULL
             THEN round(price_per_hr * (julianday(ended_at) - julianday(created_at)) * 24.0, 4) END
    ) VIRTUAL,
    CHECK (ended_at IS NULL OR ended_at >= created_at)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS ux_pod_sessions_pod_id ON pod_sessions (pod_id) WHERE pod_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_pod_sessions_created ON pod_sessions (created_at);

-- One row per JSONL line.  event_key = sha256(canonical line) => re-ingest is a no-op
-- (two identical-second events of the same kind still get distinct keys only if
-- their payload differs; the writer must include a monotonically increasing `seq`).
CREATE TABLE IF NOT EXISTS pod_events (
    event_id     INTEGER PRIMARY KEY,
    event_key    TEXT NOT NULL UNIQUE CHECK (length(event_key) = 64),
    session_id   TEXT NOT NULL REFERENCES pod_sessions (session_id) DEFERRABLE INITIALLY DEFERRED,
    ts           TEXT NOT NULL,
    kind         TEXT NOT NULL,          -- 'recovery_step1','tunnel_restart','boot_timeout',...
    detail_json  TEXT CHECK (detail_json IS NULL OR json_valid(detail_json))
) STRICT;
CREATE INDEX IF NOT EXISTS ix_pod_events_kind_ts ON pod_events (kind, ts);
CREATE INDEX IF NOT EXISTS ix_pod_events_session ON pod_events (session_id, ts);

-- =============================================================================
-- 4. Runs and stages  (source: meta.json; run.json if the spec adds it -- see report)
-- =============================================================================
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

-- stage_id for LEGACY renders (no run, no uuid in meta) is deterministic:
--   uuid5(NAMESPACE_MW_LEDGER, image_sha256)   -> rebuilding twice gives the same key.
CREATE TABLE IF NOT EXISTS stages (
    stage_id           TEXT NOT NULL PRIMARY KEY
                       CHECK (length(stage_id) = 36 AND stage_id = lower(stage_id)),
    run_id             TEXT REFERENCES runs (run_id) DEFERRABLE INITIALLY DEFERRED,   -- NULL = legacy / ad-hoc render
    stage_index        INTEGER NOT NULL CHECK (stage_index >= 0),
    stage_name         TEXT NOT NULL,              -- legacy adapter maps stage 1->'pose_lock', 2->'refine'
    attempt            INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    kind               TEXT NOT NULL CHECK (kind IN ('txt2img','img2img')),
    parent_stage_id    TEXT REFERENCES stages (stage_id) DEFERRABLE INITIALLY DEFERRED,
    input_image_sha256 TEXT CHECK (input_image_sha256 IS NULL OR length(input_image_sha256) = 64),  -- NO FK: parent png may be unknown
    parent_link_basis  TEXT NOT NULL DEFAULT 'none'
                       CHECK (parent_link_basis IN ('meta','legacy_mode_text','input_hash','none')),
    session_id         TEXT REFERENCES pod_sessions (session_id) DEFERRABLE INITIALLY DEFERRED,
    prompt_id          TEXT,                       -- ComfyUI prompt id (client-generated per spec)
    state              TEXT NOT NULL CHECK (state IN
                         ('planned','submitted','completed','downloaded','qa_done','failed')),
    error              TEXT,
    seed               INTEGER,
    -- denormalised from runs / legacy adapter so presets & sheets need no join and
    -- legacy renders (run_id NULL) participate.  Written ONLY by ingest.
    character_id       TEXT,
    wardrobe_mode      TEXT REFERENCES wardrobe_modes (mode),
    pose_id            TEXT,                       -- e.g. 'pose_one_arm_sway'; spec must put this in meta (see report)
    scene_group        TEXT,                       -- legacy grouping = parent directory name
    image_sha256       TEXT REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,  -- NULL until downloaded
    image_path         TEXT,
    workflow_path      TEXT,                       -- NULL for pre-2026-12 renders
    meta_path          TEXT NOT NULL,
    qa_path            TEXT,
    workflow_sha256    TEXT CHECK (workflow_sha256 IS NULL OR length(workflow_sha256) = 64),
    prompt_sha256      TEXT CHECK (prompt_sha256 IS NULL OR length(prompt_sha256) = 64),
    -- StageSpec.model_dump(mode='json') for new renders; for legacy renders the
    -- adapter NORMALISES the old ad-hoc meta into the same shape (spec_origin='legacy').
    stage_spec_json    TEXT NOT NULL CHECK (json_valid(stage_spec_json)),
    spec_origin        TEXT NOT NULL CHECK (spec_origin IN ('recipe','legacy')),
    meta_schema_version INTEGER,                   -- NULL for legacy
    hash_status        TEXT CHECK (hash_status IN ('ok','partial','unavailable')),
    gpu_seconds        REAL CHECK (gpu_seconds >= 0),
    started_at         TEXT,
    finished_at        TEXT,
    source_meta_sha256 TEXT NOT NULL CHECK (length(source_meta_sha256) = 64),   -- upsert guard: skip if unchanged
    -- Hot A/B knobs, derived from the JSON so they can never drift from it, indexable,
    -- and addable later with ALTER TABLE ADD COLUMN ... VIRTUAL (no rebuild).
    unet               TEXT GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.unet')) VIRTUAL,
    denoise            REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.denoise')) VIRTUAL,
    steps              INTEGER GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.sampler.steps')) VIRTUAL,
    guidance           REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.sampler.guidance')) VIRTUAL,
    pulid_weight       REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.pulid.weight')) VIRTUAL,
    controlnet_strength REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.controlnet.strength')) VIRTUAL,
    face_detailer_denoise REAL GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.face_detailer.denoise')) VIRTUAL,
    patch_msd          INTEGER GENERATED ALWAYS AS (json_extract(stage_spec_json, '$.patch_model_sampling_dims')) VIRTUAL,
    UNIQUE (run_id, stage_index, attempt),         -- NULL run_id (legacy) never collides
    CHECK (state NOT IN ('downloaded','qa_done') OR image_sha256 IS NOT NULL),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS ux_stages_prompt_id  ON stages (prompt_id) WHERE prompt_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_image   ON stages (image_sha256)    WHERE image_sha256 IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_parent  ON stages (parent_stage_id) WHERE parent_stage_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_stages_session ON stages (session_id)      WHERE session_id IS NOT NULL;
-- sheet --last N  (newest finished renders first)
CREATE INDEX IF NOT EXISTS ix_stages_recent  ON stages (finished_at DESC) WHERE image_sha256 IS NOT NULL;
-- presets / winning recipes: equality on the 4-part key, then recency
CREATE INDEX IF NOT EXISTS ix_stages_preset  ON stages (character_id, wardrobe_mode, pose_id, stage_name, finished_at DESC)
    WHERE image_sha256 IS NOT NULL;
-- budget estimate: median gpu_seconds per kind
CREATE INDEX IF NOT EXISTS ix_stages_kind_gpu ON stages (kind, gpu_seconds) WHERE gpu_seconds IS NOT NULL;
-- legacy grouping / sheet --dir
CREATE INDEX IF NOT EXISTS ix_stages_scene   ON stages (scene_group, stage_index) WHERE scene_group IS NOT NULL;

-- LoRA stacks as rows (E1 "skin LoRA trim" = WHERE lora_name=... GROUP BY strength).
-- Genuinely relational (ordered, repeating, queried by member) => not JSON.
-- The same data also lives in stage_spec_json; ingest writes both from one parse.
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

-- =============================================================================
-- 5. Experiments / A-B groupings
--    Definitions: configs/experiments.json (tracked).  Membership: meta.json
--    "experiment": {"id","arm","pair_key"} for new renders, or explicit
--    image_sha256 lists in experiments.json for legacy renders.
-- =============================================================================
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT NOT NULL PRIMARY KEY,     -- 'E1','E2','E3'
    title         TEXT NOT NULL,
    knob          TEXT NOT NULL,                 -- human description of the ONE varied thing
    hypothesis    TEXT,
    status        TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','decided','abandoned')),
    decision      TEXT
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS experiment_arms (
    experiment_id TEXT NOT NULL REFERENCES experiments (experiment_id) ON DELETE CASCADE,
    arm           TEXT NOT NULL,                 -- 'baseline','fd_stage2_only','fd_pulid'
    description   TEXT,
    is_baseline   INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0,1)),
    PRIMARY KEY (experiment_id, arm)
) STRICT, WITHOUT ROWID;

-- pair_key = the stratum that must match across arms (e.g. 'seed920001/H6').
-- UNIQUE(experiment, pair_key, arm) is what makes it a ONE-KNOB comparison: for
-- a given pair there is exactly one render per arm (final attempt only).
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

-- =============================================================================
-- 6. QA  (source: .qa.json).  Keyed by image content, NOT by stage, so scored
--    history and un-run renders work.  The key includes thresholds_sha256: the
--    SAME image re-scored under recalibrated thresholds is a different row,
--    not an overwrite (spec contract keyed only on evaluator_version -- wrong).
-- =============================================================================
CREATE TABLE IF NOT EXISTS qa_reports (
    qa_id              INTEGER PRIMARY KEY,      -- internal handle; NOT stable across rebuilds, never exported
    image_sha256       TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    evaluator_version  TEXT NOT NULL,
    thresholds_sha256  TEXT NOT NULL CHECK (length(thresholds_sha256) = 64),
    stage_id           TEXT REFERENCES stages (stage_id) DEFERRABLE INITIALLY DEFERRED,   -- NULL for stage-less images
    wardrobe_mode      TEXT REFERENCES wardrobe_modes (mode),
    overall            TEXT NOT NULL CHECK (overall IN ('pass','warn','fail','incomplete')),
    computed_at        TEXT NOT NULL,
    errors_json        TEXT CHECK (errors_json IS NULL OR json_valid(errors_json)),
    source_path        TEXT NOT NULL,
    UNIQUE (image_sha256, evaluator_version, thresholds_sha256)   -- the upsert key
) STRICT;
CREATE INDEX IF NOT EXISTS ix_qa_reports_latest ON qa_reports (image_sha256, computed_at DESC, qa_id DESC);
CREATE INDEX IF NOT EXISTS ix_qa_reports_stage  ON qa_reports (stage_id) WHERE stage_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS qa_metrics (
    qa_id       INTEGER NOT NULL REFERENCES qa_reports (qa_id) ON DELETE CASCADE,
    metric      TEXT    NOT NULL,                -- 'identity_cosine','skin_hf_masked','clothing_leak_ratio',...
    value       REAL,                            -- NULL when verdict in ('skip','error')
    verdict     TEXT    NOT NULL CHECK (verdict IN ('pass','warn','fail','skip','error')),
    gating      INTEGER NOT NULL CHECK (gating     IN (0,1)),
    calibrated  INTEGER NOT NULL CHECK (calibrated IN (0,1)),
    band_json   TEXT    CHECK (band_json    IS NULL OR json_valid(band_json)),     -- schemaless per metric
    details_json TEXT   CHECK (details_json IS NULL OR json_valid(details_json)),  -- schemaless per metric
    PRIMARY KEY (qa_id, metric),
    -- the spec's aggregation rule, enforced where it is stored: only a calibrated
    -- gating metric may carry 'fail'... (uncalibrated fail is recorded as 'warn')
    CHECK (verdict <> 'fail' OR (gating = 1 AND calibrated = 1)),
    CHECK (verdict IN ('skip','error') OR value IS NOT NULL)
) STRICT, WITHOUT ROWID;
-- calibration scans one metric across all images; covering so no table touch.
CREATE INDEX IF NOT EXISTS ix_qa_metrics_metric ON qa_metrics (metric, qa_id, value, verdict);

-- Advisory only.  Key = (image, model, prompt version) per spec.
CREATE TABLE IF NOT EXISTS vision_critiques (
    image_sha256  TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    model         TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL CHECK (length(prompt_sha256) = 64),
    created_at    TEXT NOT NULL,
    calibrated    INTEGER NOT NULL DEFAULT 0 CHECK (calibrated IN (0,1)),
    result_json   TEXT NOT NULL CHECK (json_valid(result_json)),    -- VisionCritique, versioned by prompt_sha256
    -- fields the agreement queries need, derived (no drift):
    face_pasted   INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.face_looks_pasted_or_mismatched')) VIRTUAL,
    plastic_1_10  INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.skin_plastic_1_to_10')) VIRTUAL,
    hands_bad     INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.hands_defective')) VIRTUAL,
    body_ok       INTEGER GENERATED ALWAYS AS (json_extract(result_json, '$.body_matches_brief')) VIRTUAL,
    PRIMARY KEY (image_sha256, model, prompt_sha256)
) STRICT, WITHOUT ROWID;

-- =============================================================================
-- 7. Human labels  (source: output/labels.jsonl, append-only)
--    Append-only history: re-labelling adds a row; the CURRENT value is the
--    latest ts (view below).  value NULL = retraction.  `field` is deliberately
--    NOT a CHECK enum: labels.jsonl is irreplaceable and the field set will
--    evolve; unknown fields are ingested, and `calibrate` decides what to use.
--    Reserved field: 'preset_winner' (value 'true') pins a winning recipe.
-- =============================================================================
CREATE TABLE IF NOT EXISTS labels (
    image_sha256 TEXT NOT NULL REFERENCES images (image_sha256) DEFERRABLE INITIALLY DEFERRED,
    rater        TEXT NOT NULL,
    field        TEXT NOT NULL,
    ts           TEXT NOT NULL,
    value        TEXT,
    path_hint    TEXT,
    PRIMARY KEY (image_sha256, rater, field, ts)       -- re-ingesting the file is a no-op
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_labels_field ON labels (field, image_sha256, rater, ts, value);

-- =============================================================================
-- 8. Views
-- =============================================================================
CREATE VIEW IF NOT EXISTS v_labels_current AS
SELECT l.image_sha256, l.rater, l.field, l.value, l.ts
FROM labels l
WHERE l.value IS NOT NULL
  AND l.ts = (SELECT max(m.ts) FROM labels m
              WHERE m.image_sha256 = l.image_sha256 AND m.rater = l.rater AND m.field = l.field);

-- latest QA report per image (any evaluator/threshold set)
CREATE VIEW IF NOT EXISTS v_qa_current AS
SELECT r.*
FROM qa_reports r
WHERE r.qa_id = (SELECT r2.qa_id FROM qa_reports r2
                 WHERE r2.image_sha256 = r.image_sha256
                 ORDER BY r2.computed_at DESC, r2.qa_id DESC LIMIT 1);

-- per-stage dollar cost attribution.  gpu_seconds is submit->outputs wall time
-- (includes queue + model load): an estimate, labelled as such.
CREATE VIEW IF NOT EXISTS v_stage_cost AS
SELECT s.stage_id, s.run_id, s.session_id,
       s.gpu_seconds,
       round(s.gpu_seconds * p.price_per_hr / 3600.0, 5) AS est_stage_usd
FROM stages s JOIN pod_sessions p ON p.session_id = s.session_id
WHERE s.gpu_seconds IS NOT NULL AND p.price_per_hr IS NOT NULL;

-- =============================================================================
-- v1 is recorded by the migration runner, in the SAME transaction as the DDL:
--   INSERT INTO schema_migrations VALUES (1, <utc now>, 'initial ledger');
--   PRAGMA user_version = 1;
-- =============================================================================
