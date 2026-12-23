-- The business database: what happened since the clone went online, and the owner's settings for it.
-- Times are ISO 8601 UTC strings of one length, JSON is text.

CREATE TABLE users (
    id TEXT PRIMARY KEY,
    external_id TEXT,
    nickname TEXT,
    contact_key TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE UNIQUE INDEX users_external_id_uq ON users (external_id) WHERE external_id IS NOT NULL;

CREATE TABLE characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    owner_rules TEXT NOT NULL DEFAULT '',
    model_config TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE user_character_states (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    disclosure_tier TEXT NOT NULL CHECK (disclosure_tier IN ('stranger', 'acquaintance', 'close', 'self')),
    reply_mode TEXT NOT NULL CHECK (reply_mode IN ('auto', 'draft', 'off')),
    inbound_version INTEGER NOT NULL DEFAULT 0,
    last_dream_at TEXT,
    message_count INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX user_character_states_scope_uq ON user_character_states (user_id, character_id);

CREATE TABLE channels (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters (id),
    name TEXT NOT NULL,
    platform TEXT,
    token_sha256 TEXT,
    can_push INTEGER NOT NULL DEFAULT 0,
    strategy TEXT CHECK (strategy IN ('immediate', 'im')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE reply_runs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    channel_id TEXT REFERENCES channels (id),
    trigger TEXT NOT NULL CHECK (trigger IN ('inbound', 'proactive')),
    input_message_ids TEXT NOT NULL DEFAULT '[]',
    inbound_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'waiting', 'generating', 'pending_approval', 'scheduled', 'sending', 'done', 'cancelled', 'failed'
    )),
    decision TEXT CHECK (decision IN ('reply', 'hand_to_owner')),
    handoff_reason TEXT,
    raw_output TEXT,
    delay_ms INTEGER,
    generation_started_at TEXT,
    generation_finished_at TEXT,
    regenerations INTEGER NOT NULL DEFAULT 0,
    cancel_reason TEXT,
    error_code TEXT,
    prompt_version TEXT,
    snapshot_id TEXT,
    block_chars TEXT NOT NULL DEFAULT '{}',
    tool_calls TEXT NOT NULL DEFAULT '[]',
    shape_drawn TEXT,
    shape_actual TEXT,
    plugins TEXT NOT NULL DEFAULT '{}',
    usage TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX reply_runs_scope_idx ON reply_runs (user_id, character_id, created_at);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    sequence_no INTEGER NOT NULL,
    content TEXT NOT NULL,
    channel_id TEXT REFERENCES channels (id),
    author TEXT NOT NULL CHECK (author IN ('contact', 'clone', 'owner')),
    kind TEXT NOT NULL DEFAULT 'text',
    platform_message_id TEXT,
    reply_address TEXT,
    run_id TEXT REFERENCES reply_runs (id),
    due_at TEXT,
    sent_at TEXT,
    status TEXT NOT NULL CHECK (status IN (
        'received', 'planned', 'pending_approval', 'sending', 'sent', 'cancelled', 'failed', 'unknown'
    )),
    model_name TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    latency_ms INTEGER,
    trace_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX messages_scope_seq_uq ON messages (user_id, character_id, sequence_no);
CREATE INDEX messages_scope_time_idx ON messages (user_id, character_id, created_at DESC);
CREATE UNIQUE INDEX messages_platform_uq ON messages (channel_id, platform_message_id)
    WHERE platform_message_id IS NOT NULL;

CREATE TABLE chat_episodes (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL,
    summary TEXT,
    summary_status TEXT NOT NULL CHECK (summary_status IN ('pending', 'ready', 'failed', 'skipped')),
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE UNIQUE INDEX chat_episodes_scope_uq ON chat_episodes (user_id, character_id, start_at);

CREATE TABLE memory_facts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    subject_type TEXT NOT NULL CHECK (subject_type IN ('user', 'relationship', 'commitment')),
    value TEXT NOT NULL,
    sensitivity TEXT NOT NULL CHECK (sensitivity IN ('public', 'normal', 'private', 'sensitive')),
    source_episode_id TEXT REFERENCES chat_episodes (id),
    source_message_id TEXT REFERENCES messages (id),
    evidence TEXT,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
    supersedes_id TEXT REFERENCES memory_facts (id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE INDEX memory_facts_scope_idx ON memory_facts (user_id, character_id, status);

CREATE TABLE memory_jobs (
    id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL CHECK (job_type IN ('extract_episodes')),
    user_id TEXT NOT NULL REFERENCES users (id),
    character_id TEXT NOT NULL REFERENCES characters (id),
    payload TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    run_after TEXT NOT NULL,
    result TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX memory_jobs_ready_idx ON memory_jobs (status, run_after);
CREATE INDEX memory_jobs_scope_idx ON memory_jobs (user_id, character_id, status);

CREATE TABLE knowledge_snapshots (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters (id),
    file TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'retired')),
    report TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX knowledge_snapshots_active_uq ON knowledge_snapshots (character_id) WHERE status = 'active';
