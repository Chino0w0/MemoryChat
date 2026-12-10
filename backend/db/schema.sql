PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS model_providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key TEXT DEFAULT '',
    models_json TEXT NOT NULL,
    protocol TEXT NOT NULL DEFAULT 'openai',
    is_enabled INTEGER DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    active_provider_id TEXT DEFAULT '',
    active_model TEXT DEFAULT '',
    memory_enabled INTEGER DEFAULT 1,
    active_skills_json TEXT DEFAULT '[]',
    space_id TEXT NOT NULL DEFAULT 'coding',
    preset_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    model_used TEXT,
    tool_calls_json TEXT DEFAULT '[]',
    memory_refs_json TEXT DEFAULT '[]',
    memory_events_json TEXT DEFAULT '[]',
    postprocess_error_flags INTEGER NOT NULL DEFAULT 0 CHECK(postprocess_error_flags IN (0, 1, 2, 3)),
    memory_allowed INTEGER CHECK(memory_allowed IN (0, 1)),
    turn_id TEXT,
    delivery_status TEXT NOT NULL DEFAULT 'complete' CHECK(delivery_status IN ('complete', 'pending', 'failed', 'cancelled')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    layer TEXT NOT NULL CHECK(layer IN ('profile', 'episodic')),
    category TEXT NOT NULL DEFAULT 'general',
    content TEXT NOT NULL,
    source_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    source_quote TEXT,
    recall_origin TEXT NOT NULL DEFAULT 'unreviewed' CHECK(recall_origin IN ('unreviewed', 'manual', 'message')),
    confidence REAL DEFAULT 1.0,
    embedding_blob BLOB,
    is_pinned INTEGER DEFAULT 0,
    is_enabled INTEGER DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'archived')),
    replaced_by_id TEXT,
    publication_state TEXT NOT NULL DEFAULT 'published' CHECK(publication_state IN ('published', 'staged', 'discarded')),
    pending_target_id TEXT,
    change_undone INTEGER NOT NULL DEFAULT 0 CHECK(change_undone IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_summaries (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL UNIQUE REFERENCES conversations(id) ON DELETE CASCADE,
    summary_text TEXT NOT NULL,
    trusted INTEGER NOT NULL DEFAULT 0 CHECK(trusted IN (0, 1)),
    key_topics_json TEXT DEFAULT '[]',
    covered_until_msg_id TEXT,
    embedding_blob BLOB,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS messages_turn ON messages(conversation_id, turn_id);
CREATE INDEX IF NOT EXISTS staged_memory_source ON memories(source_message_id) WHERE publication_state = 'staged';
CREATE INDEX IF NOT EXISTS staged_memory_target ON memories(pending_target_id) WHERE publication_state = 'staged';
-- 编辑、禁用、遗忘或替换旧卡都会使针对其原版本的候选失效；稍后重新启用也不复活候选。
CREATE TRIGGER IF NOT EXISTS discard_stale_memory_replacements AFTER UPDATE ON memories WHEN OLD.publication_state = 'published'
BEGIN
    UPDATE memories SET publication_state = 'discarded', pending_target_id = NULL
    WHERE pending_target_id = OLD.id AND publication_state = 'staged';
END;
-- BEGIN V3 ADDITIONS (also applied inside the offline migration transaction)
CREATE TABLE IF NOT EXISTS memory_spaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    allow_cross_session_recall INTEGER NOT NULL DEFAULT 1 CHECK(allow_cross_session_recall IN (0,1)),
    note_revision INTEGER NOT NULL DEFAULT 0,
    recall_revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE RESTRICT,
    system_style TEXT NOT NULL DEFAULT '',
    default_memory_enabled INTEGER NOT NULL DEFAULT 1 CHECK(default_memory_enabled IN (0,1)),
    is_builtin INTEGER NOT NULL DEFAULT 0 CHECK(is_builtin IN (0,1)),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_id TEXT NOT NULL,
    user_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    assistant_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    is_verbatim INTEGER NOT NULL DEFAULT 1 CHECK(is_verbatim IN (0,1)),
    status TEXT NOT NULL DEFAULT 'verbatim' CHECK(status IN ('verbatim','pending','working','compressed','failed')),
    error_message TEXT NOT NULL DEFAULT '',
    embedding_blob BLOB,
    vector_fingerprint TEXT NOT NULL DEFAULT '',
    retracted INTEGER NOT NULL DEFAULT 0 CHECK(retracted IN (0,1)),
    model_binding_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(conversation_id, turn_id)
);

CREATE TABLE IF NOT EXISTS note_sections (
    id TEXT PRIMARY KEY,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE CASCADE,
    heading TEXT NOT NULL DEFAULT '个人约定',
    content TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    is_pinned INTEGER NOT NULL DEFAULT 0 CHECK(is_pinned IN (0,1)),
    origin TEXT NOT NULL DEFAULT 'manual' CHECK(origin IN ('manual','auto')),
    source_episode_id TEXT REFERENCES episodes(id) ON DELETE SET NULL,
    source_quote TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    previous_content TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','retracted','archived')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS note_suggestions (
    id TEXT PRIMARY KEY,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE CASCADE,
    source_episode_id TEXT REFERENCES episodes(id) ON DELETE SET NULL,
    action TEXT NOT NULL CHECK(action IN ('add','replace','remove')),
    target_section_id TEXT REFERENCES note_sections(id) ON DELETE SET NULL,
    base_version INTEGER NOT NULL DEFAULT 0,
    heading TEXT NOT NULL DEFAULT '',
    proposed_content TEXT NOT NULL DEFAULT '',
    source_quote TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','accepted','rejected','stale')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    file_format TEXT NOT NULL DEFAULT 'md',
    doc_version INTEGER NOT NULL DEFAULT 1,
    is_enabled INTEGER NOT NULL DEFAULT 1 CHECK(is_enabled IN (0,1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    space_id TEXT NOT NULL REFERENCES memory_spaces(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    embedding_blob BLOB,
    vector_fingerprint TEXT NOT NULL DEFAULT '',
    UNIQUE(document_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS recall_index_cache (
    cache_id INTEGER PRIMARY KEY AUTOINCREMENT,
    space_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('episode','note_section','document_chunk')),
    item_id TEXT NOT NULL,
    lexical_digest BLOB NOT NULL,
    vector_digest BLOB,
    vector_fingerprint TEXT,
    vector BLOB,
    UNIQUE(space_id, kind, item_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS recall_fts USING fts5(scope, tokens, tokenize='unicode61');

INSERT OR IGNORE INTO memory_spaces (id, name, created_at, updated_at) VALUES
    ('coding', '编程', strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'), strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
    ('journal', '树洞', strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'), strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'));

INSERT OR IGNORE INTO presets (id, name, space_id, is_builtin, created_at) VALUES
    ('coding-assistant', '代码助手', 'coding', 1, strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
    ('code-review', '代码审查', 'coding', 1, strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
    ('journal-chat', '树洞倾诉', 'journal', 1, strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'));
-- END V3 ADDITIONS
PRAGMA user_version = 3;
COMMIT;
