from contextlib import closing
import sqlite3

import pytest
from fastapi.testclient import TestClient

from db import connection, upgrade
from db.repository import PrivacySchemaError, Repository
from main import create_app
from test_repository import legacy_fixture


def _seed_state(conn):
    assert conn.execute("SELECT id, name FROM memory_spaces ORDER BY id").fetchall() == [
        ("coding", "编程"), ("journal", "树洞"),
    ]
    assert conn.execute("SELECT id, name, space_id, is_builtin FROM presets ORDER BY id").fetchall() == [
        ("code-review", "代码审查", "coding", 1),
        ("coding-assistant", "代码助手", "coding", 1),
        ("journal-chat", "树洞倾诉", "journal", 1),
    ]


def _v2_fixture(path):
    # Use the retained v2 DDL only, with no v3 columns or tables.
    ddl = connection.SCHEMA_PATH.read_text(encoding="utf-8").split("-- BEGIN V3 ADDITIONS", 1)[0]
    for field in ("protocol", "space_id", "preset_id"):
        ddl = "\n".join(line for line in ddl.split("\n") if not line.strip().startswith(f"{field} TEXT"))
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(ddl + "\nPRAGMA user_version = 2;\nCOMMIT;")
        with conn:
            conn.executescript("""
                INSERT INTO model_providers (id,name,base_url,api_key,models_json,created_at)
                    VALUES ('p','p','https://fixture.example/v1','fixture-key','["m"]','time');
                INSERT INTO conversations (id,title,active_provider_id,active_model,created_at,updated_at)
                    VALUES ('c','legacy v2','p','m','time','time');
                INSERT INTO messages (id,conversation_id,role,content,memory_allowed,turn_id,delivery_status,created_at)
                    VALUES ('allowed','c','user','allowed text',1,'t1','complete','time'),
                           ('pending','c','user','pending text',1,'t2','pending','time'),
                           ('private','c','user','private text',0,'t3','cancelled','time');
                INSERT INTO memories (id,layer,content,recall_origin,source_message_id,status,publication_state,
                                      pending_target_id,change_undone,created_at,updated_at)
                    VALUES ('manual','profile','manual','manual',NULL,'active','published',NULL,0,'time','time'),
                           ('message','profile','message','message','allowed','active','published',NULL,0,'time','time'),
                           ('staged','profile','staged','message','pending','archived','staged','manual',0,'time','time'),
                           ('undone','profile','undone','manual',NULL,'archived','published',NULL,1,'time','time');
                INSERT INTO session_summaries (id,conversation_id,summary_text,trusted,covered_until_msg_id,updated_at)
                    VALUES ('s','c','v2 trusted summary',1,'allowed','time');
            """)
    return Repository(path)


def _privacy_snapshot(path):
    with closing(sqlite3.connect(path)) as conn:
        return [conn.execute(sql).fetchall() for sql in (
            "SELECT id, memory_allowed, delivery_status, turn_id, postprocess_error_flags FROM messages ORDER BY id",
            "SELECT id, recall_origin, publication_state, pending_target_id, change_undone FROM memories ORDER BY id",
            "SELECT id, trusted FROM session_summaries ORDER BY id",
        )]


def test_fresh_v3_structure_seeds_constraints_and_fts(tmp_path):
    repo = Repository(tmp_path / "fresh.db")
    repo.init_db()
    assert repo.schema_status() == "current"
    assert repo.create_conversation("new").space_id == "coding"
    with closing(sqlite3.connect(repo.db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON")
        assert conn.execute("PRAGMA user_version").fetchone() == (3,)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        _seed_state(conn)
        assert conn.execute("SELECT space_id, preset_id FROM conversations").fetchall() == [("coding", "")]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM memory_spaces WHERE id = 'coding'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE memory_spaces SET allow_cross_session_recall=4 WHERE id='coding'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO document_chunks (id, document_id, space_id, chunk_index, content) "
                         "VALUES ('chunk','missing','coding',0,'text')")
        cache_id = conn.execute("INSERT INTO recall_index_cache (space_id,kind,item_id,lexical_digest) "
                                "VALUES ('coding','episode','fx',x'01')").lastrowid
        conn.execute("INSERT INTO recall_fts (rowid,scope,tokens) VALUES (?,?,?)", (cache_id, "coding", "café"))
        assert conn.execute("SELECT c.item_id FROM recall_fts JOIN recall_index_cache c ON c.cache_id = recall_fts.rowid "
                            "WHERE recall_fts MATCH 'cafe'").fetchone() == ("fx",)


def test_v0_upgrade_adds_schema_without_granting_recall_or_assigning_old_chat(tmp_path):
    repo = legacy_fixture(tmp_path / "legacy.db")
    with closing(sqlite3.connect(repo.db_path)) as conn, conn:
        conn.execute("INSERT INTO model_providers VALUES ('p','p','https://fixture.example/v1','','[\"m\"]',1,'time')")
    backup = tmp_path / "backup.db"
    upgrade.upgrade_database(repo.db_path, backup)
    assert Repository(backup).schema_status() == "legacy"
    assert repo.schema_status() == "current"
    assert repo.get_conversation("c").space_id == repo.get_conversation("c").preset_id == ""
    assert repo.get_message("m").memory_allowed is None
    assert repo.get_provider_config("p").protocol == "openai"
    assert repo.get_memory("card").recall_origin == "unreviewed" and repo.list_injectable_memories() == []
    assert repo.get_summary("c").trusted is False and repo.list_trusted_summaries() == []
    with closing(sqlite3.connect(repo.db_path)) as conn:
        _seed_state(conn)


def test_v2_read_only_health_and_offline_upgrade_preserving_all_privacy_flags(tmp_path):
    repo = _v2_fixture(tmp_path / "v2.db")
    before = repo.db_path.read_bytes()
    flags = _privacy_snapshot(repo.db_path)
    assert repo.schema_status() == "legacy_v2"
    with TestClient(create_app(db_path=repo.db_path, use_bge_if_cached=False)) as client:
        storage = client.get("/api/health").json()["storage"]
        assert storage == {"status": "legacy", "raw_status": "legacy_v2", "writable": False, "schema_version": 2,
                           "hint": storage["hint"]} and storage["hint"]
        assert client.get("/api/conversations").json()[0]["space_id"] == ""
        assert client.post("/api/conversations", json={}).status_code == 409
        assert client.post("/api/chat/stream", json={"conversation_id": "c", "content": "blocked"}).status_code == 409
    assert repo.db_path.read_bytes() == before
    backup = tmp_path / "backup.db"
    upgrade.upgrade_database(repo.db_path, backup)
    assert Repository(backup).schema_status() == "legacy_v2"
    assert _privacy_snapshot(backup) == flags == _privacy_snapshot(repo.db_path)
    assert repo.schema_status() == "current"
    assert repo.get_conversation("c").space_id == repo.get_conversation("c").preset_id == ""
    assert repo.get_conversation("c").active_model == "m"
    assert repo.get_provider_config("p").protocol == "openai"
    assert repo.get_provider_config("p").api_key == "fixture-key"
    assert repo.get_trusted_summary("c").summary_text == "v2 trusted summary"
    assert {m.id for m in repo.list_injectable_memories()} == {"message", "manual"}
    assert repo.create_conversation("new").space_id == "coding"
    with closing(sqlite3.connect(repo.db_path)) as conn:
        _seed_state(conn)
    with TestClient(create_app(db_path=repo.db_path, use_bge_if_cached=False)) as client:
        assert client.get("/api/health").json()["storage"] == {
            "status": "current", "raw_status": "current", "writable": True, "schema_version": 3, "hint": "",
        }


def test_v3_ddl_and_backfill_roll_back_together_on_error(tmp_path, monkeypatch):
    repo = _v2_fixture(tmp_path / "v2.db")
    before = _privacy_snapshot(repo.db_path)
    backup = tmp_path / "backup.db"
    real_apply = upgrade._apply_v3

    def fail_after_ddl(conn):
        real_apply(conn)
        assert connection.detect_schema(conn) == "current"
        raise sqlite3.OperationalError("fixture failure after adding the v3 schema")

    monkeypatch.setattr(upgrade, "_apply_v3", fail_after_ddl)
    with pytest.raises(sqlite3.OperationalError):
        upgrade.upgrade_database(repo.db_path, backup)
    assert Repository(backup).schema_status() == repo.schema_status() == "legacy_v2"
    assert _privacy_snapshot(backup) == _privacy_snapshot(repo.db_path) == before


def test_current_schema_is_cached_per_instance_but_out_of_band_ddl_is_revalidated(tmp_path, monkeypatch):
    db = tmp_path / "current.db"
    Repository(db).init_db()
    real_detect = connection.detect_schema
    calls = []

    def count(conn):
        calls.append(None)
        return real_detect(conn)

    monkeypatch.setattr(connection, "detect_schema", count)
    repo = Repository(db)
    assert repo.schema_status() == "current"
    repo.create_conversation("new")
    assert repo.schema_status() == "current"
    assert len(calls) == 1
    assert Repository(db).schema_status() == "current"
    assert len(calls) == 2
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DROP TRIGGER discard_stale_memory_replacements")
    with pytest.raises(PrivacySchemaError):
        repo.create_conversation("must fail")
    assert len(calls) == 3
