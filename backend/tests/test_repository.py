from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from db.repository import PrivacySchemaError, Repository
from db.upgrade import upgrade_database


def test_clean_empty_providers_and_crud(tmp_path: Path):
    repo = Repository(tmp_path / "mc.db")
    repo.init_db()
    # Zero fake presets seeded on fresh init
    assert repo.list_providers() == []

    saved = repo.upsert_provider(
        provider_id="deepseek",
        name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test-123",
        models=["deepseek-chat"],
    )
    assert saved["id"] == "deepseek"
    assert saved["has_key"] is True
    assert len(repo.list_providers()) == 1


def test_conversation_incognito_and_messages(tmp_path: Path):
    repo = Repository(tmp_path / "mc.db")
    repo.init_db()

    conv = repo.create_conversation(title="新对话", memory_enabled=True)
    assert conv["memory_enabled"] is True

    updated = repo.update_conversation(conv["id"], memory_enabled=False, title="无痕会话")
    assert updated["memory_enabled"] is False
    assert updated["title"] == "无痕会话"

    msg = repo.add_message(
        conversation_id=conv["id"],
        role="user",
        content="你好",
        memory_refs=[{"id": "m1", "score": 0.88}],
    )
    msgs = repo.list_messages(conv["id"])
    assert len(msgs) == 1
    assert msgs[0]["id"] == msg["id"]


def test_memory_crud_toggle_and_replacement_chain(tmp_path: Path):
    repo = Repository(tmp_path / "mc.db")
    repo.init_db()

    m1 = repo.add_memory(
        layer="profile",
        category="preference",
        content="喜欢喝全糖咖啡",
        confidence=0.91,
        embedding_blob=b"\x00" * 2048,
        is_pinned=True,
    )
    assert len(repo.list_injectable_memories()) == 1

    toggled = repo.update_memory(m1["id"], is_enabled=False)
    assert toggled["is_enabled"] is False
    assert len(repo.list_memories(active_only=True)) == 1
    assert len(repo.list_injectable_memories()) == 0

    repo.update_memory(m1["id"], is_enabled=True)
    m2 = repo.add_memory(
        layer="profile",
        category="preference",
        content="喜欢喝无糖冰美式",
        confidence=0.95,
        embedding_blob=b"\x00" * 2048,
    )
    archived = repo.archive_memory(m1["id"], replaced_by_id=m2["id"])
    assert archived["status"] == "archived"
    assert archived["replaced_by_id"] == m2["id"]
    assert [m["id"] for m in repo.list_memories(active_only=True)] == [m2["id"]]

    # Undo restores superseded m1
    repo.undo_memory_change(m2["id"])
    assert [m["id"] for m in repo.list_memories(active_only=True)] == [m1["id"]]


def test_session_summary_upsert(tmp_path: Path):
    repo = Repository(tmp_path / "mc.db")
    repo.init_db()
    conv = repo.create_conversation(title="长对话")

    s1 = repo.upsert_summary(
        conversation_id=conv["id"],
        summary_text="讨论了 FastAPI 架构设计",
        key_topics=["FastAPI"],
        covered_until_msg_id="msg_6",
        embedding_blob=b"\x00" * 2048,
    )
    s2 = repo.upsert_summary(
        conversation_id=conv["id"],
        summary_text="敲定了 SQLite 五张表",
        key_topics=["SQLite"],
        covered_until_msg_id="msg_12",
        embedding_blob=b"\x00" * 2048,
    )
    fetched = repo.get_summary(conv["id"])
    assert fetched is not None
    assert fetched["id"] == s1["id"]
    assert fetched["summary_text"] == s2["summary_text"]


def test_selection_uses_message_consent_and_private_suffix(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    other = repo.create_conversation()
    for text, allowed, status in [
        ("public1", True, "complete"), ("old-private", False, "complete"), ("unknown", None, "complete"),
        ("sealed", False, "complete"), ("never delivered", True, "cancelled"), ("private1", False, "complete"),
        ("in flight", False, "pending"), ("failed", False, "failed"), ("private2", False, "complete"),
    ]:
        repo.add_message(conv.id, "user", text, memory_allowed=allowed, delivery_status=status)
    repo.add_message(other.id, "user", "other", memory_allowed=True)
    assert [m.content for m in repo.history_for_turn(conv.id, False)] == ["private1", "private2"]
    assert [m.content for m in repo.history_for_turn(conv.id, False, 1)] == ["private2"]
    unknown = repo.add_message(conv.id, "user", "new-unknown")
    assert unknown.to_dict()["memory_allowed"] is None and repo.history_for_turn(conv.id, False) == []
    repo.add_message(conv.id, "assistant", "public2", memory_allowed=True)
    repo.update_conversation(conv.id, memory_enabled=False)
    assert [m.content for m in repo.history_for_turn(conv.id, True)] == ["public1", "public2"]
    assert [m.content for m in repo.list_summary_messages(conv.id)] == ["public1", "public2"]
    assert len(repo.list_messages(conv.id)) == 11
    assert not repo.history_for_turn(conv.id, True, 0)
    with pytest.raises(ValueError):
        repo.add_message(conv.id, "user", "bad", memory_allowed="false")
    with pytest.raises(ValueError):
        repo.add_message(conv.id, "user", "bad", delivery_status="error")


@pytest.mark.parametrize("final,visible", [("failed", False), ("cancelled", False), ("complete", True)])
def test_turn_becomes_visible_only_after_completion(tmp_path, final, visible):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    other = repo.create_conversation()
    turn = {"memory_allowed": True, "turn_id": "fixture", "delivery_status": "pending"}
    u = repo.add_message(conv.id, "user", "user", **turn)
    repo.add_message(conv.id, "assistant", "answer", **turn)
    foreign = repo.add_message(other.id, "user", "other", **turn)
    card = repo.add_memory("episodic", "learned", source_message_id=u.id)
    assert not repo.history_for_turn(conv.id, True) and not repo.list_summary_messages(conv.id)
    assert repo.get_injectable_memory(card.id) is None
    assert repo.finish_turn(conv.id, "fixture", final) == 2
    assert repo.finish_turn(conv.id, "fixture", "complete") == 0
    assert repo.get_message(foreign.id).delivery_status == "pending"
    assert repo.get_message(u.id).turn_id == "fixture"
    assert bool(repo.list_summary_messages(conv.id)) is visible
    assert bool(repo.get_injectable_memory(card.id)) is visible
    assert bool(repo.list_injectable_memories()) is visible
    repo.delete_conversation(conv.id)
    assert repo.get_memory(card.id).source_message_id is None
    assert not repo.list_injectable_memories()


def test_summary_trust_is_not_inherited_when_overwritten(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    other = repo.create_conversation()
    repo.upsert_summary(other.id, "unknown")
    safe = repo.upsert_summary(conv.id, "new", trusted=True, embedding_blob=b"x")
    assert safe.trusted and repo.get_trusted_summary(conv.id).embedding_blob is None
    assert [s.id for s in repo.list_trusted_summaries()] == [safe.id]
    assert repo.get_trusted_summary(conv.id, True).embedding_blob == b"x"
    overwritten = repo.upsert_summary(conv.id, "no attestation")
    assert not overwritten.trusted and repo.get_summary(conv.id).id == safe.id
    assert repo.get_trusted_summary(conv.id) is None and not repo.list_trusted_summaries()
    with pytest.raises(ValueError):
        repo.upsert_summary(conv.id, "bad", trusted="false")


def test_atomic_replacement_race_and_rollback(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    original = repo.add_memory("profile", "old")
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [r for r in pool.map(lambda value: repo.replace_memory(original.id, layer="profile", content=value),
                                       ["one", "two"]) if r]
    assert len(winners) == 1 and repo.get_memory(original.id).replaced_by_id == winners[0].id
    winner = winners[0]
    assert len(repo.list_memories(active_only=False)) == 2
    repo.update_memory(winner.id, is_enabled=False)
    assert repo.replace_memory(winner.id, layer="profile", content="hidden") is None
    repo.update_memory(winner.id, is_enabled=True)
    with closing(sqlite3.connect(repo.db_path)) as conn:
        conn.execute("""CREATE TRIGGER deny_archive BEFORE UPDATE OF status ON memories
                        BEGIN SELECT RAISE(ABORT, 'fixture rollback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="fixture rollback"):
        repo.replace_memory(winner.id, layer="profile", content="must roll back")
    assert len(repo.list_memories(active_only=False)) == 2 and repo.get_memory(winner.id).status == "active"


def test_refuses_unpermitted_source(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    for allowed, status in [(None, "complete"), (False, "complete"), (True, "failed"), (True, "cancelled")]:
        msg = repo.add_message(conv.id, "user", "private", memory_allowed=allowed, delivery_status=status)
        with pytest.raises(ValueError, match="permitted"):
            repo.add_memory("profile", "private", source_message_id=msg.id)
    assert not repo.list_memories() and not repo.list_injectable_memories()


def legacy_fixture(path):
    # 独立描述发布过的旧库格式；不读取用户文件，也不从新 schema 反推。
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE model_providers(id TEXT PRIMARY KEY,name,base_url,api_key,models_json,is_enabled,created_at);
            CREATE TABLE conversations(id TEXT PRIMARY KEY,title,active_provider_id,active_model,memory_enabled,
                active_skills_json,created_at,updated_at);
            CREATE TABLE messages(id TEXT PRIMARY KEY,conversation_id REFERENCES conversations(id) ON DELETE CASCADE,
                role,content,model_used,tool_calls_json,memory_refs_json,memory_events_json,created_at);
            CREATE TABLE memories(id TEXT PRIMARY KEY,layer,category,content,
                source_message_id REFERENCES messages(id) ON DELETE SET NULL,source_quote,confidence,embedding_blob,
                is_pinned,is_enabled,status,replaced_by_id,created_at,updated_at);
            CREATE TABLE session_summaries(id TEXT PRIMARY KEY,conversation_id UNIQUE,summary_text,key_topics_json,
                covered_until_msg_id,embedding_blob,updated_at);
            INSERT INTO conversations VALUES ('c','legacy','','',1,'[]','time','time');
            INSERT INTO messages VALUES ('m','c','user','fixture',NULL,'[]','[]','[]','time');
            INSERT INTO memories VALUES ('card','profile','test','old',NULL,NULL,1,NULL,0,1,'active',NULL,'time','time');
            INSERT INTO session_summaries VALUES ('s','c','old summary','[]','m',NULL,'time');
        """)
    return Repository(path)


def test_legacy_startup_read_only_and_explicit_backup_upgrade(tmp_path):
    repo = legacy_fixture(tmp_path / "synthetic.db")
    before = repo.db_path.read_bytes()
    assert repo.schema_status() == "legacy"
    repo.init_db()
    assert repo.list_messages("c")[0].memory_allowed is None
    assert repo.get_message("m").content == "fixture" and repo.get_conversation("c").memory_enabled
    assert repo.get_summary("c").trusted is False and repo.get_memory("card").recall_origin == "unreviewed"
    for check in [repo.list_summary_messages("c"), repo.history_for_turn("c", False), repo.history_for_turn("c", True),
                  repo.list_trusted_summaries(), repo.get_trusted_summary("c"),
                  repo.list_injectable_memories(), repo.get_injectable_memory("card")]:
        assert not check
    for action in [lambda: repo.add_message("c", "user", "new", memory_allowed=True),
                   lambda: repo.upsert_summary("c", "bad", trusted=True),
                   lambda: repo.update_memory("card", is_enabled=True)]:
        with pytest.raises(PrivacySchemaError):
            action()
    assert repo.db_path.read_bytes() == before
    backup = tmp_path / "backup.db"
    backup.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        upgrade_database(repo.db_path, backup)
    assert backup.read_bytes() == b"keep" and repo.db_path.read_bytes() == before
    copy = tmp_path / "copy.db"
    upgrade_database(repo.db_path, copy)
    snapshot = Repository(copy)
    assert snapshot.schema_status() == "legacy" and snapshot.get_message("m").content == "fixture"
    assert repo.schema_status() == "current" and repo.get_message("m").memory_allowed is None
    assert not repo.list_summary_messages("c") and not repo.list_trusted_summaries()
    assert repo.get_memory("card").is_enabled and not repo.list_injectable_memories()
    assert repo.replace_memory("card", layer="profile", content="unreviewed") is None
    repo.update_memory("card", content="only edited")
    assert not repo.list_injectable_memories()
    repo.update_memory("card", is_enabled=True)
    assert repo.get_injectable_memory("card").recall_origin == "manual"
    new = repo.add_message("c", "user", "allowed", memory_allowed=True)
    assert [m.id for m in repo.list_summary_messages("c")] == [new.id]
    with pytest.raises(PrivacySchemaError):
        upgrade_database(repo.db_path, tmp_path / "again.db")
    assert not (tmp_path / "again.db").exists()


def test_missing_partial_and_future_schemas_are_not_stamped_current(tmp_path):
    repo = Repository(tmp_path / "missing.db")
    assert repo.schema_status() == "empty" and not repo.db_path.exists()
    repo = legacy_fixture(tmp_path / "partial.db")
    with closing(sqlite3.connect(repo.db_path)) as conn:
        conn.execute("ALTER TABLE messages ADD COLUMN memory_allowed INTEGER")
    assert repo.schema_status() == "unsupported"
    repo.init_db()
    assert repo.get_message("m").content == "fixture" and repo.history_for_turn("c", True) == []
    with pytest.raises(PrivacySchemaError):
        repo.add_message("c", "user", "bad")
    current = Repository(tmp_path / "future.db")
    current.init_db()
    with closing(sqlite3.connect(current.db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (3,)
        assert {row[1] for row in conn.execute("PRAGMA table_list") if row[2] in {"table", "virtual"}
                and not row[1].startswith("sqlite_")} == {
            "model_providers", "conversations", "messages", "memories", "session_summaries", "memory_spaces",
            "presets", "episodes", "note_sections", "note_suggestions", "documents", "document_chunks",
            "recall_index_cache", "recall_fts",
        }
        conn.execute("PRAGMA user_version = 999")
    current.init_db()
    assert current.schema_status() == "unsupported"


def test_forget_stale_and_undo_receipts_are_distinct_across_reopen(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    msg = repo.add_message(conv.id, "user", "fixture", memory_allowed=True)
    first = repo.add_memory("profile", "v1", source_message_id=msg.id)
    second = repo.replace_memory(first.id, layer="profile", content="v2", source_message_id=msg.id)
    third = repo.replace_memory(second.id, layer="profile", content="v3", source_message_id=msg.id)
    assert repo.undo_memory_change(first.id) is None and repo.undo_memory_change(second.id) is None
    assert repo.undo_memory_change(third.id).status == "archived"
    assert repo.undo_memory_change(third.id) is None
    assert [m.id for m in repo.list_memories()] == [second.id]
    # 即使回执后写入也能显示真实状态，普通删除不标为撤销。
    repo.update_message_events(msg.id, [{"memory": {"id": m.id}} for m in (first, second, third)])
    repo.archive_memory(second.id)
    assert not repo.list_memories() and repo.undo_memory_change(second.id) is None
    reopened = Repository(repo.db_path)
    receipts = reopened.get_message(msg.id).memory_events
    assert [e.get("undone", False) for e in receipts] == [False, False, True]
    assert reopened.list_messages(conv.id)[0].memory_events == receipts


def test_upgrade_failure_retains_verified_backup_and_rolls_back(tmp_path, monkeypatch):
    import db.upgrade as upgrade

    repo = legacy_fixture(tmp_path / "legacy.db")
    backup = tmp_path / "backup.db"
    with closing(sqlite3.connect(repo.db_path)) as live:
        live.execute("PRAGMA journal_mode = WAL")
        live.execute("PRAGMA wal_autocheckpoint = 0")
        live.execute("UPDATE messages SET content = 'committed in wal' WHERE id = 'm'")
        live.commit()
        monkeypatch.setattr(upgrade, "_ADDITIONS", (*upgrade._ADDITIONS[:1], "invalid ddl"))
        with pytest.raises(sqlite3.OperationalError):
            upgrade_database(repo.db_path, backup)
    assert repo.schema_status() == "legacy"
    assert Repository(backup).schema_status() == "legacy"
    assert Repository(backup).get_message("m").content == "committed in wal"


def test_history_and_summary_exclude_tool_output_in_either_mode(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    for mode in (True, False):
        for role in ("user", "tool", "assistant"):
            repo.add_message(conv.id, role, f"{mode}-{role}", memory_allowed=mode)
    for mode in (True, False):
        assert [m.content for m in repo.history_for_turn(conv.id, mode)] == [f"{mode}-user", f"{mode}-assistant"]
    assert [m.content for m in repo.list_summary_messages(conv.id)] == ["True-user", "True-assistant"]
    assert len(repo.list_messages(conv.id)) == 6


def test_memory_message_origin_requires_user_on_write_and_recall(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    manual = repo.add_memory("profile", "manual")
    for role in ("assistant", "tool"):
        src = repo.add_message(conv.id, role, "untrusted provenance", memory_allowed=True)
        with pytest.raises(ValueError, match="permitted"):
            repo.add_memory("episodic", "inferred", source_message_id=src.id)
        # 即使其他写入者留下格式有效但来源不合法的卡，读路径也独立校验。
        with closing(sqlite3.connect(repo.db_path)) as conn, conn:
            conn.execute("UPDATE memories SET recall_origin = 'message', source_message_id = ? WHERE id = ?",
                         (src.id, manual.id))
        assert repo.get_memory(manual.id) is not None
        assert not repo.list_injectable_memories() and repo.get_injectable_memory(manual.id) is None


def test_postprocess_errors_are_idempotent_safe_and_survive_reopen(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    user, assistant, tool, unaffected = [repo.add_message(conv.id, role, "fixture")
                                        for role in ("user", "assistant", "tool", "assistant")]
    assert assistant.to_dict()["postprocess_errors"] == {}
    assert repo.record_postprocess_error(user.id, "summary") is None
    assert repo.record_postprocess_error(tool.id, "memory") is None
    assert repo.record_postprocess_error("missing", "memory") is None
    with pytest.raises(ValueError, match="Unknown postprocessing stage"):
        repo.record_postprocess_error(assistant.id, "synthetic provider text that must not be stored")
    assert repo.get_message(assistant.id).postprocess_errors == {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        hints = list(pool.map(lambda stage: repo.record_postprocess_error(assistant.id, stage),
                              ("summary", "memory", "summary")))
    assert hints == ["本轮摘要整理失败。", "本轮记忆整理失败。", "本轮摘要整理失败。"]
    expected = {"memory": "本轮记忆整理失败。", "summary": "本轮摘要整理失败。"}
    reopened = Repository(repo.db_path)
    assert reopened.get_message(assistant.id).to_dict()["postprocess_errors"] == expected
    displayed = {m.id: m.postprocess_errors for m in reopened.list_messages(conv.id)}
    assert displayed == {user.id: {}, assistant.id: expected, tool.id: {}, unaffected.id: {}}
    with closing(sqlite3.connect(repo.db_path)) as conn:
        assert conn.execute("SELECT postprocess_error_flags, typeof(postprocess_error_flags) FROM messages WHERE id = ?",
                            (assistant.id,)).fetchone() == (3, "integer")


def test_old_assistant_postprocess_errors_default_empty_before_and_after_upgrade(tmp_path):
    repo = legacy_fixture(tmp_path / "synthetic-v0.db")
    with closing(sqlite3.connect(repo.db_path)) as conn, conn:
        conn.execute("INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                     ("reply", "c", "assistant", "old reply", "time"))
    assert repo.get_message("reply").postprocess_errors == {}
    with pytest.raises(PrivacySchemaError):
        repo.record_postprocess_error("reply", "memory")
    upgrade_database(repo.db_path, tmp_path / "backup-v0.db")
    assert repo.get_message("reply").postprocess_errors == {}
    assert repo.record_postprocess_error("reply", "memory") == "本轮记忆整理失败。"
    assert repo.get_message("reply").postprocess_errors == {"memory": "本轮记忆整理失败。"}


@pytest.mark.parametrize("terminal", ["cancelled", "failed", "complete"])
def test_pending_tool_writes_publish_only_on_completion(tmp_path, terminal):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    old = repo.add_memory("profile", "current")
    turn = {"turn_id": "t", "memory_allowed": True, "delivery_status": "pending"}
    source = repo.add_message(conv.id, "user", "fixture", **turn)
    repo.add_message(conv.id, "assistant", "fixture", **turn)
    new = repo.replace_memory(old.id, layer="profile", content="candidate", source_message_id=source.id)
    added = repo.add_memory("episodic", "candidate addition", source_message_id=source.id)
    receipts = [{"action": a, "memory": m.to_dict()} for a, m in [("UPDATE", new), ("ADD", added)]]
    repo.update_message_events(source.id, receipts)
    # 模拟进程在 finish 前退出。再次打开既不能发布候选，也不能影响原卡。
    repo = Repository(repo.db_path)
    repo.init_db()
    assert {m.id for m in repo.list_memories()} == {old.id}
    assert {m.id for m in repo.list_injectable_memories()} == {old.id}
    assert repo.get_published_memory(new.id) is None and not repo.get_message(source.id).memory_events
    assert repo.finish_turn(conv.id, "t", terminal) == 2
    assert repo.finish_turn(conv.id, "t", "complete") == 0
    repo = Repository(repo.db_path)
    if terminal == "complete":
        assert {m.id for m in repo.list_injectable_memories()} == {new.id, added.id}
        assert repo.get_memory(old.id).replaced_by_id == new.id
        assert repo.get_published_memory(new.id).status == "active"
        assert [e["memory"]["status"] for e in repo.get_message(source.id).memory_events] == ["active", "active"]
        assert repo.undo_memory_change(new.id) and repo.get_injectable_memory(old.id)
    else:
        assert {m.id for m in repo.list_memories()} == {old.id}
        assert repo.get_injectable_memory(old.id) and repo.get_memory(old.id).replaced_by_id is None
        assert repo.get_published_memory(added.id) is None and repo.get_published_memory(new.id) is None
        assert repo.undo_memory_change(new.id) is None and not repo.get_message(source.id).memory_events


@pytest.mark.parametrize("later", ["replacement", "edit", "disable-and-enable", "forget"])
def test_pending_update_never_overrides_a_later_user_action(tmp_path, later):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    old = repo.add_memory("profile", "old")
    src = repo.add_message(conv.id, "user", "fixture", turn_id="t", memory_allowed=True, delivery_status="pending")
    draft = repo.replace_memory(old.id, layer="profile", content="stale", source_message_id=src.id)
    expected = {old.id}
    if later == "replacement":
        confirmed = repo.replace_memory(old.id, layer="profile", content="newer version")
        assert confirmed is not None
        expected = {confirmed.id}
    elif later == "edit":
        repo.update_memory(old.id, content="user edit is newer")
    elif later == "disable-and-enable":
        repo.update_memory(old.id, is_enabled=False)
        repo.update_memory(old.id, is_enabled=True)
    else:
        repo.archive_memory(old.id)
        expected = set()
    assert repo.finish_turn(conv.id, "t", "complete") == 1
    assert {m.id for m in repo.list_injectable_memories()} == expected
    assert repo.get_published_memory(draft.id) is None and repo.undo_memory_change(draft.id) is None


def test_competing_pending_turns_publish_one_replacement(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    old = repo.add_memory("profile", "old")
    candidates = []
    for turn in ("first", "second"):
        src = repo.add_message(conv.id, "user", "pending", turn_id=turn, memory_allowed=True, delivery_status="pending")
        card = repo.replace_memory(old.id, layer="profile", content=turn, source_message_id=src.id)
        candidates.append(card.id)
        repo.update_message_events(src.id, [{"action": "UPDATE", "memory": card.to_dict()}])
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda turn: repo.finish_turn(conv.id, turn, "complete"), ("first", "second"))) == [1, 1]
    winners = [m.id for m in repo.list_injectable_memories()]
    assert len(winners) == 1 and winners[0] in candidates and repo.get_memory(old.id).replaced_by_id == winners[0]
    assert [m for m in candidates if repo.get_published_memory(m)] == winners
    assert [event["memory"]["id"] for m in repo.list_messages(conv.id) for event in m.memory_events] == winners
    assert repo.undo_memory_change(winners[0]) and repo.get_injectable_memory(old.id)
    assert repo.finish_turn(conv.id, "first", "complete") == 0
    assert repo.finish_turn(conv.id, "second", "complete") == 0
    assert [m.id for m in repo.list_injectable_memories()] == [old.id]


def test_finish_rolls_back_source_candidate_and_target_together(tmp_path):
    repo = Repository(tmp_path / "synthetic.db")
    repo.init_db()
    conv = repo.create_conversation()
    old = repo.add_memory("profile", "old")
    src = repo.add_message(conv.id, "user", "pending", turn_id="t", memory_allowed=True, delivery_status="pending")
    new = repo.replace_memory(old.id, layer="profile", content="uncommitted", source_message_id=src.id)
    with closing(sqlite3.connect(repo.db_path)) as conn:
        conn.execute("""CREATE TRIGGER fixture_fail_archive BEFORE UPDATE OF status ON memories
                        WHEN OLD.status = 'active' AND NEW.status = 'archived'
                        BEGIN SELECT RAISE(ABORT, 'fixture archive failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="fixture archive failure"):
        repo.finish_turn(conv.id, "t", "complete")
    assert repo.get_message(src.id).delivery_status == "pending" and repo.get_published_memory(new.id) is None
    assert repo.get_injectable_memory(old.id) and repo.get_memory(old.id).replaced_by_id is None
    assert repo.finish_turn(conv.id, "t", "cancelled") == 1
    assert repo.get_injectable_memory(old.id) and repo.get_published_memory(new.id) is None


def test_connection_sets_busy_timeout(tmp_path):
    repo = Repository(tmp_path / "busy.db")
    repo.init_db()
    with repo._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 15000


def test_upsert_summary_rejects_stale_expected_cursor(tmp_path):
    repo = Repository(tmp_path / "cas.db")
    repo.init_db()
    conv = repo.create_conversation(title="CAS")
    m1 = repo.add_message(conv.id, "assistant", "a1")
    m2 = repo.add_message(conv.id, "assistant", "a2")
    first = repo.upsert_summary(conv.id, "v1", covered_until_msg_id=m1.id, trusted=True, expected_covered_until=None)
    assert first is not None and first.covered_until_msg_id == m1.id
    second = repo.upsert_summary(conv.id, "v2", covered_until_msg_id=m2.id, trusted=True, expected_covered_until=m1.id)
    assert second is not None and second.covered_until_msg_id == m2.id
    stale = repo.upsert_summary(conv.id, "stale", covered_until_msg_id=m1.id, trusted=True, expected_covered_until=None)
    assert stale is None
    assert repo.get_summary(conv.id).summary_text == "v2"
