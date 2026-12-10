import sqlite3

import pytest

from contracts import (ConversationRecord, DocumentChunkRecord, DocumentRecord, EpisodeRecord, NoteSectionRecord,
                       NoteSuggestionRecord, PresetRecord, SpaceRecord)
from db.repository import NoteConflictError, Repository


@pytest.fixture
def repo(tmp_path):
    repo = Repository(tmp_path / 'spaces.db')
    repo.init_db()
    return repo


def pair(repo, conv_id, turn_id='turn', *, allowed=True):
    return [repo.add_message(conv_id, role, body, turn_id=turn_id, memory_allowed=allowed, delivery_status='pending')
            for role, body in [('user', 'User evidence'), ('assistant', 'Assistant context')]]


def episode(repo, conv_id, turn_id='turn', **kwargs):
    pair(repo, conv_id, turn_id)
    assert repo.commit_completed_turn(conv_id, turn_id, {'title': 'Title', 'content': 'Body', **kwargs}) == 2
    return next(e for e in repo.list_episodes(repo.get_conversation(conv_id).space_id) if e.turn_id == turn_id
                and e.conversation_id == conv_id)


def cache(repo, space_id, kind, item_id):
    with repo._connect(write=True) as conn:
        cache_id = conn.execute('''INSERT INTO recall_index_cache (space_id, kind, item_id, lexical_digest)
                                  VALUES (?, ?, ?, ?)''', (space_id, kind, item_id, b'digest')).lastrowid
        conn.execute('INSERT INTO recall_fts (rowid, scope, tokens) VALUES (?, ?, ?)', (cache_id, space_id, 'secret'))
    return cache_id


def assert_cache(repo, *, present=(), absent=()):
    with repo._connect() as conn:
        for table, key in [('recall_index_cache', 'cache_id'), ('recall_fts', 'rowid')]:
            cached = {r[0] for r in conn.execute(f'SELECT {key} FROM {table}')}
            assert set(present) <= cached
            assert cached.isdisjoint(absent)


def test_space_preset_and_conversation_routing(repo):
    assert {s.id for s in repo.list_spaces()} == {'coding', 'journal'}
    assert ConversationRecord('id', 'title').to_dict()['space_id'] == 'coding'
    space = repo.create_space(' Space ', 'description')
    assert isinstance(space, SpaceRecord) and space.name == 'Space'
    changed = repo.update_space(space.id, allow_cross_session_recall=False)
    assert changed.recall_revision == 1 and changed.allow_cross_session_recall is False
    preset = repo.create_preset('Preset', space.id, 'Style', False)
    assert isinstance(preset, PresetRecord) and repo.get_preset(preset.id).default_memory_enabled is False
    assert repo.list_presets(space.id) == [preset]
    conv = repo.create_conversation('Title', space_id=space.id, preset_id=preset.id)
    assert repo.get_conversation(conv.id).to_dict()['preset_id'] == preset.id
    assert repo.list_conversations(space.id) == [conv]
    assert repo.list_conversations('journal') == []
    with pytest.raises(ValueError):
        repo.create_conversation(space_id='journal', preset_id=preset.id)
    with pytest.raises(ValueError):
        repo.create_conversation(space_id='missing')


def test_atomic_completion_and_batched_lookup(repo):
    conv = repo.create_conversation()
    user, assistant = pair(repo, conv.id)
    draft = repo.add_memory('profile', 'Derived', source_message_id=user.id)
    ids = [user.id, *[str(i) for i in range(410)], assistant.id, user.id]
    assert list(repo.get_messages_by_ids(ids)) == [user.id, assistant.id]
    with pytest.raises(ValueError):
        repo.commit_completed_turn(conv.id, 'turn', {'title': 'Title', 'content': 'Body', 'space_id': 'journal'})
    assert all(m.delivery_status == 'pending' for m in repo.get_messages_by_ids(ids).values())
    assert repo.get_published_memory(draft.id) is None
    assert not repo.list_episodes('coding')

    payload = {'title': 'Title', 'content': 'Body', 'status': 'pending',
               'model_binding': {'provider_id': 'provider', 'model': 'm', 'api_key': 'DO-NOT-STORE'}}
    assert repo.commit_completed_turn(conv.id, 'turn', payload) == 2
    assert repo.commit_completed_turn(conv.id, 'turn', payload) == 0
    assert repo.get_published_memory(draft.id) is not None
    e, = repo.list_pending_episodes()
    assert isinstance(e, EpisodeRecord) and e.model_binding == {'provider_id': 'provider', 'model': 'm'}
    assert (e.user_message_id, e.assistant_message_id) == (user.id, assistant.id)
    assert repo.create_episode(conv.id, 'turn', 'Other', 'Ignored').id == e.id
    assert all(m.delivery_status == 'complete' for m in repo.get_messages_by_ids(ids).values())

    pair(repo, conv.id, 'private', allowed=False)
    with pytest.raises(ValueError):
        repo.commit_completed_turn(conv.id, 'private', payload)
    assert repo.commit_completed_turn(conv.id, 'private') == 2
    with pytest.raises(ValueError):
        repo.create_episode(conv.id, 'private', 'Title', 'Body')
    repo.add_message(conv.id, 'user', 'Incomplete', turn_id='incomplete', delivery_status='pending')
    with pytest.raises(ValueError):
        repo.commit_completed_turn(conv.id, 'incomplete')


def test_episode_queue_claim_retry_and_withdrawal(repo):
    conv = repo.create_conversation()
    e = episode(repo, conv.id, status='pending')
    claimed = repo.claim_episode_for_processing(e.id)
    assert claimed.status == 'working' and repo.claim_episode_for_processing(e.id) is None
    assert repo.mark_episode_failed(e.id, 'failure').error_message == 'failure'
    assert repo.retry_episode(e.id).status == 'pending'
    claimed_again = repo.claim_episode_for_processing(e.id)
    assert repo.update_episode_compressed(e.id, 'New', 'Summary', expected_updated_at=claimed.updated_at) is None
    indexed = cache(repo, e.space_id, 'episode', e.id)
    compressed = repo.update_episode_compressed(e.id, 'New', 'Summary', expected_updated_at=claimed_again.updated_at)
    assert compressed.status == 'compressed' and not compressed.is_verbatim and compressed.content == 'Summary'
    assert_cache(repo, absent=[indexed])
    assert repo.delete_or_retract_episode(e.id)
    assert repo.get_episode(e.id).retracted and not repo.list_episodes(e.space_id)
    assert repo.retry_episode(e.id) is None


def test_manual_adoption_remains_owned_and_undo_is_single_step(repo):
    conv = repo.create_conversation()
    e = episode(repo, conv.id)
    note = repo.add_note_section('coding', 'Original', is_pinned=True)
    assert isinstance(note, NoteSectionRecord)
    s = repo.create_suggestion('coding', e.id, 'replace', target_section_id=note.id, base_version=note.version,
                               proposed_content='Approved', source_quote='User evidence')
    accepted = repo.accept_suggestion(s.id)
    assert (accepted.origin, accepted.source_episode_id, accepted.source_quote) == ('manual', None, 'User evidence')
    assert accepted.previous_content == 'Original' and accepted.content == 'Approved' and accepted.is_pinned
    assert repo.delete_or_retract_episode(e.id, hard_delete=True)
    assert repo.get_note_section(note.id) == accepted
    undone = repo.undo_note_section(note.id, accepted.version)
    assert undone.content == 'Original' and undone.previous_content is None
    assert repo.undo_note_section(note.id) is None


def test_auto_adoption_undo_only_if_source_unchanged(repo):
    conv = repo.create_conversation()
    old = episode(repo, conv.id, 'old')
    new = episode(repo, conv.id, 'new')
    s = repo.create_suggestion('coding', old.id, 'add', proposed_content='Original')
    note = repo.accept_suggestion(s.id)
    assert note.origin == 'auto' and note.source_episode_id == old.id
    edited = repo.update_note_section(note.id, note.version, content='Hand edit')
    assert edited.previous_content == 'Original'
    assert repo.undo_note_section(note.id, edited.version).content == 'Original'
    s = repo.create_suggestion('coding', old.id, 'replace', target_section_id=note.id, proposed_content='Same source')
    same = repo.accept_suggestion(s.id)
    assert same.previous_content == 'Original'
    assert repo.undo_note_section(note.id).content == 'Original'
    s = repo.create_suggestion('coding', new.id, 'replace', target_section_id=note.id, proposed_content='New source')
    changed = repo.accept_suggestion(s.id)
    assert changed.origin == 'auto' and changed.source_episode_id == new.id and changed.previous_content is None
    assert repo.undo_note_section(note.id) is None
    assert repo.delete_or_retract_episode(old.id)
    assert repo.get_note_section(note.id).status == 'active'
    assert repo.delete_or_retract_episode(new.id)
    assert repo.get_note_section(note.id).status == 'retracted'


def test_suggestion_conflicts_and_pending_rejected_deduplication(repo):
    conv = repo.create_conversation()
    e = episode(repo, conv.id)
    section = repo.add_note_section('coding', 'Old')

    def propose(content, **kwargs):
        return repo.create_suggestion('coding', e.id, 'replace', target_section_id=section.id,
                                      proposed_content=content, **kwargs)

    s = propose('Proposed')
    assert isinstance(s, NoteSuggestionRecord) and propose('Proposed', source_quote='other wording') == s
    rejected = repo.reject_suggestion(s.id)
    assert rejected.status == 'rejected' and propose('Proposed') == rejected
    candidate = propose('Different proposal')
    changed = repo.update_note_section(section.id, section.version, content='New manual edit')
    with pytest.raises(NoteConflictError):
        repo.update_note_section(section.id, section.version, content='Stale edit')
    with pytest.raises(NoteConflictError):
        propose('Stale generator snapshot', base_version=section.version)
    with pytest.raises(NoteConflictError):
        repo.accept_suggestion(candidate.id)
    assert {s.id for s in repo.list_suggestions('coding', 'stale')} == {candidate.id}
    assert repo.get_note_section(section.id) == changed
    with pytest.raises(NoteConflictError):
        repo.create_suggestion('journal', e.id, 'add', proposed_content='Wrong space')
    assert 'New manual edit' in repo.export_space_markdown('coding')
    remove = repo.create_suggestion('coding', e.id, 'remove', target_section_id=section.id)
    assert repo.accept_suggestion(remove.id).status == 'archived'
    assert repo.export_space_markdown('coding') == ''


@pytest.mark.parametrize('through', ['retract', 'delete', 'delete_conversation'])
def test_withdrawal_cascades_notes_suggestions_and_paired_caches(repo, through):
    conv = repo.create_conversation()
    e = episode(repo, conv.id)
    other_conv = repo.create_conversation()
    other = episode(repo, other_conv.id)
    journal_conv = repo.create_conversation(space_id='journal')
    journal = episode(repo, journal_conv.id)
    auto = repo.add_note_section('coding', 'Auto note', origin='auto', source_episode_id=e.id)
    manual = repo.add_note_section('coding', 'Manual note')
    related = repo.create_suggestion('coding', e.id, 'replace', target_section_id=manual.id, proposed_content='Proposed')
    targeted = repo.create_suggestion('coding', other.id, 'remove', target_section_id=auto.id)
    unrelated = repo.create_suggestion('coding', other.id, 'add', proposed_content='Unrelated')
    purge = [cache(repo, 'coding', 'episode', e.id), cache(repo, 'coding', 'note_section', auto.id)]
    preserve = [cache(repo, 'coding', 'note_section', manual.id), cache(repo, 'coding', 'episode', other.id),
                cache(repo, 'journal', 'episode', journal.id)]
    before = repo.get_space('coding')
    journal_before = repo.get_space('journal')
    if through == 'delete_conversation':
        # A failing final DELETE must roll back the cleanup as well as the conversation deletion.
        with repo._connect(write=True) as conn:
            conn.execute("""CREATE TRIGGER prevent_test_deletion BEFORE DELETE ON conversations
                             BEGIN SELECT RAISE(ABORT, 'injected rollback'); END""")
        with pytest.raises(sqlite3.IntegrityError, match='injected rollback'):
            repo.delete_conversation(conv.id)
        assert repo.get_note_section(auto.id) == auto and repo.get_space('coding') == before
        assert_cache(repo, present=purge + preserve)
        with repo._connect(write=True) as conn:
            conn.execute('DROP TRIGGER prevent_test_deletion')
        extra = episode(repo, conv.id, 'second')
        purge.append(cache(repo, 'coding', 'episode', extra.id))
        before = repo.get_space('coding')
        assert repo.delete_conversation(conv.id)
        assert repo.get_conversation(conv.id) is None and repo.get_episode(extra.id) is None
    else:
        assert repo.delete_or_retract_episode(e.id, hard_delete=through == 'delete')
    assert repo.get_note_section(auto.id).status == 'retracted'
    assert repo.get_note_section(manual.id) == manual
    assert {s.id for s in repo.list_suggestions('coding', 'stale')} == {related.id, targeted.id}
    assert repo.list_suggestions('coding') == [unrelated]
    after = repo.get_space('coding')
    assert after.note_revision == before.note_revision + 1 and after.recall_revision == before.recall_revision + 1
    assert repo.get_space('journal') == journal_before
    assert_cache(repo, present=preserve, absent=purge)


def test_document_import_visibility_deletion_and_rollback(repo):
    chunk = {'chunk_index': 0, 'heading_path': 'Heading', 'content': 'Document body', 'embedding_blob': b'v'}
    with pytest.raises(sqlite3.IntegrityError):
        repo.import_document('coding', 'failed.md', [chunk, chunk])
    assert repo.list_documents('coding') == [] and repo.get_space('coding').recall_revision == 0
    doc = repo.import_document('coding', 'guide.markdown', [chunk])
    assert isinstance(doc, DocumentRecord) and doc.file_format == 'md' and repo.get_document(doc.id) == doc
    saved, = repo.list_enabled_document_chunks('coding')
    assert isinstance(saved, DocumentChunkRecord) and saved.embedding_blob == b'v'
    assert 'embedding_blob' not in saved.to_dict() and not repo.list_enabled_document_chunks('journal')
    cached = cache(repo, 'coding', 'document_chunk', saved.id)
    assert not repo.set_document_enabled(doc.id, False).is_enabled
    assert not repo.list_enabled_document_chunks('coding')
    assert_cache(repo, absent=[cached])
    assert repo.set_document_enabled(doc.id, True).is_enabled
    again = cache(repo, 'coding', 'document_chunk', saved.id)
    assert repo.delete_document(doc.id) and not repo.delete_document(doc.id)
    assert repo.get_document(doc.id) is None and not repo.list_enabled_document_chunks('coding')
    assert_cache(repo, absent=[again])
