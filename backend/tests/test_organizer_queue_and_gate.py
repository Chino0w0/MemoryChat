from __future__ import annotations

from threading import Event, Thread
from time import monotonic, sleep

import pytest

from contracts import GateResult
from db.repository import Repository
from jobs.organizer_queue import OrganizerQueue
from memory.hybrid_index import SpaceHybridIndex
from memory.turn_organizer import TurnOrganizer
from ml.embedder import MemoryEmbedder
from ml.gate_service import GateService

LOCAL = 'http://127.0.0.1:11434/v1'
CLOUD = 'https://model.example.com/v1'


class Classifier:
    def predict(self, text):
        label = 'profile' if text.startswith(('我以后', '我习惯')) else 'skip'
        return GateResult(label=label, confidence=0.9, probs={'skip': 0.9, 'profile': 0.08, 'episodic': 0.02})


class Caller:
    def __init__(self):
        self.calls = []
        self.on_notes = lambda _: {'action': 'none'}

    def complete_structured_json(self, provider, model, *, user_payload, **options):
        self.calls.append((provider.base_url, model, user_payload, options))
        if 'turns' in user_payload:
            return {'episodes': [{'episode_id': turn['episode_id'], 'title': 'Compressed',
                                  'content': 'Known outcome is unconfirmed.'}
                                 for turn in reversed(user_payload['turns'])]}
        return self.on_notes(user_payload)


@pytest.fixture
def setup(tmp_path):
    repo = Repository(tmp_path / 'organizer.sqlite3')
    repo.init_db()
    repo.upsert_provider('local', 'Local', LOCAL, ['small', 'alternate'])
    repo.upsert_provider('cloud', 'Cloud', CLOUD, ['small'])
    structured = Caller()
    index = SpaceHybridIndex(repo, MemoryEmbedder(use_bge_if_cached=False))
    organizer = TurnOrganizer(repo, structured, GateService(lr_gate=Classifier()), index)
    return repo, structured, organizer, repo.get_provider_config('local')


def pair(repo, conv, user, assistant, *, status='pending', binding=None, refs=None):
    turn_id = f'turn-{len(repo.list_messages(conv.id))}'
    repo.add_message(conv.id, 'user', user, turn_id=turn_id, memory_allowed=True, delivery_status='pending')
    message = repo.add_message(conv.id, 'assistant', assistant, turn_id=turn_id, memory_allowed=True,
                               delivery_status='pending', memory_refs=refs)
    payload = {'title': 'Conversation', 'content': f'用户：{user}\n助手：{assistant}', 'status': status,
               'model_binding': {'provider_id': 'local', 'model': 'small', 'base_url': LOCAL}
               if binding is None else binding}
    assert repo.commit_completed_turn(conv.id, turn_id, payload) == 2
    [episode] = [ep for ep in repo.list_episodes(conv.space_id, conv.id) if ep.assistant_message_id == message.id]
    return episode


def proposal(action='add', *, quote='', content='Proposal', section=None):
    return {'action': action, 'source_quote': quote, 'proposed_content': content,
            'heading': 'Test settings', 'target_section_id': section}


def wait_for(predicate, timeout=5):
    end = monotonic() + timeout
    while monotonic() < end:
        if predicate():
            return
        sleep(0.01)
    assert predicate(), 'organizer did not reach the expected state'


def test_verbatim_helper_and_short_turn_index_without_model(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    exact = 'e' * 699
    ep = pair(repo, conv, exact, '!', status='pending')
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.episode.status == 'verbatim' and outcome.episode.is_verbatim
    assert outcome.episode.content == ep.content and outcome.episode.error_message == ''
    assert caller.calls == []
    with repo._connect() as db:
        assert db.execute('SELECT 1 FROM recall_index_cache WHERE item_id=?', (ep.id,)).fetchone()
    assert repo.mark_episode_verbatim(ep.id) is None
    pending = pair(repo, conv, 'Some question', 'Some answer')
    completed = repo.mark_episode_verbatim(pending.id, embedding_blob=b'vector', vector_fingerprint='test')
    assert (completed.status, completed.embedding_blob, completed.vector_fingerprint) == ('verbatim', b'vector', 'test')
    deleted = pair(repo, conv, 'Some question', 'Some answer')
    assert repo.delete_or_retract_episode(deleted.id)
    assert repo.mark_episode_verbatim(deleted.id) is None


def test_groups_four_long_turns_validates_output_mapping_and_budget(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    episodes = [pair(repo, conv, 'x' * 701, f'answer: {n}') for n in range(4)]
    outcomes = organizer.organize_batch(episodes, provider, 'small')
    assert [out.episode.id for out in outcomes] == [ep.id for ep in episodes]
    assert all(out.episode.status == 'compressed' and not out.episode.is_verbatim for out in outcomes)
    assert [len(payload['turns']) for _, _, payload, _ in caller.calls] == [4]
    with pytest.raises(ValueError, match='four'):
        organizer.organize_batch([*episodes, pair(repo, conv, 'too many', 'to batch')], provider, 'small')
    with pytest.raises(ValueError, match='same conversation'):
        organizer.organize_batch([episodes[0], pair(repo, repo.create_conversation(), 'another', 'conversation')],
                                 provider, 'small')
    huge = [pair(repo, conv, '字' * 10_000, '句' * 10_000) for _ in range(2)]
    organizer.organize_batch(huge, provider, 'small')
    assert [len(payload['turns']) for _, _, payload, _ in caller.calls] == [4, 1, 1]
    assert all(sum(len(t['user_text']) + len(t['assistant_text']) for t in payload['turns']) <= 8_000
               for _, _, payload, _ in caller.calls)
    assert all(len(payload['turns'][0]['user_text']) <= 1470 for _, _, payload, _ in caller.calls[1:])


def test_explicit_note_add_is_verbatim_and_episode_retraction_cascades(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    quote = '记住：以后用 pytest 运行测试'
    ep = pair(repo, conv, quote, '明白。')
    caller.on_notes = lambda _: proposal(quote=quote, content='Fabricated details should not be stored')
    result = organizer.organize_turn(ep, provider, 'small')
    assert result.gate_trace.bypassed and result.suggestion is None and len(caller.calls) == 1
    assert (result.note.content, result.note.source_quote, result.note.source_episode_id, result.note.origin) == (
        '以后用 pytest 运行测试', quote, ep.id, 'auto')
    assert repo.delete_or_retract_episode(ep.id)
    assert repo.get_note_section(result.note.id).status == 'retracted'


@pytest.mark.parametrize('quote', ['', 'pytestish', '记住'])
def test_direct_note_rejects_short_or_fabricated_quote(setup, quote):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    ep = pair(repo, conv, '记住：以后用 pytest', '明白。')
    caller.on_notes = lambda _: proposal(quote=quote)
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.note is None and outcome.suggestion is None
    assert not repo.list_note_sections(conv.space_id)


@pytest.mark.parametrize('action', ['replace', 'remove'])
def test_explicit_existing_sections_require_review(setup, action):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    note = repo.add_note_section(conv.space_id, '以后用 pytest', 'pytest')
    quote = '记住：pytest 设置变更'
    ep = pair(repo, conv, quote, '明白。')
    caller.on_notes = lambda _: proposal(action, quote=quote, content='以后用 unittest', section=note.id)
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.note is None and outcome.suggestion.status == 'pending'
    assert outcome.suggestion.action == action and outcome.suggestion.base_version == note.version
    assert repo.get_note_section(note.id) == note


def test_related_evidence_and_optimistic_conflict_during_generation(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    note = repo.add_note_section(conv.space_id, 'pytest settings', 'pytest')
    related = pair(repo, conv, 'pytest 作为测试工具', '准备了测试脚本。', status='verbatim')
    other = pair(repo, repo.create_conversation(space_id='journal'), 'pytest journal', 'Keep private.', status='verbatim')
    quote = '我以后用 pytest 编写测试'
    ep = pair(repo, conv, quote, '明白。')

    def edit_during_call(payload):
        assert payload['user_text'] == quote
        assert [row['id'] for row in payload['supporting_episodes']] == [related.id]
        assert other.id not in str(payload)
        assert [row['version'] for row in payload['note_sections']] == [note.version]
        repo.update_note_section(note.id, note.version, content='User manual override')
        return proposal('replace', quote=quote, section=note.id)

    caller.on_notes = edit_during_call
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.stale_discarded and outcome.suggestion is None
    assert repo.get_note_section(note.id).content == 'User manual override'
    assert not repo.list_suggestions(conv.space_id)


def test_automatic_add_is_pending(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    quote = '我以后用 pytest 编写测试'
    ep = pair(repo, conv, quote, '明白。')
    caller.on_notes = lambda _: proposal(quote=quote, content='以后用 pytest 编写测试')
    out = organizer.organize_turn(ep, provider, 'small')
    assert out.note is None and out.suggestion.status == 'pending'
    assert not repo.list_note_sections(conv.space_id)


@pytest.mark.parametrize(('previous', 'content', 'want_call', 'pending'), [
    ('你偏好哪个测试工具？\n1. pytest\n2. unittest', 'unittest', True, True),
    ('你偏好哪个测试工具？\n1. pytest\n2. unittest', 'pytest', True, False),
    ('你偏好哪个测试工具？\n1. pytest\n2. unittest', 'unittest 每天执行', True, False),
    ('你偏好 pytest 还是 unittest？', 'unittest', False, False),
    ('', 'unittest', False, False),
])
def test_short_confirmation_only_reviews_clear_grounded_selection(setup, previous, content, want_call, pending):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    if previous:
        pair(repo, conv, '请举例', previous, status='verbatim')
    quote = '对，就第二个'
    ep = pair(repo, conv, quote, '明白。')
    caller.on_notes = lambda _: proposal(quote=quote, content=content)
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert bool(caller.calls) == want_call
    assert outcome.note is None and bool(outcome.suggestion) == pending
    assert not repo.list_note_sections(conv.space_id)
    if pending:
        assert outcome.gate_trace.used_context
        assert outcome.suggestion.status == 'pending'
        assert (outcome.suggestion.source_quote, outcome.suggestion.proposed_content) == (quote, 'unittest')


@pytest.mark.parametrize('when', ['disabled_before', 'deleted_before', 'disabled_during', 'deleted_during'])
def test_document_withdrawal_filters_current_assistant_and_blocks_write(setup, when):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    doc = repo.import_document(conv.space_id, 'guide.md', [{'chunk_index': 0, 'heading_path': '', 'content': 'Private'}])
    quote = '记住：以后用 pytest'
    ep = pair(repo, conv, quote, 'REVOCABLE DOC PARAPHRASE', refs=[{'document_id': doc.id}])

    def withdraw():
        if when.startswith('disabled'):
            assert not repo.set_document_enabled(doc.id, False).is_enabled
        else:
            assert repo.delete_document(doc.id)

    if when.endswith('before'):
        withdraw()

    def decide(payload):
        assert payload['assistant_text'] == ('REVOCABLE DOC PARAPHRASE' if when.endswith('during') else '')
        if when.endswith('during'):
            withdraw()
        return proposal(quote=quote)

    caller.on_notes = decide
    out = organizer.organize_turn(ep, provider, 'small')
    assert len(caller.calls) == 1
    assert out.note is None and out.suggestion is None
    assert not repo.list_note_sections(conv.space_id) and not repo.list_suggestions(conv.space_id)


@pytest.mark.parametrize('before', [True, False])
def test_previous_document_withdrawal_prevents_short_confirmation_suggestion(setup, before):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    doc = repo.import_document(conv.space_id, 'guide.txt', [{'chunk_index': 0, 'heading_path': '', 'content': 'Private'}])
    pair(repo, conv, '请举例', '建议用 pytest？', status='verbatim', refs=[{'document_id': doc.id}])
    ep = pair(repo, conv, '是的', '明白。')
    if before:
        repo.set_document_enabled(doc.id, False)

    def decide(payload):
        assert 'pytest' in payload['confirmed_context']
        repo.set_document_enabled(doc.id, False)
        return proposal(quote='是的', content='pytest')

    caller.on_notes = decide
    out = organizer.organize_turn(ep, provider, 'small')
    assert out.gate_trace.used_context and out.suggestion is None and out.note is None
    assert bool(caller.calls) is not before


def test_rolling_summary_reuses_completed_episode_content_and_cursor(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    turns = [pair(repo, conv, f'original {i}', 'answer', status='pending') for i in range(6)]
    for i in range(2):
        assert repo.claim_episode_for_processing(turns[i].id)
        assert repo.update_episode_compressed(turns[i].id, 'Compressed', f'episode {i}')
    summary = organizer.maybe_roll_summary(conv.id, provider, 'small')
    assert summary.trusted and summary.covered_until_msg_id == turns[1].assistant_message_id
    assert 'episode 0' in summary.summary_text and 'episode 1' in summary.summary_text
    assert 'original 0' not in summary.summary_text
    assert organizer.maybe_roll_summary(conv.id, provider, 'small') is None
    for i in range(6, 8):
        pair(repo, conv, f'original {i}', 'answer')
    for ep in turns[2:4]:
        repo.mark_episode_verbatim(ep.id)
    updated = organizer.maybe_roll_summary(conv.id, provider, 'small')
    assert updated.covered_until_msg_id == turns[3].assistant_message_id
    assert 'episode 0' in updated.summary_text and 'original 3' in updated.summary_text
    assert caller.calls == []


def test_queue_recovers_only_loopback_then_manual_space_retry(setup):
    repo, caller, organizer, _ = setup
    conv = repo.create_conversation()
    journal = repo.create_conversation(space_id='journal')
    cloud = {'provider_id': 'cloud', 'model': 'small', 'base_url': CLOUD}
    missing = {'provider_id': 'local', 'model': 'small'}
    local_pending = pair(repo, conv, 'x' * 710, 'local pending')
    local_working = pair(repo, conv, 'x' * 710, 'local working')
    cloud_pending = pair(repo, conv, 'x' * 710, 'cloud pending', binding=cloud)
    cloud_working = pair(repo, conv, 'x' * 710, 'cloud working', binding=cloud)
    missing_working = pair(repo, conv, 'x' * 710, 'missing working', binding=missing)
    missing_pending = pair(repo, conv, 'x' * 710, 'missing pending', binding=missing)
    untouched = pair(repo, journal, 'x' * 710, 'different space', binding=cloud)
    for ep in (local_working, cloud_working, missing_working):
        assert repo.claim_episode_for_processing(ep.id)
    queue = OrganizerQueue(repo, organizer)
    try:
        queue.start()
        queue.start()
        wait_for(lambda: not queue.has_active_jobs())
        assert {url for url, *_ in caller.calls} == {LOCAL}
        assert all(repo.get_episode(ep.id).status == 'compressed' for ep in (local_pending, local_working))
        assert all(repo.get_episode(ep.id).status == 'pending' for ep in (cloud_pending, missing_pending, untouched))
        for ep in (cloud_working, missing_working):
            failed = repo.get_episode(ep.id)
            assert failed.status == 'failed' and failed.error_message == '上次整理中断，未自动续发至云端，可手动重试。'
        queue.set_auto_organize(False)
        assert queue.enqueue_space(conv.space_id) == 4
        wait_for(lambda: not queue.has_active_jobs())
        assert all(repo.get_episode(ep.id).status == 'compressed' for ep in (cloud_pending, cloud_working))
        assert all(repo.get_episode(ep.id).status == 'failed' for ep in (missing_pending, missing_working))
        assert repo.get_episode(untouched.id).status == 'pending'
        assert {url for url, *_ in caller.calls} == {LOCAL, CLOUD}
    finally:
        queue.close()


@pytest.mark.parametrize('change', ['disabled', 'address', 'model', 'deleted', 'protocol'])
def test_fixed_route_is_checked_at_dispatch_and_never_falls_back(setup, change):
    repo, caller, organizer, _ = setup
    conv = repo.create_conversation()
    binding = {'provider_id': 'local', 'model': 'small', 'base_url': LOCAL, 'protocol': 'openai'}
    queue = OrganizerQueue(repo, organizer)
    try:
        with queue.foreground_turn(conv.id):
            queue.start()
            ep = pair(repo, conv, 'x' * 710, 'answer', binding=binding)
            assert queue.enqueue_episode(ep.id)
            assert not queue.enqueue_episode(ep.id)
            if change == 'deleted':
                repo.delete_provider('local')
            else:
                repo.upsert_provider('local', 'Local', CLOUD if change == 'address' else LOCAL,
                                     ['alternate'] if change == 'model' else ['small'],
                                     is_enabled=change != 'disabled', protocol='ollama' if change == 'protocol' else 'openai')
            assert repo.get_episode(ep.id).status == 'pending'
        wait_for(lambda: not queue.has_active_jobs())
        assert repo.get_episode(ep.id).status == 'failed'
        assert caller.calls == []
    finally:
        queue.close()


def test_foreground_waiter_runs_before_next_background_batch_and_pause(setup, monkeypatch):
    repo, _, organizer, _ = setup
    first = repo.create_conversation()
    second = repo.create_conversation()
    queue = OrganizerQueue(repo, organizer, auto_organize=False)
    started, release, foreground_entered, foreground_leave = (Event() for _ in range(4))
    execution = []
    run_batch = queue._run_batch

    def block_first(batch):
        execution.append(batch[0].episode.conversation_id)
        if batch[0].episode.conversation_id == first.id:
            started.set()
            release.wait(5)
        run_batch(batch)

    def foreground():
        with queue.foreground_turn(second.id):
            execution.append('foreground')
            foreground_entered.set()
            foreground_leave.wait(5)

    monkeypatch.setattr(queue, '_run_batch', block_first)
    thread = Thread(target=foreground)
    try:
        assert queue.enqueue_episode(pair(repo, first, 'hi', 'reply').id)
        assert queue.enqueue_episode(pair(repo, second, 'hi', 'reply').id)
        queue.start()
        assert not queue.has_active_jobs() and not started.is_set()
        queue.set_auto_organize(True)
        assert started.wait(5)
        thread.start()
        wait_for(lambda: queue._foreground_waiters == 1)
        release.set()
        assert foreground_entered.wait(5)
        assert execution == [first.id, 'foreground']
        foreground_leave.set()
        wait_for(lambda: not queue.has_active_jobs())
        assert execution == [first.id, 'foreground', second.id]
    finally:
        release.set()
        foreground_leave.set()
        if thread.ident is not None:
            thread.join(5)
        queue.close()


@pytest.mark.parametrize(('user', 'previous', 'draft', 'expected'), [
    ('是的', '建议使用第二个方案', '方案', None),
    ('是的', '你偏好哪个测试工具？', 'pytest', None),
    ('pytest', '你偏好哪个测试工具？', 'pytest', 'pytest'),
    ('对，就第二个', '建议测试方案？\n1. pytest\n2. 只在 CI 用 unittest', 'unittest', '只在 CI 用 unittest'),
    ('对，不用第二个', '建议测试方案？\n1. pytest\n2. 只在 CI 用 unittest', 'unittest', None),
])
def test_confirmation_does_not_invent_targets_or_drop_qualifiers(setup, user, previous, draft, expected):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    pair(repo, conv, '请举例', previous, status='verbatim')
    ep = pair(repo, conv, user, '明白。')
    caller.on_notes = lambda _: proposal(quote=user, content=draft)
    result = organizer.organize_turn(ep, provider, 'small')
    assert result.note is None
    assert (result.suggestion.proposed_content if result.suggestion else None) == expected


def test_route_is_rechecked_between_budget_limited_requests(setup, monkeypatch):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    turns = [pair(repo, conv, '字' * 10_000, '句' * 10_000) for _ in range(2)]
    complete = caller.complete_structured_json

    def disable(*args, **kwargs):
        reply = complete(*args, **kwargs)
        repo.upsert_provider('local', 'Local', LOCAL, ['small'], is_enabled=False)
        return reply

    monkeypatch.setattr(caller, 'complete_structured_json', disable)
    first, second = organizer.organize_batch(turns, provider, 'small')
    assert first.episode.status == 'compressed' and second.episode.status == 'failed'
    assert len(caller.calls) == 1


def test_foreground_also_gets_slot_between_requests_in_same_batch(setup, monkeypatch):
    repo, caller, organizer, _ = setup
    conv = repo.create_conversation()
    turns = [pair(repo, conv, '字' * 10_000, '句' * 10_000) for _ in range(2)]
    queue = OrganizerQueue(repo, organizer)
    first_call, release_call, foreground, release_foreground = (Event() for _ in range(4))
    complete = caller.complete_structured_json

    def block_first(*args, **kwargs):
        reply = complete(*args, **kwargs)
        if len(caller.calls) == 1:
            first_call.set()
            release_call.wait(5)
        return reply

    def chat():
        with queue.foreground_turn(conv.id):
            foreground.set()
            release_foreground.wait(5)

    monkeypatch.setattr(caller, 'complete_structured_json', block_first)
    thread = Thread(target=chat)
    try:
        queue.start()
        assert first_call.wait(5)
        thread.start()
        wait_for(lambda: queue._foreground_waiters == 1)
        release_call.set()
        assert foreground.wait(5)
        assert len(caller.calls) == 1
        release_foreground.set()
        wait_for(lambda: not queue.has_active_jobs())
        assert len(caller.calls) == 2
        assert all(repo.get_episode(ep.id).status == 'compressed' for ep in turns)
    finally:
        release_call.set()
        release_foreground.set()
        if thread.ident is not None:
            thread.join(5)
        queue.close()


@pytest.mark.parametrize('withdraw_during_compression', [False, True])
def test_document_paraphrase_is_not_used_after_revocation_in_compression(setup, monkeypatch, withdraw_during_compression):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    doc = repo.import_document(conv.space_id, 'guide.txt', [{'chunk_index': 0, 'heading_path': '', 'content': 'Private'}])
    ep = pair(repo, conv, 'x' * 710, 'DOCUMENT PARAPHRASE', refs=[{'document_id': doc.id}])
    if not withdraw_during_compression:
        repo.set_document_enabled(doc.id, False)
    complete = caller.complete_structured_json

    def withdraw(*args, **kwargs):
        [turn] = kwargs['user_payload']['turns']
        assert turn['assistant_text'] == ('DOCUMENT PARAPHRASE' if withdraw_during_compression else '')
        if withdraw_during_compression:
            repo.set_document_enabled(doc.id, False)
        return complete(*args, **kwargs)

    monkeypatch.setattr(caller, 'complete_structured_json', withdraw)
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert len(caller.calls) == 1
    assert outcome.episode.status == ('failed' if withdraw_during_compression else 'compressed')
    assert outcome.suggestion is None


@pytest.mark.parametrize('trusted', [False, True])
def test_rolling_summary_preserves_legacy_or_cursorless_summary(setup, trusted):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    for i in range(6):
        pair(repo, conv, f'original {i}', 'answer', status='verbatim')
    original = repo.upsert_summary(conv.id, 'Unlocated source', trusted=trusted)
    assert organizer.maybe_roll_summary(conv.id, provider, 'small') is None
    assert repo.get_summary(conv.id) == original and not caller.calls


def test_related_keeps_note_sections_even_with_many_episodes(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    note = repo.add_note_section(conv.space_id, '后端主力用 Python + FastAPI', '技术栈与习惯')
    for i in range(10):
        pair(repo, conv, f'第 {i} 轮讨论 Python 和 FastAPI 接口性能', '收到，已整理。', status='verbatim')
    quote = '我以后后端主力改成 Go + Gin，不再用 FastAPI'
    ep = pair(repo, conv, quote, '明白。')
    seen_payloads = []

    def inspect_and_replace(payload):
        seen_payloads.append(payload)
        return proposal('replace', quote=quote, content='后端主力改成 Go + Gin', section=note.id)

    caller.on_notes = inspect_and_replace
    outcome = organizer.organize_turn(ep, provider, 'small', auto_apply_notes=True)
    assert len(seen_payloads) == 1
    assert [row['id'] for row in seen_payloads[0]['note_sections']] == [note.id]
    assert len(seen_payloads[0]['supporting_episodes']) <= 3
    assert outcome.note is not None and outcome.note.version == 2
    assert outcome.note.previous_content == '后端主力用 Python + FastAPI'


def test_source_quote_normalizes_whitespace_and_punctuation_back_to_verbatim_slice(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    user_text = '我习惯用 AI 产品做深度验证：尤其是 ENTJ 和巨蟹座这种拉扯场景。'
    ep = pair(repo, conv, user_text, '明白。')
    # Simulate an LLM dropping CJK-ASCII spaces and converting fullwidth colon to ASCII colon.
    caller.on_notes = lambda _: proposal(
        'add',
        quote='用AI产品做深度验证:尤其是ENTJ和巨蟹座',
        content='习惯用 AI 产品做深度验证。',
    )
    outcome = organizer.organize_turn(ep, provider, 'small', auto_apply_notes=True)
    assert outcome.note is not None
    assert outcome.note.source_quote == '用 AI 产品做深度验证：尤其是 ENTJ 和巨蟹座'
    assert outcome.note.source_quote in user_text


def test_oversized_compressed_episode_is_clipped_instead_of_failed(setup, monkeypatch):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    ep = pair(repo, conv, 'x' * 750, 'y' * 200)
    monkeypatch.setattr(
        caller, 'complete_structured_json',
        lambda *_a, **_kw: {'episodes': [{'episode_id': ep.id, 'title': 'Long', 'content': '摘' * 1500}]},
    )
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.episode is not None
    assert outcome.episode.status == 'compressed'
    assert len(outcome.episode.content) == 1200 and outcome.episode.content.endswith('…')


def test_maybe_roll_summary_caps_at_3200_chars(setup):
    repo, _caller, organizer, provider = setup
    conv = repo.create_conversation()
    for i in range(14):
        pair(repo, conv, f'第 {i} 轮工程讨论 ' + ('A' * 260), '已整理结论 ' + ('B' * 260), status='verbatim')
    for _ in range(3):
        organizer.maybe_roll_summary(conv.id, provider, 'small', recent_window=4, batch_size=4)
    summary = repo.get_summary(conv.id)
    assert summary is not None and len(summary.summary_text) <= 3200


def test_organizer_queue_retry_preserves_auto_apply_notes(setup):
    from jobs.organizer_queue import OrganizerQueue

    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    quote = '我习惯用 pytest 做后端测试'
    ep = pair(
        repo, conv, quote, '明白。', status='pending',
        binding={
            'provider_id': provider.id, 'model': 'small',
            'protocol': provider.protocol, 'base_url': provider.base_url,
            'auto_apply_notes': 'true',
        },
    )
    claimed = repo.claim_episode_for_processing(ep.id)
    assert claimed is not None
    repo.mark_episode_failed(ep.id, 'temporary failure', expected_updated_at=claimed.updated_at)
    retried = repo.retry_episode(ep.id)
    assert retried is not None and retried.status == 'pending'
    caller.on_notes = lambda _: proposal('add', quote=quote, content='长期偏好使用 pytest 做后端测试。')
    queue = OrganizerQueue(repo, organizer, auto_organize=False)
    queue.start()
    try:
        assert queue.enqueue_space(conv.space_id) == 1
        wait_for(lambda: not queue.has_active_jobs())
    finally:
        queue.close()
    assert any('pytest' in note.content for note in repo.list_note_sections(conv.space_id))
    assert repo.list_suggestions(conv.space_id) == []


def test_gate_service_explicit_remember_with_mixed_third_person_and_pure_third_person():
    from ml.gate_service import GateService

    gate = GateService(lr_gate=None, rbt3_checkpoint=None, use_default_lr=False)
    mixed = gate.evaluate('请记住我有个室友叫小王，我平时写 Python')
    assert mixed.bypassed is True and mixed.label == 'profile'
    assert 'Python' in mixed.triggered_clause and '小王' not in mixed.triggered_clause

    pure_third = gate.evaluate('请记住我室友喜欢用 Java')
    assert pure_third.label == 'skip' and pure_third.bypassed is False

    self_reaction = gate.evaluate('请记住我讨厌别人打断我说话')
    assert self_reaction.bypassed is True and self_reaction.label == 'profile'


def test_explicit_mixed_third_person_direct_add_publishes_self_clause_only(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    text = '请记住我室友阿强迷恋 Java，但我自己平时主写 Python'
    ep = pair(repo, conv, text, '明白。')
    caller.on_notes = lambda _: proposal('add', quote='我自己平时主写 Python', content='平时主写 Python')
    outcome = organizer.organize_turn(ep, provider, 'small', auto_apply_notes=True)
    assert outcome.note is not None
    assert 'Python' in outcome.note.content
    assert '阿强' not in outcome.note.content and 'Java' not in outcome.note.content


def test_compressed_multimodal_episode_preserves_image_badge(setup):
    repo, caller, organizer, provider = setup
    conv = repo.create_conversation()
    turn_id = 'turn-img-compress'
    repo.add_message(conv.id, 'user', '看看这两张架构图对比', turn_id=turn_id, memory_allowed=True, delivery_status='pending')
    long_reply = '详细对比分析：' + '架构分层清晰。' * 120
    assistant = repo.add_message(conv.id, 'assistant', long_reply, turn_id=turn_id, memory_allowed=True, delivery_status='pending')
    payload = {
        'title': '看看这两张架构图对比',
        'content': f'用户：看看这两张架构图对比 [附 2 张图片]\n助手：{long_reply}',
        'status': 'pending',
        'model_binding': {'provider_id': 'local', 'model': 'small', 'base_url': LOCAL},
    }
    assert repo.commit_completed_turn(conv.id, turn_id, payload) == 2
    [ep] = [item for item in repo.list_episodes(conv.space_id, conv.id) if item.assistant_message_id == assistant.id]
    outcome = organizer.organize_turn(ep, provider, 'small')
    assert outcome.episode is not None
    assert outcome.episode.status == 'compressed'
    assert '[附 2 张图片]' in outcome.episode.content
    assert '[附 2 张图片]' in caller.calls[0][2]['turns'][0]['user_text']
