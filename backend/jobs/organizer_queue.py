"""In-process organizer queue; SQLite episode status is the durable job record."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import logging
from threading import Condition, Thread, current_thread

from contracts import EpisodeRecord, ProviderConfig
from db.repository import Repository
from llm.provider import _is_loopback, normalize_base_url
from memory.turn_organizer import MAX_BATCH_SIZE, ROUTE_UNAVAILABLE, TurnOrganizer, binding_key, matches_binding

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Job:
    episode: EpisodeRecord
    manual: bool = False

    @property
    def group(self) -> tuple[str, str, tuple[str, str, str, str] | None, bool]:
        auto_apply = (self.episode.model_binding or {}).get('auto_apply_notes') == 'true'
        return (self.episode.space_id, self.episode.conversation_id, binding_key(self.episode), auto_apply)


def _local_snapshot(episode: EpisodeRecord) -> bool:
    base_url = (episode.model_binding or {}).get('base_url')
    try:
        return bool(base_url and _is_loopback(normalize_base_url(base_url)))
    except ValueError:
        return False


class OrganizerQueue:
    """One worker. Waiting foreground turns run before another background batch starts."""

    def __init__(self, repo: Repository, organizer: TurnOrganizer, *, auto_organize: bool = True):
        self.repo, self.organizer = repo, organizer
        self._auto = bool(auto_organize)
        self._cv = Condition()
        self._queue: deque[str] = deque()
        self._jobs: dict[str, _Job] = {}
        self._running: set[str] = set()
        self._foreground_waiters = 0
        self._foreground_active = False
        self._yielding = False
        self._closing = False
        self._thread: Thread | None = None

    def start(self) -> None:
        with self._cv:
            if self._thread or self._closing:
                return
            if self.repo.schema_status() == 'current':
                # Startup is one-shot. Pending cloud/unbound jobs remain pending for explicit retry.
                recovered = self.repo.reclaim_stale_working_episodes()
                pending = {episode.id: episode for space in self.repo.list_spaces()
                           for episode in reversed(self.repo.list_episodes(space.id))
                           if episode.status == 'pending' and _local_snapshot(episode)}
                pending.update((episode.id, episode) for episode in recovered)
                for episode in sorted(pending.values(), key=lambda ep: ep.created_at):
                    self._schedule(episode, manual=False)
            self._thread = Thread(target=self._work, name='memorychat-organizer', daemon=True)
            self._thread.start()

    def close(self, timeout: float | None = 3.0) -> None:
        """Stop dispatching new work. An in-flight provider request is not cancelled."""
        with self._cv:
            self._closing = True
            for id_ in self._queue:
                self._jobs.pop(id_, None)
            self._queue.clear()
            self._cv.notify_all()
            thread = self._thread
        if thread and thread != current_thread():
            thread.join(timeout=timeout)

    @contextmanager
    def foreground_turn(self, conversation_id: str) -> Iterator[None]:
        """Reserve the model slot globally, including across different conversations."""
        with self._cv:
            self._foreground_waiters += 1
            try:
                self._cv.wait_for(lambda: self._closing or (
                    (not self._running or self._yielding) and not self._foreground_active))
                if self._closing:
                    raise RuntimeError('Organizer queue is closed')
                self._foreground_active = True
            finally:
                self._foreground_waiters -= 1
                self._cv.notify_all()
        try:
            yield
        finally:
            with self._cv:
                self._foreground_active = False
                self._cv.notify_all()

    def _yield_to_foreground(self) -> None:
        # The worker keeps its claims, but does not start a new provider call while a
        # foreground turn is waiting. The foreground cannot interrupt an in-flight call.
        with self._cv:
            if self._foreground_waiters:
                self._yielding = True
                self._cv.notify_all()
                try:
                    self._cv.wait_for(lambda: not self._foreground_waiters and not self._foreground_active)
                finally:
                    self._yielding = False

    def has_active_jobs(self, conversation_id: str | None = None) -> bool:
        with self._cv:
            return any((conversation_id is None or job.episode.conversation_id == conversation_id)
                       and (job.manual or self._auto or id_ in self._running) for id_, job in self._jobs.items())

    def set_auto_organize(self, enabled: bool) -> None:
        with self._cv:
            self._auto = bool(enabled)
            self._cv.notify_all()

    def _schedule(self, episode: EpisodeRecord, *, manual: bool) -> bool:
        """Caller holds the condition; promote auto work rather than duplicating it."""
        if self._closing:
            return False
        previous = self._jobs.get(episode.id)
        if previous:
            if manual and not previous.manual and episode.id not in self._running:
                self._jobs[episode.id] = replace(previous, manual=True)
                self._cv.notify_all()
                return True
            return False
        self._jobs[episode.id] = _Job(episode, manual)
        self._queue.append(episode.id)
        self._cv.notify_all()
        return True

    def enqueue_episode(self, episode_id: str, *, manual: bool = False) -> bool:
        """Schedule a freshly registered pending turn, or explicitly retry a failed one."""
        with self._cv:
            if self._closing or self.repo.schema_status() != 'current':
                return False
            episode = self.repo.get_episode(episode_id)
            if episode is None or episode.retracted:
                return False
            if episode.status == 'failed' and manual:
                episode = self.repo.retry_episode(episode_id)
            return bool(episode and episode.status == 'pending' and self._schedule(episode, manual=manual))

    def enqueue_space(self, space_id: str) -> int:
        """Manually schedule outstanding work in one space, honoring each original route."""
        with self._cv:
            if self._closing or self.repo.schema_status() != 'current':
                return 0
            return sum(self.enqueue_episode(ep.id, manual=True)
                       for ep in reversed(self.repo.list_episodes(space_id)) if ep.status in {'pending', 'failed'})

    def _ready(self) -> bool:
        return (not self._foreground_active and not self._foreground_waiters
                and (bool(self._queue) if self._auto else any(self._jobs[id_].manual for id_ in self._queue)))

    def _take(self) -> list[_Job]:
        first = next(self._jobs[id_] for id_ in self._queue if self._auto or self._jobs[id_].manual)
        group = first.group
        jobs = []
        waiting = deque()
        for id_ in self._queue:
            job = self._jobs[id_]
            if len(jobs) < MAX_BATCH_SIZE and (self._auto or job.manual) and job.group == group:
                jobs.append(job)
                self._running.add(id_)
            else:
                waiting.append(id_)
        self._queue = waiting
        return jobs

    def _resolve(self, episode: EpisodeRecord) -> tuple[ProviderConfig, str] | None:
        key = binding_key(episode)
        if key is None:
            return None
        provider = self.repo.get_provider_config(key[0])
        if provider and matches_binding(episode, provider, key[1]):
            return provider, key[1]
        return None

    def _run_batch(self, batch: list[_Job]) -> None:
        claims = []
        try:
            for job in batch:
                claim = self.repo.claim_episode_for_processing(job.episode.id)
                if claim is not None:
                    claims.append(claim)
            if not claims:
                return
            route = self._resolve(claims[0])
            if route is None:
                for ep in claims:
                    self.repo.mark_episode_failed(ep.id, ROUTE_UNAVAILABLE, expected_updated_at=ep.updated_at)
                return
            provider, model = route
            auto_apply = (claims[0].model_binding or {}).get('auto_apply_notes') == 'true'
            outcomes = self.organizer.organize_batch(
                claims, provider, model, before_request=self._yield_to_foreground, auto_apply_notes=auto_apply,
            )
            if any(out.episode and out.episode.status in {'verbatim', 'compressed'} for out in outcomes):
                self.organizer.maybe_roll_summary(claims[0].conversation_id, provider, model)
        except Exception:
            # Never log or persist provider exception bodies, which may contain authenticated data.
            _LOG.warning('Background turn organization did not complete')
            for ep in claims:
                try:
                    self.repo.mark_episode_failed(ep.id, '本轮整理未完成。', expected_updated_at=ep.updated_at)
                except Exception:
                    _LOG.warning('Could not record the organizer failure')

    def _work(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closing or self._ready())
                if self._closing:
                    return
                batch = self._take()
            try:
                self._run_batch(batch)
            finally:
                with self._cv:
                    for job in batch:
                        self._running.discard(job.episode.id)
                        self._jobs.pop(job.episode.id, None)
                    self._cv.notify_all()
