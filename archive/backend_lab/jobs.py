"""单用户同一个模型：下一次聊天优先于尚未开始的后台整理。"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from threading import Condition, Thread

from .engine import LabEngine
from .model import DEEPSEEK_URL


class Jobs:
    def __init__(self, store, resolve_model, embedder):
        self.store, self.resolve_model, self.embedder = store, resolve_model, embedder
        self.cv = Condition()
        self.queue = deque()
        self.scheduled: set[str] = set()
        self.busy_sessions: set[str] = set()
        self.running = None
        self.foreground_waiting = 0
        self.model_busy = self.closing = False
        self.thread = None

    def start(self):
        # 只恢复指向同一个本机模型的任务；用户换过地址时不重发旧原话。
        for turn in self.store.list_pending_turns():
            if (turn.get('model_binding') or {}).get('base_url') == DEEPSEEK_URL:
                # 重启不会自动重发任何原话到外部服务。此前明确授权的失败轮可由用户手动重试。
                self.store.mark_processed(turn['space_id'], turn['session_id'], turn['id'], error='云端整理未续发。')
            else:
                self.enqueue(turn)
        self.thread = Thread(target=self._work, daemon=True, name='lab-memory')
        self.thread.start()

    def close(self):
        with self.cv:
            self.closing = True
            self.cv.notify_all()
        if self.thread:
            self.thread.join(timeout=3)

    @contextmanager
    def foreground(self, conversation_id):
        with self.cv:
            if conversation_id in self.busy_sessions:
                raise BusyChat('这个会话已有一条消息在生成。')
            self.busy_sessions.add(conversation_id)
            self.foreground_waiting += 1
            try:
                self.cv.wait_for(lambda: not self.model_busy or self.closing)
                if self.closing:
                    raise BusyChat('服务正在关闭。')
                self.model_busy = True
            except BaseException:
                self.busy_sessions.discard(conversation_id)
                raise
            finally:
                self.foreground_waiting -= 1
        try:
            yield
        finally:
            with self.cv:
                self.busy_sessions.discard(conversation_id)
                self.model_busy = False
                self.cv.notify_all()

    def enqueue(self, turn):
        with self.cv:
            if turn['id'] in self.scheduled:
                return
            self.scheduled.add(turn['id'])
            self.queue.append(turn)
            self.cv.notify_all()

    def has_jobs(self, conversation_id):
        with self.cv:
            return bool(self.running and self.running['session_id'] == conversation_id) or any(job['session_id'] == conversation_id for job in self.queue)

    def _work(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closing or (self.queue and not self.foreground_waiting and not self.model_busy))
                if self.closing:
                    return
                job = self.running = self.queue.popleft()
                self.model_busy = True
            sid, cid, tid = job['space_id'], job['session_id'], job['id']
            try:
                turn = self.store.get_turn(sid, cid, tid)
                if turn['postprocess_status'] not in ('pending', 'working'):
                    continue
                if turn['postprocess_status'] == 'pending' and not self.store.mark_processing(sid, cid, tid):
                    continue
                binding = turn.get('model_binding')
                remote = (binding or {}).get('base_url') == DEEPSEEK_URL
                if remote and not (turn.get('context_info') or {}).get('cloud_organizer'):
                    self.store.mark_processed(sid, cid, tid, error='该轮未授权云端整理。')
                    continue
                model = self.resolve_model(binding)
                errors = []
                LabEngine(self.store, model, self.embedder, remote_organizer=remote).postprocess(sid, cid, turn['user_message_id'], on_error=errors.append)
                stages = {'experience': '经历压缩', 'summary': '前情摘要', 'suggestion': '笔记整理'}
                message = '、'.join(dict.fromkeys(stages.get(getattr(e, 'stage', ''), '记忆整理') for e in errors))
                self.store.mark_processed(sid, cid, tid, error=f'{message}未完成。' if message else None)
            except KeyError:
                pass  # 等待中可能删掉了会话，不能重建它。
            except Exception:
                try:
                    self.store.mark_processed(sid, cid, tid, error='本轮整理未完成，请检查原来选择的模型设置。')
                except KeyError:
                    pass
            finally:
                with self.cv:
                    self.scheduled.discard(tid)
                    self.running = None
                    self.model_busy = False
                    self.cv.notify_all()


class BusyChat(RuntimeError):
    pass
