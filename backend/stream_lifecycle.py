"""把同步模型流和有界整理任务接到 SSE；两者的取消边界是文本提交。"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore

import anyio
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class FinalizersBusy(RuntimeError):
    pass


class FinalizerPool:
    """仅在提交后接手；限制正在执行和排队的轮数，不积压无限 future。"""

    def __init__(self, workers: int = 2, capacity: int = 8):
        self._slots = BoundedSemaphore(capacity)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="memorychat-finalize")

    def submit(self, stages: Sequence[Callable[[], str | None]]) -> list[Future[str | None]]:
        if not self._slots.acquire(blocking=False):
            raise FinalizersBusy("记忆整理队列已满，本轮未自动整理。")
        receipts: list[Future[str | None]] = [Future() for _ in stages]

        def run():
            try:
                for stage, receipt in zip(stages, receipts):
                    try:
                        receipt.set_result(stage())
                    except Exception as exc:
                        receipt.set_exception(exc)
            finally:
                self._slots.release()

        try:
            self._pool.submit(run)
        except RuntimeError:
            self._slots.release()
            raise FinalizersBusy("服务正在关闭，本轮未自动整理。") from None
        return receipts

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=False)


class TurnResponse(StreamingResponse):
    def __init__(self, generation: Generator[str, None, None], cancel: Callable[[], None],
                 receipts: list[Future[str | None]]):
        self._generation = generation
        self._cancel = cancel

        async def events():
            while True:
                # 同步生成器一次只前进一步，不预读整个回答；取消时不并发 close 正在执行的 next。
                frame = await anyio.to_thread.run_sync(next, generation, None)
                if frame is None:
                    break
                yield frame
            for receipt in receipts:
                # 客户端断开仅取消等待；工作线程及其结果不属于该请求的取消域。
                frame = await asyncio.shield(asyncio.wrap_future(receipt))
                if frame is not None:
                    yield frame

        super().__init__(events(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # 发送响应头、正文或回执时断线都走这里，包括生成器尚未首次 next 的情形。
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()
                await anyio.to_thread.run_sync(self._generation.close)
                await anyio.to_thread.run_sync(self._cancel)
