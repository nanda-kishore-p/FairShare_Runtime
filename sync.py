"""Cooperative mutex and semaphore primitives."""

from collections import deque

from .scheduler import Scheduler


class Mutex:
    def __init__(self) -> None:
        self._owner_task_id = -1
        self._waiters: deque[int] = deque()

    def lock(self) -> None:
        scheduler = Scheduler.instance()
        if scheduler is None:
            return
        current = scheduler.current_task_id()
        if current < 0 or self._owner_task_id == current:
            return
        if self._owner_task_id == -1:
            self._owner_task_id = current
            return
        self._waiters.append(current)
        scheduler.block_current_task()

    def try_lock(self) -> bool:
        scheduler = Scheduler.instance()
        if scheduler is None:
            return False
        current = scheduler.current_task_id()
        if current < 0:
            return False
        if self._owner_task_id == -1:
            self._owner_task_id = current
            return True
        return self._owner_task_id == current

    def unlock(self) -> None:
        scheduler = Scheduler.instance()
        if self._owner_task_id == -1:
            return
        if self._waiters:
            next_task_id = self._waiters.popleft()
            if scheduler is not None:
                scheduler.wake_task(next_task_id)
            self._owner_task_id = next_task_id
        else:
            self._owner_task_id = -1


class Semaphore:
    def __init__(self, initial_count: int = 0) -> None:
        self._count = initial_count
        self._waiters: deque[int] = deque()

    def wait(self) -> None:
        scheduler = Scheduler.instance()
        if scheduler is None:
            return
        current = scheduler.current_task_id()
        if current < 0:
            return
        if self._count > 0:
            self._count -= 1
            return
        self._waiters.append(current)
        scheduler.block_current_task()

    def signal(self) -> None:
        if self._waiters:
            next_task_id = self._waiters.popleft()
            scheduler = Scheduler.instance()
            if scheduler is not None:
                scheduler.wake_task(next_task_id)
        else:
            self._count += 1

    def value(self) -> int:
        return self._count - len(self._waiters)
