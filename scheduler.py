"""CFS-inspired cooperative scheduler using stackful greenlets."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from greenlet import getcurrent, greenlet

from .policy import SchedulingPolicy, TaskStatus
from .resource_manager import ResourceManager
from .telemetry import Telemetry


NICE_WEIGHTS = (
    88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916,
    9548, 7620, 6100, 4904, 3906, 3121, 2501, 1991, 1586, 1277,
    1024, 820, 655, 526, 423, 335, 272, 215, 172, 137,
    110, 87, 70, 56, 45, 36, 29, 23, 18, 15,
)


@dataclass
class TaskControlBlock:
    task_id: int
    name: str
    body: Callable[[], None]
    nice: int
    weight: int
    status: TaskStatus = TaskStatus.READY
    vruntime_ns: int = 0
    total_run_ns: int = 0
    last_run_ns: int = 0
    slice_start_ns: int = 0
    allocation_bytes: int = 0
    allocation_ops: int = 0
    free_ops: int = 0
    yield_count: int = 0
    throttled: bool = False
    context: greenlet | None = field(default=None, repr=False)


class Scheduler:
    _instance: Scheduler | None = None

    def __init__(
        self,
        policy: SchedulingPolicy,
        resource_manager: ResourceManager | None = None,
    ) -> None:
        del policy
        self._policy = SchedulingPolicy.CFS
        self._resource_manager = resource_manager
        self._tasks: list[TaskControlBlock] = []
        self._current_task: TaskControlBlock | None = None
        self._telemetry = Telemetry()
        self._ready: dict[int, TaskControlBlock] = {}
        self._ready_run_ns_sum = 0
        self._scheduler_greenlet: greenlet | None = None
        Scheduler._instance = self

    def create_task(self, name: str, body: Callable[[], None], nice: int = 0) -> int:
        task_id = len(self._tasks)
        task = TaskControlBlock(
            task_id=task_id,
            name=name,
            body=body,
            nice=nice,
            weight=self._weight_from_nice(nice),
        )
        self._tasks.append(task)
        self._insert_ready_task(task)
        self._telemetry.register_task(task_id, name, nice)
        return task_id

    def set_policy(self, policy: SchedulingPolicy) -> None:
        del policy
        self._policy = SchedulingPolicy.CFS

    def policy(self) -> SchedulingPolicy:
        return self._policy

    def current_task(self) -> TaskControlBlock | None:
        return self._current_task

    @classmethod
    def instance(cls) -> Scheduler | None:
        return cls._instance

    def current_task_id(self) -> int:
        return self._current_task.task_id if self._current_task else -1

    @staticmethod
    def _weight_from_nice(nice: int) -> int:
        return NICE_WEIGHTS[min(39, max(0, nice + 20))]

    def _insert_ready_task(self, task: TaskControlBlock | None) -> None:
        if task is None or task.status is not TaskStatus.READY:
            return
        if task.task_id not in self._ready:
            self._ready[task.task_id] = task
            self._ready_run_ns_sum += task.total_run_ns

    def _remove_ready_task(self, task: TaskControlBlock | None) -> None:
        if task is not None and self._ready.pop(task.task_id, None) is not None:
            self._ready_run_ns_sum -= task.total_run_ns

    def _select_next_task(self) -> TaskControlBlock | None:
        return min(
            self._ready.values(),
            key=lambda task: (task.vruntime_ns, task.task_id),
            default=None,
        )

    def run(self) -> None:
        self._scheduler_greenlet = getcurrent()
        while True:
            task = self._select_next_task()
            if task is None:
                break
            self._current_task = task
            self._remove_ready_task(task)
            task.status = TaskStatus.RUNNING
            task.slice_start_ns = time.perf_counter_ns()
            if task.context is None:
                task.context = greenlet(
                    lambda current=task: self._run_task(current),
                    parent=self._scheduler_greenlet,
                )
            task.context.switch()
            if task.status is TaskStatus.FINISHED:
                self._current_task = None

    def _run_task(self, task: TaskControlBlock) -> None:
        task.body()
        self._handle_task_exit()

    def _switch_to_scheduler(self) -> None:
        if self._scheduler_greenlet is None:
            raise RuntimeError("scheduler is not running")
        self._scheduler_greenlet.switch()

    def block_current_task(self) -> None:
        task = self._current_task
        if task is None:
            return
        self._update_task_runtime(task, time.perf_counter_ns() - task.slice_start_ns)
        task.status = TaskStatus.BLOCKED
        self._current_task = None
        self._switch_to_scheduler()

    def wake_task(self, task_id: int) -> None:
        for task in self._tasks:
            if task.task_id == task_id:
                if task.status is TaskStatus.BLOCKED:
                    task.status = TaskStatus.READY
                    self._insert_ready_task(task)
                return

    def yield_task(self) -> None:
        task = self._current_task
        if task is None:
            return
        self._update_task_runtime(task, time.perf_counter_ns() - task.slice_start_ns)
        task.yield_count += 1
        self._telemetry.record_task_yield(task.task_id)
        task.status = TaskStatus.READY
        self._insert_ready_task(task)
        self._switch_to_scheduler()

    def yield_(self) -> None:
        """Yield execution to the scheduler (Python-safe spelling)."""
        self.yield_task()

    def _update_task_runtime(self, task: TaskControlBlock, delta_ns: int) -> None:
        effective_weight = float(task.weight)
        if self._resource_manager is not None:
            runtime_share = 1.0
            if self._ready:
                average = self._ready_run_ns_sum / len(self._ready)
                if average > 0.0:
                    runtime_share = task.total_run_ns / average
            reasons: list[str] = []
            effective_weight = self._resource_manager.compute_adjusted_weight(
                task.task_id,
                float(task.weight),
                task.allocation_bytes,
                task.allocation_ops,
                runtime_share,
                task.last_run_ns,
                reasons,
            )
            throttled_now = effective_weight < task.weight
            if throttled_now != task.throttled:
                if throttled_now:
                    action = (
                        f"Throttled task {task.task_id} ({task.name})\n"
                        f"  Reason : {', '.join(reasons)}\n"
                        f"  Action : Weight reduced ({task.weight} -> "
                        f"{effective_weight:g})"
                    )
                else:
                    action = (
                        f"Recovered task {task.task_id} ({task.name})\n"
                        f"  Action : Weight restored ({effective_weight:g} -> "
                        f"{task.weight})"
                    )
                self._telemetry.record_policy_action(action)
                task.throttled = throttled_now

        effective_weight = max(1.0, effective_weight)
        task.total_run_ns += delta_ns
        task.last_run_ns = delta_ns
        task.vruntime_ns += int((delta_ns * 1024) / effective_weight)
        self._telemetry.record_task_run(task.task_id, delta_ns, int(effective_weight))

    def _handle_task_exit(self) -> None:
        task = self._current_task
        if task is None:
            return
        self._update_task_runtime(task, time.perf_counter_ns() - task.slice_start_ns)
        task.status = TaskStatus.FINISHED
        self._telemetry.record_task_finish(task.task_id)
        self._current_task = None

    def record_allocation(self, bytes_allocated: int) -> None:
        task = self._current_task
        if task is not None:
            task.allocation_bytes += bytes_allocated
            task.allocation_ops += 1
            self._telemetry.record_allocation(task.task_id, bytes_allocated)

    def record_free(self, bytes_freed: int) -> None:
        task = self._current_task
        if task is not None:
            task.free_ops += 1
            self._telemetry.record_free(task.task_id, bytes_freed)

    def telemetry(self) -> Telemetry:
        return self._telemetry
