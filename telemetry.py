"""Per-task runtime telemetry and dashboard rendering."""

from dataclasses import dataclass

from .allocator import TaskMemoryStats
from .policy import SchedulingPolicy
from .resource_manager import ResourceManager


@dataclass
class TaskTelemetry:
    task_id: int = -1
    name: str = ""
    total_run_ns: int = 0
    vruntime_ns: int = 0
    allocation_bytes: int = 0
    allocation_ops: int = 0
    free_ops: int = 0
    peak_memory_bytes: int = 0
    yield_count: int = 0
    nice: int = 0


class Telemetry:
    def __init__(self) -> None:
        self._tasks: dict[int, TaskTelemetry] = {}
        self._policy_actions: list[str] = []

    def register_task(self, task_id: int, name: str, nice: int) -> None:
        self._tasks[task_id] = TaskTelemetry(task_id=task_id, name=name, nice=nice)

    def record_task_run(self, task_id: int, delta_ns: int, weight: int) -> None:
        task = self._tasks.get(task_id)
        if task is None:
            return
        task.total_run_ns += delta_ns
        task.vruntime_ns += (delta_ns * 1024) // max(1, weight)

    def record_task_yield(self, task_id: int) -> None:
        task = self._tasks.get(task_id)
        if task is not None:
            task.yield_count += 1

    def record_allocation(self, task_id: int, bytes_allocated: int) -> None:
        task = self._tasks.get(task_id)
        if task is None:
            return
        task.allocation_bytes += bytes_allocated
        task.allocation_ops += 1
        task.peak_memory_bytes = max(task.peak_memory_bytes, task.allocation_bytes)

    def record_free(self, task_id: int, bytes_freed: int) -> None:
        del bytes_freed
        task = self._tasks.get(task_id)
        if task is not None:
            task.free_ops += 1

    def record_task_finish(self, task_id: int) -> None:
        del task_id

    def record_policy_action(self, action: str) -> None:
        self._policy_actions.append(action)
        if len(self._policy_actions) > 32:
            del self._policy_actions[0]

    def compute_fairness(self) -> float:
        if not self._tasks:
            return 1.0
        run_times = [float(task.total_run_ns) for task in self._tasks.values()]
        total = sum(run_times)
        sum_squares = sum(value * value for value in run_times)
        if sum_squares == 0.0:
            return 1.0
        return total * total / (len(run_times) * sum_squares)

    def snapshot_task_telemetry(self) -> list[TaskTelemetry]:
        return [self._tasks[key] for key in sorted(self._tasks)]

    def recent_policy_actions(self) -> list[str]:
        return self._policy_actions.copy()

    def print_dashboard(
        self,
        policy: SchedulingPolicy,
        task_snapshots: list[TaskTelemetry],
        arena_snapshots: list[TaskMemoryStats],
        resource_manager: ResourceManager,
    ) -> None:
        del policy
        config = resource_manager.config
        print("\n========================================================")
        print("             RESOURCE-AWARE RUNTIME DASHBOARD           ")
        print("========================================================\n")
        print("## SCHEDULER STATISTICS")
        print("--------------------------------------------------------")
        print("  Scheduling Policy    : CFS")
        print("  Scheduler Mode       : Virtual Runtime Scheduling")
        print(f"  Latency Target       : {config.latency_target_ns} ns")
        print(f"  Jain's Fairness Index: {self.compute_fairness():.6f}")
        print("--------------------------------------------------------")
        print(
            f"{'ID':<6}{'Task Name':<18}{'Run (ms)':<14}"
            f"{'VRun (ms)':<12}{'Yields':<10}{'Nice':<10}"
        )
        print("--------------------------------------------------------")
        for task in task_snapshots:
            print(
                f"{task.task_id:<6}{task.name:<18}"
                f"{task.total_run_ns / 1_000_000:<14}"
                f"{task.vruntime_ns / 1_000_000:<12}"
                f"{task.yield_count:<10}{task.nice:<10}"
            )

        print("--------------------------------------------------------\n")
        print("## MEMORY SUBSYSTEM")
        print("--------------------------------------------------------")
        print(f"  Global Memory Limit  : {config.global_memory_limit} bytes")
        print(f"  Task Memory Limit    : {config.task_memory_limit} bytes")
        print("--------------------------------------------------------")
        print(
            f"{'Task':<6}{'Total Allocated':<18}{'Peak Live Memory':<18}"
            f"{'Current Live Memory':<20}{'Fragmentation':<14}"
        )
        print("--------------------------------------------------------")
        for stats in arena_snapshots:
            ratio = (
                max(0.0, 1.0 - stats.largest_free_block / stats.free_bytes)
                if stats.free_bytes > 0
                else 0.0
            )
            print(
                f"{stats.task_id:<6}{stats.total_allocated:<18}"
                f"{stats.peak_allocated:<18}{stats.live_bytes:<20}"
                f"{ratio * 100:.2f}%"
            )

        print("--------------------------------------------------------\n")
        print("## RESOURCE MANAGER ACTIONS")
        print("--------------------------------------------------------")
        if not self._policy_actions:
            print("  [System Status: Nominal. No throttling limits triggered.]")
        else:
            for action in self._policy_actions:
                print(action)
        print("========================================================")
