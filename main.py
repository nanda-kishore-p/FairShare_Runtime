"""Run the original FairRuntime allocation workload."""

from __future__ import annotations

import random
import time

from .allocator import RuntimeAllocator
from .policy import SchedulingPolicy
from .resource_manager import PolicyConfig, ResourceManager
from .scheduler import Scheduler


def allocation_workload(iterations: int, allocation_range: int, task_id: int) -> None:
    scheduler = Scheduler.instance()
    if scheduler is None:
        raise RuntimeError("allocation workload requires an active scheduler")
    allocator = RuntimeAllocator.instance()
    rng = random.Random(1234 + task_id)
    live_blocks = []

    for iteration in range(iterations):
        size = rng.randint(32, allocation_range)
        allocation = allocator.allocate(size, scheduler.current_task_id())
        if allocation is not None:
            scheduler.record_allocation(size)
            live_blocks.append(allocation)

        if iteration % 4 == 0 and live_blocks:
            index = rng.randrange(len(live_blocks))
            old_allocation = live_blocks[index]
            live_blocks[index] = live_blocks[-1]
            live_blocks.pop()
            allocator.deallocate(old_allocation)
            scheduler.record_free(size)

        if iteration % 7 == 0:
            scheduler.yield_task()

    for allocation in live_blocks:
        allocator.deallocate(allocation)


def main() -> int:
    allocator = RuntimeAllocator.instance()
    config = PolicyConfig(
        global_memory_limit=192 * 1024 * 1024,
        task_memory_limit=48 * 1024 * 1024,
        latency_target_ns=8 * 1000 * 1000,
        fairness_threshold=0.20,
        allocation_rate_limit=2 * 1024 * 1024,
    )
    resource_manager = ResourceManager(config)
    scheduler = Scheduler(SchedulingPolicy.CFS, resource_manager)

    scheduler.create_task(
        "batch-1", lambda: allocation_workload(240, 8192, 1), nice=5
    )
    scheduler.create_task(
        "batch-2", lambda: allocation_workload(240, 8192, 2), nice=10
    )
    scheduler.create_task(
        "interactive", lambda: allocation_workload(180, 2048, 3), nice=-5
    )
    scheduler.create_task(
        "background", lambda: allocation_workload(260, 16384, 4), nice=15
    )

    start = time.perf_counter_ns()
    scheduler.run()
    runtime_ms = (time.perf_counter_ns() - start) // 1_000_000

    telemetry = scheduler.telemetry()
    telemetry.print_dashboard(
        scheduler.policy(),
        telemetry.snapshot_task_telemetry(),
        allocator.snapshot_task_stats(),
        resource_manager,
    )
    print(f"\nTotal scheduler runtime: {runtime_ms} ms")
    print(f"Memory bytes from OS: {allocator.total_bytes_from_os()}")
    print(
        f"mmap calls: {allocator.total_mmap_calls()}, "
        f"munmap: {allocator.total_munmap_calls()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
