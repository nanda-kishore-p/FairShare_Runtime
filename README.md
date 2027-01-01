# FairRuntime (Python)

This is a Python port of the C++ FairRuntime project. The original C++ source
tree remains unchanged in `FairRuntime-main/FairRuntime-main`.

## Features

- CFS-inspired cooperative scheduling with nice-value weights and virtual
  runtime accounting.
- Stackful task switching, blocking and waking through `greenlet`.
- Per-task, mmap-backed arenas with aligned allocations, free-list splitting,
  bidirectional chunk-local coalescing, large allocations, reallocation and
  per-task memory statistics.
- Adaptive resource throttling, cooperative mutexes/semaphores and a telemetry
  dashboard with Jain's Fairness Index.
- The same four named workloads and policy limits as the original entry point.

## Run

Requires Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
python -m os_myproject.main
python -m unittest discover -s os_myproject/tests
```

The allocator returns `Allocation` handles instead of raw pointers. They
support byte indexing, `read()` and `write()` while retaining allocator
ownership and lifetime checks. Scheduler tasks are ordinary callables and
yield with `Scheduler.yield_task()`; stackful switching preserves normal
function call stacks just as the original `ucontext` implementation does.
