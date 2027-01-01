import unittest

from os_myproject.allocator import RuntimeAllocator
from os_myproject.policy import SchedulingPolicy
from os_myproject.scheduler import Scheduler
from os_myproject.sync import Mutex, Semaphore


class AllocatorTests(unittest.TestCase):
    def test_coalesces_freed_neighbors_and_preserves_reallocated_data(self) -> None:
        allocator = RuntimeAllocator()
        first = allocator.allocate(100, 7)
        second = allocator.allocate(100, 7)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        first.write(b"runtime")

        allocator.deallocate(first)
        allocator.deallocate(second)
        stats = allocator.get_task_stats(7)
        self.assertEqual(stats.active_allocations, 0)
        self.assertEqual(stats.free_bytes, allocator.CHUNK_SIZE - allocator.HEADER_SIZE)
        self.assertEqual(stats.largest_free_block, stats.free_bytes)

        large = allocator.allocate(allocator.LARGE_THRESHOLD + 1, 7)
        self.assertIsNotNone(large)
        large.write(b"runtime")
        replacement = allocator.reallocate(
            large, allocator.LARGE_THRESHOLD + 128, 7
        )
        self.assertIsNotNone(replacement)
        self.assertEqual(replacement.read(0, 7), b"runtime")
        allocator.deallocate(replacement)


class SchedulerTests(unittest.TestCase):
    def test_mutex_and_semaphore_block_and_wake_tasks(self) -> None:
        scheduler = Scheduler(SchedulingPolicy.CFS)
        mutex = Mutex()
        semaphore = Semaphore()
        events: list[str] = []

        def mutex_owner() -> None:
            mutex.lock()
            events.append("owner-locked")
            scheduler.yield_task()
            mutex.unlock()

        def mutex_waiter() -> None:
            mutex.lock()
            events.append("waiter-locked")
            mutex.unlock()

        scheduler.create_task("owner", mutex_owner)
        scheduler.create_task("waiter", mutex_waiter)
        scheduler.run()
        self.assertEqual(events, ["owner-locked", "waiter-locked"])

        scheduler = Scheduler(SchedulingPolicy.CFS)
        events.clear()

        def consumer() -> None:
            events.append("consumer-waiting")
            semaphore.wait()
            events.append("consumer-resumed")

        def producer() -> None:
            semaphore.signal()
            events.append("producer-signaled")

        scheduler.create_task("consumer", consumer)
        scheduler.create_task("producer", producer)
        scheduler.run()
        self.assertEqual(
            events,
            ["consumer-waiting", "producer-signaled", "consumer-resumed"],
        )


if __name__ == "__main__":
    unittest.main()
