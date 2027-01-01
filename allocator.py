"""Per-task arena allocator backed by anonymous memory maps."""

from __future__ import annotations

import mmap
import struct
import threading
from dataclasses import dataclass, field


@dataclass
class TaskMemoryStats:
    task_id: int = -1
    total_allocated: int = 0
    peak_allocated: int = 0
    active_allocations: int = 0
    allocation_count: int = 0
    free_count: int = 0
    live_bytes: int = 0
    chunk_count: int = 0
    free_bytes: int = 0
    largest_free_block: int = 0


@dataclass
class FragmentationStats:
    usable_bytes: int = 0
    free_bytes: int = 0
    largest_free_block: int = 0
    fragmentation_ratio: float = 0.0


@dataclass(eq=False)
class _Block:
    size: int
    free: bool
    large: bool
    owner_task: int
    mapping: mmap.mmap
    offset: int = 0
    chunk: _Chunk | None = None
    phys_prev: _Block | None = None


@dataclass
class _Chunk:
    mapping: mmap.mmap
    blocks: list[_Block] = field(default_factory=list)


@dataclass
class _Arena:
    task_id: int
    free_list: list[_Block] = field(default_factory=list)
    total_allocated: int = 0
    peak_allocated: int = 0
    live_bytes: int = 0
    allocation_count: int = 0
    free_count: int = 0
    chunks: list[_Chunk] = field(default_factory=list)
    free_bytes: int = 0
    largest_free_block: int = 0


class Allocation:
    """Handle for a block owned by :class:`RuntimeAllocator`."""

    def __init__(self, allocator: RuntimeAllocator, block: _Block):
        self._allocator = allocator
        self._block = block
        self._active = True

    @property
    def size(self) -> int:
        self._require_active()
        return self._block.size

    def read(self, offset: int = 0, size: int | None = None) -> bytes:
        self._require_active()
        length = self._block.size - offset if size is None else size
        self._check_range(offset, length)
        start = self._block.offset + RuntimeAllocator.HEADER_SIZE + offset
        return self._block.mapping[start : start + length]

    def write(self, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        self._require_active()
        payload = bytes(data)
        self._check_range(offset, len(payload))
        start = self._block.offset + RuntimeAllocator.HEADER_SIZE + offset
        self._block.mapping[start : start + len(payload)] = payload

    def _check_range(self, offset: int, length: int) -> None:
        if offset < 0 or length < 0 or offset + length > self._block.size:
            raise IndexError("allocation access is out of range")

    def _require_active(self) -> None:
        if not self._active:
            raise ValueError("allocation has been deallocated")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: int | slice) -> int | bytes:
        self._require_active()
        if isinstance(key, slice):
            start, stop, step = key.indices(self._block.size)
            if step == 1:
                return self.read(start, stop - start)
            return self.read()[key]
        index = key + self._block.size if key < 0 else key
        self._check_range(index, 1)
        return self.read(index, 1)[0]

    def __setitem__(self, key: int | slice, value: int | bytes | bytearray) -> None:
        self._require_active()
        if isinstance(key, slice):
            start, stop, step = key.indices(self._block.size)
            if step != 1:
                raise ValueError("extended slice assignment is not supported")
            data = bytes(value) if not isinstance(value, int) else bytes([value])
            if len(data) != stop - start:
                raise ValueError("slice assignment must preserve allocation size")
            self.write(data, start)
            return
        index = key + self._block.size if key < 0 else key
        if not isinstance(value, int) or not 0 <= value <= 255:
            raise ValueError("single-byte assignment requires an integer in [0, 255]")
        self.write(bytes([value]), index)


class RuntimeAllocator:
    """Thread-safe allocator with task-local free lists and chunk-local coalescing."""

    CHUNK_SIZE = 1024 * 1024
    LARGE_THRESHOLD = 1024 * 1024
    ALIGN = struct.calcsize("P") * 2
    HEADER_SIZE = 40 if struct.calcsize("P") == 8 else 24
    MIN_SPLIT_SIZE = HEADER_SIZE + ALIGN
    _instance: RuntimeAllocator | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._mutex = threading.RLock()
        self._arenas: dict[int, _Arena] = {}
        self._allocations: dict[int, Allocation] = {}
        self._total_mmap_calls = 0
        self._total_munmap_calls = 0
        self._total_bytes_from_os = 0
        self._total_large_allocs = 0

    @classmethod
    def instance(cls) -> RuntimeAllocator:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _align_up(self, size: int) -> int:
        return (size + self.ALIGN - 1) & ~(self.ALIGN - 1)

    def _ensure_arena(self, task_id: int) -> _Arena:
        arena = self._arenas.get(task_id)
        if arena is None:
            arena = self._arenas[task_id] = _Arena(task_id)
        return arena

    def _allocate_unlocked(self, size: int, task_id: int) -> Allocation | None:
        if size < 0:
            raise ValueError("allocation size cannot be negative")
        if size == 0:
            return None
        size = self._align_up(size)

        if size > self.LARGE_THRESHOLD:
            total = self.HEADER_SIZE + size
            try:
                mapping = mmap.mmap(-1, total)
            except (OSError, MemoryError):
                return None
            self._total_mmap_calls += 1
            self._total_bytes_from_os += total
            self._total_large_allocs += 1
            block = _Block(size, False, True, task_id, mapping)
            return self._register_allocation(block)

        arena = self._ensure_arena(task_id)
        arena.allocation_count += 1
        block = next((item for item in arena.free_list if item.size >= size), None)
        if block is None:
            block = self._mmap_chunk(arena)
            if block is None:
                return None
        self._remove_from_free_list(arena, block)

        self._split_block(arena, block, size)
        block.free = False
        arena.total_allocated += block.size
        arena.live_bytes += block.size
        arena.peak_allocated = max(arena.peak_allocated, arena.live_bytes)
        self._update_free_stats(arena)
        return self._register_allocation(block)

    def allocate(self, size: int, task_id: int) -> Allocation | None:
        with self._mutex:
            return self._allocate_unlocked(size, task_id)

    def _register_allocation(self, block: _Block) -> Allocation:
        allocation = Allocation(self, block)
        self._allocations[id(allocation)] = allocation
        return allocation

    def _mmap_chunk(self, arena: _Arena) -> _Block | None:
        try:
            mapping = mmap.mmap(-1, self.CHUNK_SIZE)
        except (OSError, MemoryError):
            return None
        self._total_mmap_calls += 1
        self._total_bytes_from_os += self.CHUNK_SIZE
        chunk = _Chunk(mapping)
        block = _Block(
            self.CHUNK_SIZE - self.HEADER_SIZE,
            True,
            False,
            arena.task_id,
            mapping,
            chunk=chunk,
        )
        chunk.blocks.append(block)
        arena.chunks.append(chunk)
        self._insert_into_free_list(arena, block)
        self._update_free_stats(arena)
        return block

    def _split_block(self, arena: _Arena, block: _Block, request_size: int) -> None:
        aligned = self._align_up(request_size)
        if block.size < aligned + self.MIN_SPLIT_SIZE:
            return
        chunk = block.chunk
        if chunk is None:
            return
        index = chunk.blocks.index(block)
        remainder_offset = block.offset + self.HEADER_SIZE + aligned
        remainder = _Block(
            block.size - aligned - self.HEADER_SIZE,
            True,
            False,
            block.owner_task,
            block.mapping,
            offset=remainder_offset,
            chunk=chunk,
            phys_prev=block,
        )
        if index + 1 < len(chunk.blocks):
            chunk.blocks[index + 1].phys_prev = remainder
        chunk.blocks.insert(index + 1, remainder)
        block.size = aligned
        self._insert_into_free_list(arena, remainder)

    @staticmethod
    def _remove_from_free_list(arena: _Arena, block: _Block) -> None:
        arena.free_list.remove(block)

    @staticmethod
    def _insert_into_free_list(arena: _Arena, block: _Block) -> None:
        block.free = True
        arena.free_list.insert(0, block)

    def _coalesce_free_segments(self, arena: _Arena, block: _Block) -> None:
        chunk = block.chunk
        if chunk is None:
            return
        index = chunk.blocks.index(block)
        if index + 1 < len(chunk.blocks):
            following = chunk.blocks[index + 1]
            if (
                following.free
                and not following.large
                and following.owner_task == block.owner_task
            ):
                self._remove_from_free_list(arena, following)
                self._remove_from_free_list(arena, block)
                block.size += self.HEADER_SIZE + following.size
                del chunk.blocks[index + 1]
                if index + 1 < len(chunk.blocks):
                    chunk.blocks[index + 1].phys_prev = block
                self._insert_into_free_list(arena, block)

        previous = block.phys_prev
        if (
            previous
            and previous.free
            and not previous.large
            and previous.owner_task == block.owner_task
        ):
            self._remove_from_free_list(arena, previous)
            self._remove_from_free_list(arena, block)
            previous.size += self.HEADER_SIZE + block.size
            previous_index = chunk.blocks.index(previous)
            del chunk.blocks[previous_index + 1]
            if previous_index + 1 < len(chunk.blocks):
                chunk.blocks[previous_index + 1].phys_prev = previous
            self._insert_into_free_list(arena, previous)

    @staticmethod
    def _update_free_stats(arena: _Arena) -> None:
        arena.free_bytes = sum(block.size for block in arena.free_list)
        arena.largest_free_block = max(
            (block.size for block in arena.free_list), default=0
        )

    def _deallocate_unlocked(self, allocation: Allocation | None) -> None:
        if allocation is None:
            return
        if (
            not isinstance(allocation, Allocation)
            or allocation._allocator is not self
            or not allocation._active
            or self._allocations.get(id(allocation)) is not allocation
        ):
            raise ValueError("invalid or already deallocated allocation")

        block = allocation._block
        del self._allocations[id(allocation)]
        allocation._active = False
        if block.large:
            block.mapping.close()
            self._total_munmap_calls += 1
            return

        arena = self._ensure_arena(block.owner_task)
        if block.free:
            raise AssertionError("double free detected")
        block.free = True
        arena.free_count += 1
        arena.live_bytes -= block.size
        self._insert_into_free_list(arena, block)
        self._coalesce_free_segments(arena, block)
        self._update_free_stats(arena)

    def deallocate(self, allocation: Allocation | None) -> None:
        with self._mutex:
            self._deallocate_unlocked(allocation)

    def reallocate(
        self, allocation: Allocation | None, size: int, task_id: int
    ) -> Allocation | None:
        if size < 0:
            raise ValueError("allocation size cannot be negative")
        with self._mutex:
            if allocation is None:
                return self._allocate_unlocked(size, task_id)
            if size == 0:
                self._deallocate_unlocked(allocation)
                return None
            if (
                not isinstance(allocation, Allocation)
                or allocation._allocator is not self
                or not allocation._active
                or self._allocations.get(id(allocation)) is not allocation
            ):
                raise ValueError("invalid or already deallocated allocation")

            block = allocation._block
            if not block.large and block.size >= size:
                if block.size >= size + self.MIN_SPLIT_SIZE:
                    arena = self._arenas[block.owner_task]
                    self._split_block(arena, block, size)
                return allocation

            replacement = self._allocate_unlocked(size, task_id)
            if replacement is None:
                return None
            replacement.write(allocation.read(0, min(block.size, size)))
            self._deallocate_unlocked(allocation)
            return replacement

    def _get_task_stats_unlocked(self, task_id: int) -> TaskMemoryStats:
        arena = self._arenas.get(task_id)
        if arena is None:
            return TaskMemoryStats()
        return TaskMemoryStats(
            task_id=arena.task_id,
            total_allocated=arena.total_allocated,
            peak_allocated=arena.peak_allocated,
            active_allocations=arena.allocation_count - arena.free_count,
            allocation_count=arena.allocation_count,
            free_count=arena.free_count,
            live_bytes=arena.live_bytes,
            chunk_count=len(arena.chunks),
            free_bytes=arena.free_bytes,
            largest_free_block=arena.largest_free_block,
        )

    def get_task_stats(self, task_id: int) -> TaskMemoryStats:
        with self._mutex:
            return self._get_task_stats_unlocked(task_id)

    def get_fragmentation(self, task_id: int) -> FragmentationStats:
        with self._mutex:
            arena = self._arenas.get(task_id)
            if arena is None:
                return FragmentationStats()
            result = FragmentationStats(
                usable_bytes=arena.total_allocated + arena.free_bytes,
                free_bytes=arena.free_bytes,
                largest_free_block=arena.largest_free_block,
            )
            if result.usable_bytes > 0 and result.free_bytes > 0:
                result.fragmentation_ratio = max(
                    0.0, 1.0 - result.largest_free_block / result.free_bytes
                )
            return result

    def snapshot_task_stats(self) -> list[TaskMemoryStats]:
        with self._mutex:
            return [
                self._get_task_stats_unlocked(task_id)
                for task_id in sorted(self._arenas)
            ]

    def total_bytes_from_os(self) -> int:
        return self._total_bytes_from_os

    def total_mmap_calls(self) -> int:
        return self._total_mmap_calls

    def total_munmap_calls(self) -> int:
        return self._total_munmap_calls

    def total_large_allocs(self) -> int:
        return self._total_large_allocs
