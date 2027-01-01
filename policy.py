"""Shared policy and task-state definitions."""

from enum import Enum, auto


class SchedulingPolicy(Enum):
    CFS = auto()


class TaskStatus(Enum):
    READY = auto()
    RUNNING = auto()
    BLOCKED = auto()
    FINISHED = auto()
