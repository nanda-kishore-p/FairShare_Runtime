"""Adaptive resource policy management."""

from dataclasses import dataclass, field


@dataclass
class PolicyConfig:
    global_memory_limit: int = 256 * 1024 * 1024
    task_memory_limit: int = 64 * 1024 * 1024
    latency_target_ns: int = 10 * 1000 * 1000
    fairness_threshold: float = 0.25
    allocation_rate_limit: int = 4 * 1024 * 1024


@dataclass
class ResourceManager:
    config: PolicyConfig
    _recent_actions: list[str] = field(default_factory=list, init=False)

    def compute_adjusted_weight(
        self,
        task_id: int,
        base_weight: float,
        task_live_bytes: int,
        task_allocations: int,
        runtime_share: float,
        last_slice_ns: int,
        reasons: list[str] | None = None,
    ) -> float:
        del task_id
        adjusted = base_weight

        if task_live_bytes > self.config.task_memory_limit:
            adjusted *= 0.65
            if reasons is not None:
                reasons.append("Live memory exceeded per-task limit")

        if task_allocations > self.config.allocation_rate_limit:
            adjusted *= 0.80
            if reasons is not None:
                reasons.append("Allocation rate exceeded threshold")

        if runtime_share > 1.0 + self.config.fairness_threshold:
            adjusted *= 0.75
            if reasons is not None:
                reasons.append("Runtime share exceeded fairness target")

        if last_slice_ns > self.config.latency_target_ns:
            adjusted *= 0.85
            if reasons is not None:
                reasons.append("Slice duration exceeded latency target")

        return max(1.0, adjusted)

    def observe(self, active_task_ids: list[int]) -> None:
        self._recent_actions.append(
            "Observed active tasks: " + ", ".join(map(str, active_task_ids))
        )
        if len(self._recent_actions) > 16:
            del self._recent_actions[0]

    def recent_actions(self) -> list[str]:
        return self._recent_actions.copy()
