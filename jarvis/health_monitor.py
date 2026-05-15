from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import mean
from typing import Any

from .execution_graph import ExecutionGraph

logger = logging.getLogger(__name__)


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))


@dataclass(slots=True)
class RuntimeHealthMonitor:
    """Scores runtime health from bounded local counters."""

    target_graph_nodes: int = 6

    def evaluate(
        self,
        *,
        memory: Any | None = None,
        state: dict[str, Any] | None = None,
        graph: ExecutionGraph | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = state or {}
        policy = policy or {}
        metrics = {
            "planning_latency": self._planning_latency(memory, state),
            "memory_growth": self._memory_growth(state),
            "verification_failures": self._verification_failures(state),
            "execution_instability": self._execution_instability(state),
            "policy_conflicts": self._policy_conflicts(policy),
            "graph_complexity": self._graph_complexity(graph, policy),
            "token_usage": self._token_usage(state),
        }
        penalty = (
            0.13 * metrics["planning_latency"]
            + 0.1 * metrics["memory_growth"]
            + 0.2 * metrics["verification_failures"]
            + 0.2 * metrics["execution_instability"]
            + 0.12 * metrics["policy_conflicts"]
            + 0.15 * metrics["graph_complexity"]
            + 0.1 * metrics["token_usage"]
        )
        runtime_health = round(clamp(1.0 - penalty), 4)
        controls = self._controls(runtime_health, metrics)
        report = {
            "runtime_health": runtime_health,
            "metrics": {key: round(value, 4) for key, value in metrics.items()},
            "controls": controls,
        }
        logger.info("Runtime health evaluated", extra={"event": "health.runtime", "health": report})
        return report

    @staticmethod
    def _planning_latency(memory: Any | None, state: dict[str, Any]) -> float:
        values: list[float] = []
        costs = state.get("costs") or {}
        for bucket in ("execution_latency",):
            for item in (costs.get(bucket) or {}).values():
                if isinstance(item, dict):
                    values.append(float(item.get("average", 0.0) or 0.0))
        if not values and memory is not None and hasattr(memory, "cost_metrics"):
            try:
                metrics = memory.cost_metrics()
            except Exception:
                metrics = {}
            for key, item in metrics.items():
                if key.startswith("tool_latency:"):
                    values.append(float(item.get("average_value", 0.0) or 0.0))
        if not values:
            return 0.0
        return clamp((mean(values) - 1500.0) / 4500.0)

    @staticmethod
    def _memory_growth(state: dict[str, Any]) -> float:
        events = len(state.get("runtime_events") or [])
        history = len(state.get("history") or [])
        outputs = len((state.get("artifacts") or {}).get("outputs") or [])
        return clamp((events + history + outputs) / 90.0)

    @staticmethod
    def _verification_failures(state: dict[str, Any]) -> float:
        results = state.get("results") or []
        if not results:
            return 0.0
        failures = sum(1 for item in results if not item.get("verified", item.get("ok", False)))
        return clamp(failures / max(1, len(results)))

    @staticmethod
    def _execution_instability(state: dict[str, Any]) -> float:
        errors = len(state.get("errors") or [])
        results = len(state.get("results") or [])
        replans = int((state.get("replanning") or {}).get("attempts", 0) or 0)
        return clamp((errors + replans * 0.75) / max(1, results + replans + 1))

    @staticmethod
    def _policy_conflicts(policy: dict[str, Any]) -> float:
        preferred = set(policy.get("preferred_tools") or [])
        deprioritized = set(policy.get("deprioritized_tools") or [])
        union = preferred | deprioritized
        return clamp(len(preferred & deprioritized) / max(1, len(union)))

    def _graph_complexity(self, graph: ExecutionGraph | None, policy: dict[str, Any]) -> float:
        if graph is None:
            return 0.0
        max_nodes = int(policy.get("max_graph_nodes", self.target_graph_nodes) or self.target_graph_nodes)
        complexity = len(graph.nodes) + (len(graph.edges) * 0.5)
        return clamp((complexity - max_nodes) / max(1.0, max_nodes * 2.0))

    @staticmethod
    def _token_usage(state: dict[str, Any]) -> float:
        calls = 0.0
        for item in ((state.get("costs") or {}).get("llm_calls") or {}).values():
            if isinstance(item, dict):
                calls += float(item.get("count", 0.0) or 0.0)
        context_size = len(str(state.get("compressed_context") or ""))
        return clamp((calls / 12.0) + (context_size / 12000.0))

    @staticmethod
    def _controls(runtime_health: float, metrics: dict[str, float]) -> dict[str, Any]:
        controls = {
            "reduce_planning_depth": runtime_health < 0.72 or metrics.get("graph_complexity", 0.0) > 0.45,
            "disable_risky_adaptation": runtime_health < 0.68,
            "increase_deterministic_fallback": runtime_health < 0.78 or metrics.get("verification_failures", 0.0) > 0.25,
            "stabilization_recommended": runtime_health < 0.58,
        }
        return controls
