"""Single-band sequential and Q-learning spectrum scanners."""

import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


class _ScannerMetrics:
    def __init__(self, num_bands: int = 16) -> None:
        self.num_bands = num_bands
        self.reset()

    def reset(self) -> None:
        self.last_scanned_band: Optional[int] = None
        self.hit_status = "MISS"
        self.total_intercepts = 0
        self.total_critical_threats = 0
        self._caught_critical_bursts: Set[str] = set()
        self._ticks_scanned = 0
        self._ticks_with_hits = 0

    def record_observation(
        self,
        tick: int,
        band: int,
        observed_pdws: Sequence[Dict[str, Any]],
        total_critical_threats: int,
    ) -> int:
        self.last_scanned_band = band
        self.total_critical_threats = total_critical_threats
        self._ticks_scanned += 1
        self.total_intercepts += len(observed_pdws)
        if observed_pdws:
            self._ticks_with_hits += 1

        critical_pdws = [pdw for pdw in observed_pdws if pdw["priority"] == 5]
        caught_before = self.critical_threats_caught
        for pdw in critical_pdws:
            burst_id = pdw.get("critical_burst_id")
            if burst_id is None:
                burst_id = f"{pdw['emitter_id']}:{tick}"
            self._caught_critical_bursts.add(str(burst_id))

        self.hit_status = (
            "HIT_CRITICAL" if critical_pdws else "HIT" if observed_pdws else "MISS"
        )
        return caught_before

    @property
    def critical_threats_caught(self) -> int:
        return len(self._caught_critical_bursts)

    @property
    def critical_miss_rate(self) -> float:
        if not self.total_critical_threats:
            return 0.0
        misses = max(0, self.total_critical_threats - self.critical_threats_caught)
        return round(misses / self.total_critical_threats * 100, 2)

    @property
    def overall_hit_rate(self) -> float:
        if not self._ticks_scanned:
            return 0.0
        return round(self._ticks_with_hits / self._ticks_scanned * 100, 2)

    def metrics(self) -> Dict[str, Any]:
        return {
            "last_scanned_band": self.last_scanned_band,
            "hit_status": self.hit_status,
            "total_intercepts": self.total_intercepts,
            "critical_threats_caught": self.critical_threats_caught,
            "total_critical_threats": self.total_critical_threats,
            "critical_miss_rate": self.critical_miss_rate,
            "overall_hit_rate": self.overall_hit_rate,
        }


class LinearSequentialScanner(_ScannerMetrics):
    """A blind scanner that visits one band per tick in ascending order."""

    def __init__(self, num_bands: int = 16) -> None:
        super().__init__(num_bands)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._next_band = 0

    def select_band(self) -> int:
        return self._next_band

    def observe(
        self,
        tick: int,
        observed_pdws: Sequence[Dict[str, Any]],
        total_critical_threats: int,
    ) -> Dict[str, Any]:
        band = self.select_band()
        self.record_observation(tick, band, observed_pdws, total_critical_threats)
        self._next_band = (band + 1) % self.num_bands
        return self.metrics()


class QLearningScanner(_ScannerMetrics):
    """Tabular Q-learning scanner with only selected-band signal observations."""

    def __init__(
        self,
        num_bands: int = 16,
        *,
        warmup_ticks: int = 0,
        decay_ticks: int = 200,
        seed: Optional[int] = None,
    ) -> None:
        self.warmup_ticks = max(0, warmup_ticks)
        self.decay_ticks = max(1, decay_ticks)
        self.seed = seed
        self._random = random.Random(seed)
        self.learning_rate = 0.25
        self.discount_factor = 0.85
        self.max_epsilon = 0.25
        self.min_epsilon = 0.05
        super().__init__(num_bands)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._random = random.Random(self.seed)
        self.q_table: Dict[Tuple[int, ...], List[float]] = {}
        self.staleness_tracker = [self.num_bands - 1] * self.num_bands
        self.threat_memory = False
        self._threat_memory_ttl = 0
        self._elapsed_ticks = 0
        self._selected_state: Optional[Tuple[int, ...]] = None
        self._selected_action: Optional[int] = None
        self.last_reward = 0.0
        self.epsilon = self.max_epsilon

    def _state(self) -> Tuple[int, ...]:
        return tuple(self.staleness_tracker) + (int(self.threat_memory),)

    def _epsilon_for_tick(self) -> float:
        elapsed = max(0, self._elapsed_ticks - self.warmup_ticks - 1)
        fraction = min(1.0, elapsed / self.decay_ticks)
        return self.max_epsilon - fraction * (self.max_epsilon - self.min_epsilon)

    def select_band(self) -> int:
        if self._selected_action is not None:
            raise RuntimeError("The previous Q-learning scan has not been observed")

        self._elapsed_ticks += 1
        self.epsilon = self._epsilon_for_tick()
        for band in range(self.num_bands):
            self.staleness_tracker[band] = min(15, self.staleness_tracker[band] + 1)

        state = self._state()
        values = self.q_table.setdefault(state, [0.0] * self.num_bands)
        if self._random.random() < self.epsilon:
            action = self._random.randrange(self.num_bands)
        else:
            best_value = max(values)
            best_actions = [
                band for band, value in enumerate(values) if value == best_value
            ]
            stalest = max(self.staleness_tracker[band] for band in best_actions)
            candidates = [
                band
                for band in best_actions
                if self.staleness_tracker[band] == stalest
            ]
            action = self._random.choice(candidates)

        self._selected_state = state
        self._selected_action = action
        return action

    def observe(
        self,
        tick: int,
        band: int,
        observed_pdws: Sequence[Dict[str, Any]],
        critical_threat_missed: bool,
        total_critical_threats: int,
    ) -> Dict[str, Any]:
        if self._selected_action is None or self._selected_state is None:
            raise RuntimeError("select_band() must be called before observe()")
        if band != self._selected_action:
            raise ValueError("Observed band does not match the selected band")

        caught_before = self.record_observation(
            tick, band, observed_pdws, total_critical_threats
        )
        critical_hits = any(pdw["priority"] == 5 for pdw in observed_pdws)
        reward = 0.0
        newly_caught = self.critical_threats_caught - caught_before
        reward += 10.0 * newly_caught
        reward += sum(
            2.0 * pdw["priority"]
            for pdw in observed_pdws
            if pdw["priority"] != 5
        )
        if not observed_pdws:
            reward -= 0.1
        if critical_threat_missed:
            reward -= 3.0

        if critical_hits:
            self.threat_memory = True
            self._threat_memory_ttl = 8
        elif self._threat_memory_ttl:
            self._threat_memory_ttl -= 1
            self.threat_memory = self._threat_memory_ttl > 0
        else:
            self.threat_memory = False

        self.staleness_tracker[band] = 0
        next_state = self._state()
        next_values = self.q_table.setdefault(next_state, [0.0] * self.num_bands)
        values = self.q_table[self._selected_state]
        old_value = values[band]
        values[band] = old_value + self.learning_rate * (
            reward + self.discount_factor * max(next_values) - old_value
        )
        self.last_reward = reward
        self._selected_state = None
        self._selected_action = None
        metrics = self.metrics()
        metrics.update(
            epsilon=round(self.epsilon, 4),
            reward=round(reward, 2),
            staleness_tracker=self.staleness_tracker.copy(),
            threat_memory=self.threat_memory,
            q_table_states=len(self.q_table),
        )
        return metrics
