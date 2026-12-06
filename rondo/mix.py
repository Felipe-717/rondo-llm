"""Deterministic token-target mixing for document-bounded samples."""

from dataclasses import dataclass, field
from typing import Iterable, Iterator


PRIMARY = "primary"
SECONDARY = "secondary"
SOURCES = (PRIMARY, SECONDARY)


DEFAULT_WEIGHTS = {PRIMARY: 95, SECONDARY: 5}


@dataclass
class MixState:
    """Serializable progress for one token-target mix (default 95:5).

    ``weights`` are positive integers giving the target token ratio; the
    default ``{PRIMARY: 95, SECONDARY: 5}`` is the 95:5 mix.
    """

    cursors: dict[str, object] = field(default_factory=lambda: {source: None for source in SOURCES})
    selected: dict[str, int] = field(default_factory=lambda: {source: 0 for source in SOURCES})
    tokens: dict[str, int] = field(default_factory=lambda: {source: 0 for source in SOURCES})
    max_window_tokens: dict[str, int] = field(default_factory=lambda: {source: 0 for source in SOURCES})
    exhausted: dict[str, bool] = field(default_factory=lambda: {source: False for source in SOURCES})
    weights: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self):
        for name in ("cursors", "selected", "tokens", "max_window_tokens", "exhausted", "weights"):
            values = getattr(self, name)
            if not isinstance(values, dict) or set(values) != set(SOURCES):
                raise ValueError(f"{name} must have primary and secondary entries")
        for name in ("selected", "tokens", "max_window_tokens"):
            values = getattr(self, name)
            if any(type(value) is not int or value < 0 for value in values.values()):
                raise ValueError(f"{name} values must be non-negative integers")
        if any(type(value) is not int or value < 1 for value in self.weights.values()):
            raise ValueError("weights must be positive integers")
        if any(type(value) is not bool for value in self.exhausted.values()):
            raise ValueError("exhausted values must be booleans")

    def to_dict(self):
        """Return JSON-compatible progress suitable for a training checkpoint."""
        return {
            "cursors": dict(self.cursors),
            "selected": dict(self.selected),
            "tokens": dict(self.tokens),
            "max_window_tokens": dict(self.max_window_tokens),
            "exhausted": dict(self.exhausted),
            "weights": dict(self.weights),
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {
            "cursors", "selected", "tokens", "max_window_tokens", "exhausted", "weights"
        }:
            raise ValueError("invalid mix state")
        return cls(**value)

    def report(self):
        """Report achieved token shares and the variable-window error bound."""
        primary = self.tokens[PRIMARY]
        secondary = self.tokens[SECONDARY]
        total = primary + secondary
        w_primary, w_secondary = self.weights[PRIMARY], self.weights[SECONDARY]
        weight_total = w_primary + w_secondary
        # Both scaled by weight_total: |secondary - target share| and the largest single-window jump.
        error_scaled = abs(w_primary * secondary - w_secondary * primary)
        bound_scaled = max(
            w_secondary * self.max_window_tokens[PRIMARY],
            w_primary * self.max_window_tokens[SECONDARY],
        )
        return {
            "target_percent": {
                PRIMARY: 100 * w_primary / weight_total,
                SECONDARY: 100 * w_secondary / weight_total,
            },
            "weights": dict(self.weights),
            "selected": dict(self.selected),
            "tokens": dict(self.tokens),
            "actual_percent": None if not total else {
                PRIMARY: 100 * primary / total,
                SECONDARY: 100 * secondary / total,
            },
            "deviation_percentage_points": None if not total else error_scaled / (weight_total * total) * 100,
            "deviation_tokens": error_scaled / weight_total,
            "error_bound_tokens": bound_scaled / weight_total,
            "within_bound": error_scaled <= bound_scaled,
            "exhausted_sources": [source for source in SOURCES if self.exhausted[source]],
            "stop_reason": "source_exhausted" if any(self.exhausted.values()) else None,
        }


def _next_sample(iterator, expected_source, state):
    try:
        sample = next(iterator)
    except StopIteration:
        return None
    if not isinstance(sample, tuple) or len(sample) != 3:
        raise ValueError("samples must be (source, ids, cursor) tuples")
    source, ids, cursor = sample
    if source != expected_source:
        raise ValueError(f"expected a {expected_source} sample")
    if isinstance(ids, (str, bytes)) or not hasattr(ids, "__len__"):
        raise ValueError("sample ids must be a non-empty sequence of token IDs")
    size = len(ids)
    if size == 0 or any(type(token_id) is not int or token_id < 0 for token_id in ids):
        raise ValueError("sample ids must be a non-empty sequence of non-negative integers")
    state.max_window_tokens[source] = max(state.max_window_tokens[source], size)
    return sample


def mix_samples(primary: Iterable[tuple], secondary: Iterable[tuple], *, state: MixState) -> Iterator[tuple]:
    """Yield intact ``(source, ids, cursor)`` samples at a deterministic token target.

    The target ratio is ``state.weights`` (default 95:5). Inputs are separate
    source streams tagged ``primary`` and ``secondary``;
    ``ids`` should contain the tokens whose share is controlled (normally
    target IDs). Rebuild each stream from ``state.cursors[source]`` when
    resuming and pass the same state (or ``MixState.from_dict(state.to_dict())``).
    Cursors advance only for yielded samples, so a prefetched sample is replayed
    after a checkpoint. The mixer never joins windows and ends the mix as soon
    as either source is exhausted; the report records that stop reason.

    Selection uses weighted virtual token finish times. For variable-length
    windows, the absolute token-share error stays within
    ``max(w_secondary * primary_window_tokens, w_primary * secondary_window_tokens)
    / (w_primary + w_secondary)`` over windows observed by the mixer. The report
    exposes the achieved error and that bound.
    """
    if not isinstance(state, MixState):
        raise TypeError("state must be a MixState")
    if any(state.exhausted.values()):
        return

    primary_iter, secondary_iter = iter(primary), iter(secondary)
    pending = {PRIMARY: None, SECONDARY: None}
    iterators = {PRIMARY: primary_iter, SECONDARY: secondary_iter}

    while True:
        for source in SOURCES:
            if pending[source] is None:
                pending[source] = _next_sample(iterators[source], source, state)
                if pending[source] is None:
                    state.exhausted[source] = True
        if any(state.exhausted.values()):
            return

        primary_finish = state.weights[SECONDARY] * (state.tokens[PRIMARY] + len(pending[PRIMARY][1]))
        secondary_finish = state.weights[PRIMARY] * (state.tokens[SECONDARY] + len(pending[SECONDARY][1]))
        source = PRIMARY if primary_finish <= secondary_finish else SECONDARY
        sample = pending[source]
        ids = sample[1]
        state.cursors[source] = sample[2]
        state.selected[source] += 1
        state.tokens[source] += len(ids)
        pending[source] = None
        yield sample
