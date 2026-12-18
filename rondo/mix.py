"""Deterministic token-target mixing for document-bounded samples."""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Iterator


PRIMARY = "primary"
SECONDARY = "secondary"
SOURCES = (PRIMARY, SECONDARY)


DEFAULT_WEIGHTS = {PRIMARY: 95, SECONDARY: 5}
_FIELDS = ("cursors", "selected", "tokens", "max_window_tokens", "exhausted", "weights")


@dataclass
class MixState:
    """Serializable progress for one token-target mix of two or more named sources.

    ``weights`` are positive integers giving the target token ratio, in source
    order (ties go to the earlier source). The default ``{PRIMARY: 95, SECONDARY: 5}``
    is the 95:5 mix. Other fields default to empty progress for those sources.
    """

    cursors: dict[str, object] = None
    selected: dict[str, int] = None
    tokens: dict[str, int] = None
    max_window_tokens: dict[str, int] = None
    exhausted: dict[str, bool] = None
    weights: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self):
        if not isinstance(self.weights, dict) or len(self.weights) < 2:
            raise ValueError("weights must name at least two sources")
        if any(type(value) is not int or value < 1 for value in self.weights.values()):
            raise ValueError("weights must be positive integers")
        defaults = {"cursors": None, "selected": 0, "tokens": 0, "max_window_tokens": 0, "exhausted": False}
        for name, default in defaults.items():
            if getattr(self, name) is None:
                setattr(self, name, {source: default for source in self.weights})
        for name in _FIELDS:
            values = getattr(self, name)
            if not isinstance(values, dict) or set(values) != set(self.weights):
                raise ValueError(f"{name} must have one entry per weighted source")
        for name in ("selected", "tokens", "max_window_tokens"):
            values = getattr(self, name)
            if any(type(value) is not int or value < 0 for value in values.values()):
                raise ValueError(f"{name} values must be non-negative integers")
        if any(type(value) is not bool for value in self.exhausted.values()):
            raise ValueError("exhausted values must be booleans")

    @property
    def sources(self):
        return tuple(self.weights)

    def to_dict(self):
        """Return JSON-compatible progress suitable for a training checkpoint."""
        return {name: dict(getattr(self, name)) for name in _FIELDS}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != set(_FIELDS):
            raise ValueError("invalid mix state")
        return cls(**value)

    def report(self):
        """Report achieved token shares and the variable-window error bound."""
        total = sum(self.tokens.values())
        weight_total = sum(self.weights.values())
        # Scaled by weight_total: the largest |tokens - target share| over sources, and its bound.
        error_scaled = max(abs(weight_total * self.tokens[s] - self.weights[s] * total) for s in self.sources)
        if len(self.weights) == 2:
            bound_scaled = max((weight_total - self.weights[s]) * self.max_window_tokens[s] for s in self.sources)
        else:
            # Every pick keeps all tokens/weight within D = max(window/weight) of each other,
            # so each source stays within weight * D tokens of its target share.
            spread = max(Fraction(self.max_window_tokens[s], self.weights[s]) for s in self.sources)
            bound_scaled = weight_total * max(self.weights.values()) * spread
        return {
            "target_percent": {s: 100 * self.weights[s] / weight_total for s in self.sources},
            "weights": dict(self.weights),
            "selected": dict(self.selected),
            "tokens": dict(self.tokens),
            "actual_percent": None if not total else {s: 100 * self.tokens[s] / total for s in self.sources},
            "deviation_percentage_points": None if not total else error_scaled / (weight_total * total) * 100,
            "deviation_tokens": error_scaled / weight_total,
            "error_bound_tokens": bound_scaled / weight_total,
            "within_bound": error_scaled <= bound_scaled,
            "exhausted_sources": [s for s in self.sources if self.exhausted[s]],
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


def mix_samples(primary, secondary: Iterable[tuple] = None, *, state: MixState) -> Iterator[tuple]:
    """Yield intact ``(source, ids, cursor)`` samples at a deterministic token target.

    Pass either two streams tagged ``primary`` and ``secondary`` (legacy form) or a
    single dict ``{source: stream}`` with one stream per weighted source. The target
    ratio is ``state.weights``; ``ids`` should contain the tokens whose share is
    controlled (normally target IDs). Rebuild each stream from ``state.cursors[source]``
    when resuming and pass the same state (or ``MixState.from_dict(state.to_dict())``).
    Cursors advance only for yielded samples, so a prefetched sample is replayed
    after a checkpoint. The mixer never joins windows and ends the mix as soon
    as any source is exhausted; the report records that stop reason.

    Selection picks the source with the earliest weighted virtual finish time
    ``(tokens + next window) / weight``. With two sources the absolute token-share
    error stays within ``max(w_secondary * primary_window_tokens,
    w_primary * secondary_window_tokens) / (w_primary + w_secondary)``; the report
    exposes the achieved error and that bound.
    """
    if not isinstance(state, MixState):
        raise TypeError("state must be a MixState")
    streams = primary if isinstance(primary, dict) else {PRIMARY: primary, SECONDARY: secondary}
    if set(streams) != set(state.sources):
        raise ValueError("streams must match the weighted sources")
    if any(state.exhausted.values()):
        return

    iterators = {source: iter(streams[source]) for source in state.sources}
    pending = {source: None for source in state.sources}

    while True:
        for source in state.sources:
            if pending[source] is None:
                pending[source] = _next_sample(iterators[source], source, state)
                if pending[source] is None:
                    state.exhausted[source] = True
        if any(state.exhausted.values()):
            return

        source = min(state.sources, key=lambda s: Fraction(state.tokens[s] + len(pending[s][1]), state.weights[s]))
        sample = pending[source]
        state.cursors[source] = sample[2]
        state.selected[source] += 1
        state.tokens[source] += len(sample[1])
        pending[source] = None
        yield sample
