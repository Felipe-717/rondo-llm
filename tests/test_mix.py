import json

import pytest

from rondo.mix import MixState, PRIMARY, SECONDARY, mix_samples


def samples(source, windows, cursor=None):
    start = 0 if cursor is None else cursor
    for index in range(start, len(windows)):
        yield source, windows[index], index + 1


def streams(primary, secondary, state):
    return (
        samples(PRIMARY, primary, state.cursors[PRIMARY]),
        samples(SECONDARY, secondary, state.cursors[SECONDARY]),
    )


def test_equal_length_windows_hit_95_5_and_stop_at_short_source():
    primary = [[index] for index in range(100)]
    secondary = [[1000 + index] for index in range(4)]
    state = MixState()

    mixed = list(mix_samples(*streams(primary, secondary, state), state=state))

    assert len(mixed) == 80
    assert sum(source == PRIMARY for source, _, _ in mixed) == 76
    assert sum(source == SECONDARY for source, _, _ in mixed) == 4
    assert state.cursors == {PRIMARY: 76, SECONDARY: 4}
    assert state.report()["actual_percent"] == {PRIMARY: 95.0, SECONDARY: 5.0}
    assert state.report()["exhausted_sources"] == [SECONDARY]
    assert state.report()["stop_reason"] == "source_exhausted"
    assert next(samples(PRIMARY, primary, state.cursors[PRIMARY])) == (PRIMARY, primary[76], 77)
    assert list(mix_samples(*streams(primary, secondary, state), state=state)) == []


def test_variable_windows_preserve_samples_and_report_bounded_token_error():
    primary = [[index] * size for index, size in enumerate((7, 2, 9, 3, 5, 1, 8, 4, 6, 2, 10, 3))]
    secondary = [[100 + index] * size for index, size in enumerate((2, 5, 1, 4, 3, 6, 2, 1))]
    original = {
        (source, tuple(ids), cursor)
        for source, windows in ((PRIMARY, primary), (SECONDARY, secondary))
        for source, ids, cursor in samples(source, windows)
    }
    state = MixState()
    mixed = []
    for sample in mix_samples(*streams(primary, secondary, state), state=state):
        mixed.append(sample)
        assert state.report()["within_bound"]

    assert all((source, tuple(ids), cursor) in original for source, ids, cursor in mixed)
    report = state.report()
    assert report["within_bound"]
    assert report["deviation_tokens"] <= report["error_bound_tokens"]
    assert report["actual_percent"] is not None
    assert report["deviation_percentage_points"] >= 0


def test_resume_restores_both_cursors_and_selection_counters():
    primary = [[index] * (index % 5 + 1) for index in range(80)]
    secondary = [[1000 + index] * (index % 3 + 1) for index in range(20)]
    complete_state = MixState()
    expected = list(mix_samples(*streams(primary, secondary, complete_state), state=complete_state))

    state = MixState()
    first_streams = streams(primary, secondary, state)
    iterator = mix_samples(*first_streams, state=state)
    prefix = [next(iterator) for _ in range(17)]
    saved = MixState.from_dict(json.loads(json.dumps(state.to_dict())))
    suffix = list(mix_samples(*streams(primary, secondary, saved), state=saved))

    assert prefix + suffix == expected
    assert saved.cursors == complete_state.cursors
    assert saved.selected == complete_state.selected
    assert saved.tokens == complete_state.tokens
    assert saved.report() == complete_state.report()


def test_exhausted_source_stops_instead_of_degrading_the_ratio():
    primary = [[index] for index in range(100)]
    secondary = [[999]]
    state = MixState()

    mixed = list(mix_samples(*streams(primary, secondary, state), state=state))

    assert len(mixed) == 20
    assert sum(source == SECONDARY for source, _, _ in mixed) == 1
    assert state.cursors[PRIMARY] == 19
    assert state.cursors[SECONDARY] == 1


def test_custom_weights_keep_target_ratio_and_window_bound():
    primary = [[index] * (index % 4 + 1) for index in range(400)]
    secondary = [[500 + index] * (index % 3 + 1) for index in range(60)]
    state = MixState(weights={PRIMARY: 80, SECONDARY: 20})

    for _ in mix_samples(*streams(primary, secondary, state), state=state):
        assert state.report()["within_bound"]

    report = state.report()
    assert report["weights"] == {PRIMARY: 80, SECONDARY: 20}
    assert report["target_percent"] == {PRIMARY: 80.0, SECONDARY: 20.0}
    assert report["exhausted_sources"] == [SECONDARY]
    assert report["deviation_tokens"] <= report["error_bound_tokens"]
    total = sum(report["tokens"].values())
    assert abs(report["actual_percent"][SECONDARY] - 20.0) <= 100 * report["error_bound_tokens"] / total


def test_default_weights_are_95_5():
    assert MixState().weights == {PRIMARY: 95, SECONDARY: 5}
    assert MixState().report()["target_percent"] == {PRIMARY: 95.0, SECONDARY: 5.0}


@pytest.mark.parametrize("weights", [
    {PRIMARY: 0, SECONDARY: 5},
    {PRIMARY: 95, SECONDARY: 2.5},
    {PRIMARY: True, SECONDARY: 5},
    {PRIMARY: 95},
])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        MixState(weights=weights)


def test_from_dict_requires_weights():
    value = MixState().to_dict()
    del value["weights"]

    with pytest.raises(ValueError, match="invalid mix state"):
        MixState.from_dict(value)
