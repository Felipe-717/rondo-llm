"""Deterministic loop budgets indexed by successful optimizer steps."""


def validate_cycle(cycle, loops):
    if (not isinstance(cycle, (list, tuple)) or not cycle
            or any(type(k) is not int or not 1 <= k <= loops for k in cycle)
            or max(cycle) != loops or len(set(cycle)) < 2):
        raise ValueError("depth cycle needs distinct valid depths including the maximum")


def mixed_depths(step, accum_steps, loops, cycle=None):
    """Budget per microbatch, starting at step zero of the mixed phase.

    A custom cycle is consumed continuously. Rotate within each update so a
    given position in the data mixture does not always get the same budget.
    """
    if step < 0:
        return [1] * accum_steps
    if cycle is None:
        return [1 + (step + i) % loops for i in range(accum_steps)]
    offset = step * accum_steps
    return [cycle[(offset + (step + i) % accum_steps) % len(cycle)] for i in range(accum_steps)]
