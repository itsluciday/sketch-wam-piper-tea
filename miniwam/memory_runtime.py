"""Which frame a content-memory checkpoint uses as its memory at inference (explicit_geometry.memory).

The rule of deploy/robotwin_runtime.py (_memory_features), shared with the LIBERO evaluation loop
(scripts/eval/eval_libero_miniwam.py): the memory is written at the first policy call of an episode and replaced
every `refresh` calls (0 = never) by the frame of that call. A replacement takes effect from the next call on, so
except at the first call the memory is always an earlier frame than the one the current edges come from: with
refresh 1 it is one replan interval old.
"""


def advance_memory(stored, calls: int, refresh: int, current):
    """One policy call. `stored`: the memory kept so far (None at the start of an episode); `calls`: policy calls
    made so far in the episode; `current`: zero-argument callable returning what to store for this call's frame.

    Returns (memory to use in this call, memory to keep, calls + 1)."""
    if refresh < 0:
        raise ValueError("The memory refresh interval must be >= 0.")
    used = stored
    if stored is None or (refresh > 0 and calls % refresh == 0):
        stored = current()
        if used is None:
            used = stored
    return used, stored, calls + 1
