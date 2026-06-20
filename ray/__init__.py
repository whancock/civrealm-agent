"""
Minimal ray stub — lets civrealm's parallel/a3c envs import cleanly on
Python 3.14 where the real ray package has no wheel.

Only @ray.remote (used as a class decorator at import time) needs to work.
ray.get / ray.wait are only called at runtime inside ParallelTensorEnv /
FreecivParallelEnv, which we never instantiate.
"""


def remote(cls_or_func=None, **_kwargs):
    """Passthrough decorator — no distributed execution."""
    if cls_or_func is not None:
        return cls_or_func
    # Called with keyword arguments: @ray.remote(num_cpus=2) — return decorator
    def decorator(f):
        return f
    return decorator


def get(futures, *_args, **_kwargs):
    raise RuntimeError(
        "ray.get() called on stub: install ray to use parallel envs"
    )


def wait(futures, *_args, **_kwargs):
    raise RuntimeError(
        "ray.wait() called on stub: install ray to use parallel envs"
    )


def init(*_args, **_kwargs):
    pass


def shutdown(*_args, **_kwargs):
    pass
