"""Optional progress-bar support.

``tqdm`` is not a hard dependency of qkit. When it is installed, ``tqdm`` below is the
real thing; otherwise it is a silent stand-in with the same minimal interface
(iteration, ``update``, ``close``, context-manager use), so callers can request a
progress bar unconditionally and simply get none if tqdm is missing.
"""

try:
    from tqdm import tqdm
except ImportError:

    class tqdm:  # noqa: N801 - mirrors the tqdm class name
        """No-op replacement for ``tqdm.tqdm``."""

        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, n=1):
            pass

        def close(self):
            pass
