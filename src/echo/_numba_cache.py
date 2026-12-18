"""Enable accelerated-kernel disk caching on first Numba backend selection.

Python's module loader executes this module once, serializing concurrent
imports without a separate mutable activation queue or application lock.
"""

from echo._fast import cache_callbacks

for callback in cache_callbacks:
    callback()
