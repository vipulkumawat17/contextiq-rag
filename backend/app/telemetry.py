"""Measure how long each step takes (latency), in milliseconds.

Usage:
    t = Timer()
    with t.stage("embed_ms"):
        ...do the work...
    print(t.stages)      # {"embed_ms": 412.3}
    print(t.total_ms())  # time since Timer() was created

Why per stage? "The answer took 3 seconds" doesn't tell you what to fix.
"embed 300 ms, search 150 ms, rerank 400 ms, LLM 2100 ms" does.
"""
import time
from contextlib import contextmanager


class Timer:
    def __init__(self):
        self.stages: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:  # recorded even if the step raises an error
            self.stages[name] = round((time.perf_counter() - t) * 1000, 1)

    def total_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 1)