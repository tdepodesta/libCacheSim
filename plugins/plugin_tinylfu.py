"""
TinyLFU-style replacement for libCacheSim Python plugins.

Implements the frequency summary from:

  Gil Einziger, Roy Friedman, Ben Manes
  "TinyLFU: A Highly Efficient Cache Admission Policy"
  https://arxiv.org/abs/1512.00727

The paper couples a Count-Min Sketch (with periodic aging) to an admission
filter in front of another eviction policy (typically LRU). PluginCache runs
``evict`` then ``insert`` and does not invoke ``remove_hook`` on evictions, so
the paper's admit/drop decision cannot be applied exactly. This plugin keeps
the same sketch maintenance as TinyLFU and evicts the in-cache object with the
minimum estimated frequency, breaking ties by LRU order (oldest among minima).
"""

from __future__ import annotations

from collections import OrderedDict

from libcachesim import CommonCacheParams, Request

# Count-Min depth used in many TinyLFU implementations (paper allows a small d).
_SKETCH_DEPTH = 4
# Multipliers for row-wise independent indices (deterministic, stable across runs).
_SKETCH_MUL = (
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xC2B2AE3D27D4EB4F,
)


class _CountMinSketch:
    """Count-Min Sketch with periodic halving (aging), TinyLFU-style."""

    __slots__ = ("width", "depth", "table", "accesses_since_decay", "decay_interval")

    def __init__(self, width: int, depth: int = _SKETCH_DEPTH) -> None:
        self.width = width
        self.depth = depth
        self.table = [[0] * width for _ in range(depth)]
        self.accesses_since_decay = 0
        self.decay_interval = max(32 * width, 1024)

    def _indices(self, obj_id: int) -> list[int]:
        w = self.width
        return [((obj_id + 1) * _SKETCH_MUL[r]) % w for r in range(self.depth)]

    def estimate(self, obj_id: int) -> int:
        return min(self.table[r][i] for r, i in enumerate(self._indices(obj_id)))

    def increment(self, obj_id: int) -> None:
        for r, i in enumerate(self._indices(obj_id)):
            v = self.table[r][i] + 1
            self.table[r][i] = v if v < 2_147_483_647 else 2_147_483_647
        self.accesses_since_decay += 1
        if self.accesses_since_decay >= self.decay_interval:
            self.accesses_since_decay = 0
            self._decay()

    def _decay(self) -> None:
        for r in range(self.depth):
            row = self.table[r]
            for j in range(self.width):
                row[j] = row[j] >> 1


class TinyLFUCache:
    """
    Sketch-backed policy: evict minimum estimated frequency; ties -> LRU.
    """

    __slots__ = ("cache_size", "sketch", "lru")

    def __init__(self, cache_size: int, sketch_width: int | None = None) -> None:
        self.cache_size = cache_size
        width = sketch_width if sketch_width is not None else max(256, min(8192, cache_size // 64))
        width = max(8, width)
        self.sketch = _CountMinSketch(width)
        self.lru: OrderedDict[int, None] = OrderedDict()

    def on_hit(self, req: Request) -> None:
        self.sketch.increment(req.obj_id)
        self.lru.move_to_end(req.obj_id)

    def on_miss(self, req: Request) -> None:
        self.sketch.increment(req.obj_id)
        if req.obj_size <= self.cache_size:
            self.lru[req.obj_id] = None
            self.lru.move_to_end(req.obj_id)

    def pick_victim(self) -> int:
        if not self.lru:
            return 0
        best_f = None
        victim: int | None = None
        for oid in self.lru:
            f = self.sketch.estimate(oid)
            if best_f is None or f < best_f:
                best_f = f
                victim = oid
        assert victim is not None
        del self.lru[victim]
        return victim

    def on_remove(self, obj_id: int) -> None:
        self.lru.pop(obj_id, None)


def init_hook(common_cache_params: CommonCacheParams) -> TinyLFUCache:
    return TinyLFUCache(common_cache_params.cache_size)


def hit_hook(data: TinyLFUCache, req: Request) -> None:
    data.on_hit(req)


def miss_hook(data: TinyLFUCache, req: Request) -> None:
    data.on_miss(req)


def eviction_hook(data: TinyLFUCache, req: Request) -> int:
    return data.pick_victim()


def remove_hook(data: TinyLFUCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def free_hook(data: TinyLFUCache) -> None:
    data.lru.clear()


if __name__ == "__main__":
    from pathlib import Path

    from libcachesim import PluginCache, TraceReader, TraceType

    here = Path(__file__).resolve().parent
    trace = here.parent / "data" / "cloudPhysicsIO.vscsi"
    if not trace.is_file():
        raise SystemExit(f"trace not found: {trace}")

    cache = PluginCache(
        cache_size=1024 * 1024,
        cache_init_hook=init_hook,
        cache_hit_hook=hit_hook,
        cache_miss_hook=miss_hook,
        cache_eviction_hook=eviction_hook,
        cache_remove_hook=remove_hook,
        cache_free_hook=free_hook,
        cache_name="tinylfu",
    )
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)
    req_miss_ratio, byte_miss_ratio = cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
