from __future__ import annotations
from collections import OrderedDict
from libcachesim import CommonCacheParams, Request

class CountMinSketch:
    __slots__ = ("width", "depth", "rows", "n_inc")

    def __init__(self, width: int = 256, depth: int = 4):
        self.width = width
        self.depth = depth
        self.rows = [[0] * width for _ in range(depth)]
        self.n_inc = 0

    def _index(self, x: int, row: int) -> int:
        # Deterministic mix (avoid relying on hash() salt across runs for tests)
        h = (x * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        h ^= (row + 1) * 0x85EBCA6B
        return h % self.width

    def increment(self, obj_id: int) -> None:
        self.n_inc += 1
        for r in range(self.depth):
            self.rows[r][self._index(obj_id, r)] += 1

    def estimated_frequency(self, obj_id: int) -> int:
        return min(self.rows[r][self._index(obj_id, r)] for r in range(self.depth))

    def reset(self) -> None:
        for r in range(self.depth):
            for c in range(self.width):
                self.rows[r][c] = 0
        self.n_inc = 0


class WTinyLFUCache:
    __slots__ = (
        "cache_size",
        "window_max_bytes",
        "sketch",
        "reset_interval",
        "window",
        "main",
        "window_bytes",
        "main_bytes",
        "sizes",
    )

    def __init__(self, cache_size: int, window_frac: float = 0.01):
        self.cache_size = cache_size
        # Window ~1% of cache (bytes), at least one byte so tiny caches work.
        self.window_max_bytes = max(1, int(cache_size * window_frac))
        self.sketch = CountMinSketch()
        self.reset_interval = max(100_000, cache_size * 10)
        self.window: OrderedDict[int, None] = OrderedDict()
        self.main: OrderedDict[int, None] = OrderedDict()
        self.window_bytes = 0
        self.main_bytes = 0
        self.sizes: dict[int, int] = {}

    def _touch(self, obj_id: int) -> None:
        self.sketch.increment(obj_id)
        if self.sketch.n_inc >= self.reset_interval:
            self.sketch.reset()

    def _remove_from_maps(self, obj_id: int) -> None:
        sz = self.sizes.pop(obj_id, None)
        if sz is None:
            return
        if obj_id in self.window:
            del self.window[obj_id]
            self.window_bytes -= sz
        elif obj_id in self.main:
            del self.main[obj_id]
            self.main_bytes -= sz

    def _migrate_window_lru_to_main(self) -> None:
        while self.window_bytes > self.window_max_bytes and self.window:
            oid, _ = self.window.popitem(last=False)
            sz = self.sizes[oid]
            self.window_bytes -= sz
            self.main[oid] = None
            self.main.move_to_end(oid)
            self.main_bytes += sz

    def on_hit(self, req: Request) -> None:
        oid = req.obj_id
        self._touch(oid)
        if oid in self.window:
            self.window.move_to_end(oid)
        elif oid in self.main:
            self.main.move_to_end(oid)

    def on_miss(self, req: Request) -> None:
        if req.obj_size > self.cache_size:
            return
        oid = req.obj_id
        self._touch(oid)
        self.sizes[oid] = req.obj_size
        self.window[oid] = None
        self.window.move_to_end(oid)
        self.window_bytes += req.obj_size
        self._migrate_window_lru_to_main()

    def evict(self, req: Request) -> int:
        if not self.window and not self.main:
            return 0

        def take_lru(od: OrderedDict[int, None]) -> tuple[int, int]:
            oid, _ = od.popitem(last=False)
            sz = self.sizes.pop(oid)
            return oid, sz

        if not self.window:
            oid, sz = take_lru(self.main)
            self.main_bytes -= sz
            return oid
        if not self.main:
            oid, sz = take_lru(self.window)
            self.window_bytes -= sz
            return oid

        w_lru = next(iter(self.window))
        m_lru = next(iter(self.main))
        fw = self.sketch.estimated_frequency(w_lru)
        fm = self.sketch.estimated_frequency(m_lru)
        if fw < fm or fw == fm:
            # Evict less frequent; on ties prefer window LRU (scan resistance).
            oid = w_lru
            del self.window[oid]
            sz = self.sizes.pop(oid)
            self.window_bytes -= sz
            return oid

        oid = m_lru
        del self.main[oid]
        sz = self.sizes.pop(oid)
        self.main_bytes -= sz
        return oid

    def on_remove(self, obj_id: int) -> None:
        self._remove_from_maps(obj_id)


def cache_init_hook(common_cache_params: CommonCacheParams) -> WTinyLFUCache:
    return WTinyLFUCache(common_cache_params.cache_size)


def cache_hit_hook(data: WTinyLFUCache, req: Request) -> None:
    data.on_hit(req)


def cache_miss_hook(data: WTinyLFUCache, req: Request) -> None:
    data.on_miss(req)


def cache_eviction_hook(data: WTinyLFUCache, req: Request) -> int:
    return data.evict(req)


def cache_remove_hook(data: WTinyLFUCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def cache_free_hook(data: WTinyLFUCache) -> None:
    data.window.clear()
    data.main.clear()
    data.sizes.clear()
    data.sketch.reset()


if __name__ == "__main__":
    from pathlib import Path
    from libcachesim import PluginCache, TraceReader, TraceType

    plugin_cache = PluginCache(
        cache_size=1024 * 1024,  # 1 MB
        cache_init_hook=cache_init_hook,
        cache_hit_hook=cache_hit_hook,
        cache_miss_hook=cache_miss_hook,
        cache_eviction_hook=cache_eviction_hook,
        cache_remove_hook=cache_remove_hook,
        cache_free_hook=cache_free_hook,
        cache_name="wtinylfu",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
