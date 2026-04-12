from __future__ import annotations

"""Clock2Q+ tune B: small_size_ratio=0.2, correlation_window_of_small=0.3 (more small capacity, tighter corr. window)."""

from collections import OrderedDict

from libcachesim import CommonCacheParams, Request


class Clock2QPlusCache:
    """Clock2Q+ (arXiv:2511.21958) in Python.

    Hot paths avoid O(n) scans: running byte totals for main/small, OrderedDict
    queues for O(1) removal and clock rotation, OrderedDict ghost for O(1) ghost
    hit removal, and early exit when resolving the correlation window.
    """

    __slots__ = (
        "cache_size",
        "small_max",
        "main_max",
        "ghost_max",
        "corr_win_bytes",
        "move_to_main_threshold",
        "small_od",
        "main_od",
        "ghost_od",
        "in_small",
        "in_main",
        "sizes",
        "freq",
        "ghost_bytes",
        "small_bytes_occupied",
        "main_bytes_occupied",
        "has_evicted",
    )

    def __init__(
        self,
        cache_size: int,
        small_size_ratio: float = 0.10,
        ghost_size_ratio: float = 0.50,
        correlation_window_of_small: float = 0.50,
        move_to_main_threshold: int = 1,
    ) -> None:
        self.cache_size = cache_size
        self.move_to_main_threshold = move_to_main_threshold
        self.small_max = max(1, int(cache_size * small_size_ratio))
        self.main_max = max(1, cache_size - self.small_max)
        self.ghost_max = int(cache_size * ghost_size_ratio)
        self.corr_win_bytes = max(0, int(self.small_max * correlation_window_of_small))

        self.small_od: OrderedDict[int, None] = OrderedDict()
        self.main_od: OrderedDict[int, None] = OrderedDict()
        self.ghost_od: OrderedDict[int, int] = OrderedDict()
        self.in_small: set[int] = set()
        self.in_main: set[int] = set()
        self.sizes: dict[int, int] = {}
        self.freq: dict[int, int] = {}
        self.ghost_bytes = 0
        self.small_bytes_occupied = 0
        self.main_bytes_occupied = 0
        self.has_evicted = False

    def _small_inside_correlation_window(self, oid: int) -> bool:
        """True iff oid is in the newest corr_win_bytes of the small queue (suppress ref)."""
        n = 0
        cw = self.corr_win_bytes
        for x in reversed(self.small_od):
            if x == oid:
                return n < cw
            n += self.sizes[x]
            if n >= cw:
                return False
        return False  # oid not in queue (should not happen if in_small)

    def _ghost_remove_id(self, obj_id: int) -> bool:
        if obj_id not in self.ghost_od:
            return False
        sz = self.ghost_od.pop(obj_id)
        self.ghost_bytes -= sz
        return True

    def _ghost_insert(self, obj_id: int, sz: int) -> None:
        if self.ghost_max <= 0:
            return
        if obj_id in self.ghost_od:
            self.ghost_bytes -= self.ghost_od.pop(obj_id)
        while self.ghost_bytes + sz > self.ghost_max and self.ghost_od:
            _, old_sz = self.ghost_od.popitem(last=False)
            self.ghost_bytes -= old_sz
        self.ghost_od[obj_id] = sz
        self.ghost_bytes += sz

    def on_hit(self, req: Request) -> None:
        oid = req.obj_id
        if oid in self.in_small:
            if self._small_inside_correlation_window(oid):
                return
            self.freq[oid] = self.move_to_main_threshold
            return
        if oid in self.in_main:
            self.freq[oid] = self.freq.get(oid, 0) + 1

    def on_miss(self, req: Request) -> None:
        if req.obj_size > self.cache_size:
            return

        oid = req.obj_id
        hit_ghost = self._ghost_remove_id(oid)

        if hit_ghost:
            self._admit_main(oid, req.obj_size)
            self.freq[oid] = 0
            return

        if req.obj_size >= self.small_max:
            self._admit_main(oid, req.obj_size)
            self.freq[oid] = 0
            return

        if not self.has_evicted and self.small_bytes_occupied >= self.small_max:
            self._admit_main(oid, req.obj_size)
        else:
            self._admit_small(oid, req.obj_size)

        self.freq[oid] = 0

    def _admit_small(self, oid: int, sz: int) -> None:
        self.sizes[oid] = sz
        self.small_od[oid] = None
        self.in_small.add(oid)
        self.small_bytes_occupied += sz

    def _admit_main(self, oid: int, sz: int) -> None:
        self.sizes[oid] = sz
        self.main_od[oid] = None
        self.in_main.add(oid)
        self.main_bytes_occupied += sz

    def evict(self, req: Request) -> int:
        if not self.in_small and not self.in_main:
            return 0

        self.has_evicted = True

        if self.main_bytes_occupied > self.main_max or not self.in_small:
            return self._evict_main_once()
        return self._evict_small_once()

    def _evict_small_once(self) -> int:
        while self.small_od:
            oid = next(iter(self.small_od))
            f = self.freq.get(oid, 0)
            if f >= self.move_to_main_threshold:
                self.small_od.popitem(last=False)
                self.in_small.discard(oid)
                sz = self.sizes[oid]
                self.small_bytes_occupied -= sz
                self.main_od[oid] = None
                self.in_main.add(oid)
                self.main_bytes_occupied += sz
                continue

            self.small_od.popitem(last=False)
            self.in_small.discard(oid)
            sz = self.sizes.pop(oid)
            self.small_bytes_occupied -= sz
            del self.freq[oid]
            self._ghost_insert(oid, sz)
            return oid

        return self._evict_main_once()

    def _evict_main_once(self) -> int:
        while self.main_od:
            oid = next(iter(self.main_od))
            f = self.freq.get(oid, 0)
            if f >= 1:
                self.main_od.move_to_end(oid)
                self.freq[oid] = min(f, 3) - 1
                continue

            self.main_od.popitem(last=False)
            self.in_main.discard(oid)
            sz = self.sizes.pop(oid)
            self.main_bytes_occupied -= sz
            del self.freq[oid]
            return oid

        return 0

    def on_remove(self, obj_id: int) -> None:
        if obj_id in self.in_small:
            del self.small_od[obj_id]
            self.in_small.discard(obj_id)
            sz = self.sizes.pop(obj_id)
            self.small_bytes_occupied -= sz
            self.freq.pop(obj_id, None)
        elif obj_id in self.in_main:
            del self.main_od[obj_id]
            self.in_main.discard(obj_id)
            sz = self.sizes.pop(obj_id)
            self.main_bytes_occupied -= sz
            self.freq.pop(obj_id, None)
        self._ghost_remove_id(obj_id)


def init_hook(common_cache_params: CommonCacheParams) -> Clock2QPlusCache:
    return Clock2QPlusCache(
        common_cache_params.cache_size,
        small_size_ratio=0.20,
        ghost_size_ratio=0.50,
        correlation_window_of_small=0.30,
        move_to_main_threshold=1,
    )


def hit_hook(data: Clock2QPlusCache, req: Request) -> None:
    data.on_hit(req)


def miss_hook(data: Clock2QPlusCache, req: Request) -> None:
    data.on_miss(req)


def eviction_hook(data: Clock2QPlusCache, req: Request) -> int:
    return data.evict(req)


def remove_hook(data: Clock2QPlusCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def free_hook(data: Clock2QPlusCache) -> None:
    data.small_od.clear()
    data.main_od.clear()
    data.ghost_od.clear()
    data.in_small.clear()
    data.in_main.clear()
    data.sizes.clear()
    data.freq.clear()
    data.ghost_bytes = 0
    data.small_bytes_occupied = 0
    data.main_bytes_occupied = 0
    data.has_evicted = False


if __name__ == "__main__":
    from pathlib import Path

    from libcachesim import PluginCache, TraceReader, TraceType

    plugin_cache = PluginCache(
        cache_size=1024 * 1024,
        cache_init_hook=init_hook,
        cache_hit_hook=hit_hook,
        cache_miss_hook=miss_hook,
        cache_eviction_hook=eviction_hook,
        cache_remove_hook=remove_hook,
        cache_free_hook=free_hook,
        cache_name="clock2q_plus_tune_b",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
