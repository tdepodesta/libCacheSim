from __future__ import annotations

from collections import deque

from libcachesim import CommonCacheParams, Request


class Clock2QPlusCache:
    __slots__ = (
        "cache_size",
        "small_max",
        "main_max",
        "ghost_max",
        "corr_win_bytes",
        "move_to_main_threshold",
        "small_q",
        "main_q",
        "ghost_q",
        "in_small",
        "in_main",
        "sizes",
        "freq",
        "ghost_sizes",
        "ghost_bytes",
        "has_evicted",
    )

    def __init__(
        self,
        cache_size: int,
        small_size_ratio: float = 0.10,
        ghost_size_ratio: float = 0.50,
        correlation_window_of_small: float = 0.50,
        move_to_main_threshold: int = 1,
    ):
        self.cache_size = cache_size
        self.move_to_main_threshold = move_to_main_threshold
        self.small_max = max(1, int(cache_size * small_size_ratio))
        self.main_max = max(1, cache_size - self.small_max)
        self.ghost_max = int(cache_size * ghost_size_ratio)
        # Paper: correlation window = 50% of small FIFO = 5% of cache (bytes).
        self.corr_win_bytes = max(0, int(self.small_max * correlation_window_of_small))

        self.small_q: deque[int] = deque()
        self.main_q: deque[int] = deque()
        self.ghost_q: deque[int] = deque()
        self.in_small: set[int] = set()
        self.in_main: set[int] = set()
        self.sizes: dict[int, int] = {}
        self.freq: dict[int, int] = {}
        self.ghost_sizes: dict[int, int] = {}
        self.ghost_bytes = 0
        self.has_evicted = False

    def _small_bytes(self) -> int:
        return sum(self.sizes[oid] for oid in self.in_small)

    def _main_bytes(self) -> int:
        return sum(self.sizes[oid] for oid in self.in_main)

    def _small_byte_offset_from_head(self, oid: int) -> int:
        n = 0
        for x in self.small_q:
            if x == oid:
                return n
            n += self.sizes[x]
        return -1

    def _ghost_remove_id(self, obj_id: int) -> bool:
        if obj_id not in self.ghost_sizes:
            return False
        sz = self.ghost_sizes.pop(obj_id)
        self.ghost_q.remove(obj_id)
        self.ghost_bytes -= sz
        return True

    def _ghost_insert(self, obj_id: int, sz: int) -> None:
        if self.ghost_max <= 0:
            return
        while self.ghost_bytes + sz > self.ghost_max and self.ghost_q:
            old = self.ghost_q.popleft()
            self.ghost_bytes -= self.ghost_sizes.pop(old)
        self.ghost_q.append(obj_id)
        self.ghost_sizes[obj_id] = sz
        self.ghost_bytes += sz

    def on_hit(self, req: Request) -> None:
        oid = req.obj_id
        if oid in self.in_small:
            off = self._small_byte_offset_from_head(oid)
            if off < 0:
                return
            # In correlation window (prefix from head): do not set ref.
            if off < self.corr_win_bytes:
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

        if req.obj_size >= self.small_max:
            self._admit_main(oid, req.obj_size)
            self.freq[oid] = 0
            return

        if hit_ghost:
            self._admit_main(oid, req.obj_size)
        elif not self.has_evicted and self._small_bytes() >= self.small_max:
            self._admit_main(oid, req.obj_size)
        else:
            self._admit_small(oid, req.obj_size)

        self.freq[oid] = 0

    def _admit_small(self, oid: int, sz: int) -> None:
        self.sizes[oid] = sz
        self.small_q.append(oid)
        self.in_small.add(oid)

    def _admit_main(self, oid: int, sz: int) -> None:
        self.sizes[oid] = sz
        self.main_q.append(oid)
        self.in_main.add(oid)

    def evict(self, req: Request) -> int:
        if not self.in_small and not self.in_main:
            return 0

        self.has_evicted = True

        if self._main_bytes() > self.main_max or not self.in_small:
            return self._evict_main_once()
        return self._evict_small_once()

    def _evict_small_once(self) -> int:
        while self.small_q:
            oid = self.small_q[0]
            f = self.freq.get(oid, 0)
            if f >= self.move_to_main_threshold:
                self.small_q.popleft()
                self.in_small.discard(oid)
                self.main_q.append(oid)
                self.in_main.add(oid)
                continue

            self.small_q.popleft()
            self.in_small.discard(oid)
            sz = self.sizes.pop(oid)
            del self.freq[oid]
            self._ghost_insert(oid, sz)
            return oid

        return self._evict_main_once()

    def _evict_main_once(self) -> int:
        while self.main_q:
            oid = self.main_q[0]
            f = self.freq.get(oid, 0)
            if f >= 1:
                self.main_q.popleft()
                self.main_q.append(oid)
                self.freq[oid] = min(f, 3) - 1
                continue

            self.main_q.popleft()
            self.in_main.discard(oid)
            del self.sizes[oid]
            del self.freq[oid]
            return oid

        return 0

    def on_remove(self, obj_id: int) -> None:
        if obj_id in self.in_small:
            self.small_q.remove(obj_id)
            self.in_small.discard(obj_id)
            del self.sizes[obj_id]
            self.freq.pop(obj_id, None)
        elif obj_id in self.in_main:
            self.main_q.remove(obj_id)
            self.in_main.discard(obj_id)
            del self.sizes[obj_id]
            self.freq.pop(obj_id, None)
        self._ghost_remove_id(obj_id)


def init_hook(common_cache_params: CommonCacheParams) -> Clock2QPlusCache:
    return Clock2QPlusCache(common_cache_params.cache_size)


def hit_hook(data: Clock2QPlusCache, req: Request) -> None:
    data.on_hit(req)


def miss_hook(data: Clock2QPlusCache, req: Request) -> None:
    data.on_miss(req)


def eviction_hook(data: Clock2QPlusCache, req: Request) -> int:
    return data.evict(req)


def remove_hook(data: Clock2QPlusCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def free_hook(data: Clock2QPlusCache) -> None:
    data.small_q.clear()
    data.main_q.clear()
    data.ghost_q.clear()
    data.in_small.clear()
    data.in_main.clear()
    data.sizes.clear()
    data.freq.clear()
    data.ghost_sizes.clear()
    data.ghost_bytes = 0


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
        cache_name="clock2q+",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
