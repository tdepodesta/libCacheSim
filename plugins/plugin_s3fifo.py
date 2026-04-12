from __future__ import annotations

from collections import deque

from libcachesim import CommonCacheParams, FIFO, Request


class S3FifoCache:

    def __init__(
        self,
        cache_size: int,
        small_size_ratio: float = 0.1,
        ghost_size_ratio: float = 0.9,
        move_to_main_threshold: int = 2,
    ):
        self.cache_size = cache_size
        self.small_size_ratio = small_size_ratio
        self.ghost_size_ratio = ghost_size_ratio
        small_fifo_size = int(small_size_ratio * cache_size)
        main_fifo_size = cache_size - small_fifo_size
        ghost_fifo_size = int(ghost_size_ratio * cache_size)
        if small_fifo_size <= 0 or main_fifo_size <= 0:
            raise ValueError(
                f"S3FIFO invalid FIFO sizes: cache_size={cache_size}, "
                f"small={small_fifo_size}, main={main_fifo_size}"
            )

        self._small_fifo_size = small_fifo_size
        self._main_fifo_size = main_fifo_size
        self._ghost_fifo_size = ghost_fifo_size

        self.small_set: set[int] = set()
        self.main_set: set[int] = set()
        self.ghost_set: deque[int] = deque(maxlen=ghost_fifo_size)

        self.small_fifo = FIFO(small_fifo_size)
        self.main_fifo = FIFO(main_fifo_size)
        self.ghost_fifo = FIFO(ghost_fifo_size)

        self.freq: dict[int, int] = {}
        self.max_freq = 3
        self.move_to_main_threshold = move_to_main_threshold
        self.has_evicted = False
        self.hit_on_ghost = False

    def cache_hit(self, req: Request) -> None:
        if self.small_fifo.find(req, update_cache=False):
            self.freq[req.obj_id] += 1
        if self.main_fifo.find(req, update_cache=False):
            self.freq[req.obj_id] += 1

    def cache_miss(self, req: Request) -> None:
        if not self.hit_on_ghost:
            obj = self.ghost_fifo.find(req, update_cache=False)
            if obj is not None:
                self.hit_on_ghost = True
                self.ghost_fifo.remove(req.obj_id)
                self.ghost_set.remove(req.obj_id)

        if not self.hit_on_ghost:
            if req.obj_size >= self.small_fifo.cache_size:
                return

            if (
                not self.has_evicted
                and self.small_fifo.get_occupied_byte() >= self.small_fifo.cache_size
            ):
                obj = self.main_fifo.insert(req)
                self.main_set.add(obj.obj_id)
            else:
                obj = self.small_fifo.insert(req)
                self.small_set.add(obj.obj_id)
        else:
            obj = self.main_fifo.insert(req)
            self.main_set.add(req.obj_id)
            self.hit_on_ghost = False
        self.freq[obj.obj_id] = 0

    def cache_evict_small(self, req: Request) -> int | None:
        has_evicted = False
        evicted_id: int | None = None
        real_evicted_id: int | None = None
        while not has_evicted and self.small_fifo.get_occupied_byte() > 0:
            obj_to_evict = self.small_fifo.to_evict(req)
            evicted_id = obj_to_evict.obj_id
            if self.freq[obj_to_evict.obj_id] >= self.move_to_main_threshold:
                new_req = Request(obj_id=evicted_id, obj_size=1)
                self.main_fifo.insert(new_req)
                self.main_set.add(evicted_id)
                self.freq[evicted_id] = 0
            else:
                new_req = Request(obj_id=evicted_id, obj_size=1)
                self.ghost_fifo.get(new_req)
                self.ghost_set.append(evicted_id)
                has_evicted = True
                real_evicted_id = evicted_id
            flag = self.small_fifo.remove(evicted_id)
            self.small_set.remove(evicted_id)
            assert flag, "Should be able to remove"
        return real_evicted_id

    def cache_evict_main(self, req: Request) -> int | None:
        has_evicted = False
        evicted_id: int | None = None
        while not has_evicted and self.main_fifo.get_occupied_byte() > 0:
            obj_to_evict = self.main_fifo.to_evict(req)
            assert obj_to_evict is not None
            evicted_id = obj_to_evict.obj_id
            freq = self.freq[evicted_id]
            if freq >= 1:
                self.main_fifo.remove(evicted_id)
                self.main_set.remove(evicted_id)
                new_req = Request(obj_id=evicted_id, obj_size=1)
                self.main_fifo.insert(new_req)
                self.main_set.add(evicted_id)
                self.freq[evicted_id] = min(freq, self.max_freq) - 1
            else:
                flag = self.main_fifo.remove(evicted_id)
                self.main_set.remove(evicted_id)
                assert flag
                has_evicted = True
        return evicted_id

    def cache_evict(self, req: Request) -> int | None:
        if not self.hit_on_ghost:
            obj = self.ghost_fifo.find(req, update_cache=False)
            if obj is not None:
                self.hit_on_ghost = True
                self.ghost_fifo.remove(req.obj_id)
                self.ghost_set.remove(req.obj_id)

        self.has_evicted = True
        cond = self.main_fifo.get_occupied_byte() > self.main_fifo.cache_size
        if cond or (self.small_fifo.get_occupied_byte() == 0):
            obj_id = self.cache_evict_main(req)
        else:
            obj_id = self.cache_evict_small(req)

        if obj_id is not None:
            del self.freq[obj_id]

        return obj_id

    def cache_remove(self, obj_id: int) -> bool:
        removed = False
        removed |= self.small_fifo.remove(obj_id)
        removed |= self.ghost_fifo.remove(obj_id)
        removed |= self.main_fifo.remove(obj_id)
        return removed


def init_hook(common_cache_params: CommonCacheParams) -> S3FifoCache:
    return S3FifoCache(common_cache_params.cache_size)


def hit_hook(data: S3FifoCache, req: Request) -> None:
    data.cache_hit(req)


def miss_hook(data: S3FifoCache, req: Request) -> None:
    data.cache_miss(req)


def eviction_hook(data: S3FifoCache, req: Request) -> int:
    evicted_id = None
    while evicted_id is None:
        evicted_id = data.cache_evict(req)
    return evicted_id


def remove_hook(data: S3FifoCache, obj_id: int) -> None:
    data.cache_remove(obj_id)


def free_hook(data: S3FifoCache) -> None:
    data.small_set.clear()
    data.main_set.clear()
    data.ghost_set.clear()
    data.freq.clear()
    data.has_evicted = False
    data.hit_on_ghost = False
    data.small_fifo = FIFO(data._small_fifo_size)
    data.main_fifo = FIFO(data._main_fifo_size)
    data.ghost_fifo = FIFO(data._ghost_fifo_size)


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
        cache_name="s3fifo",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
