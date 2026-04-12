"""
S3 admission (small FIFO + ghost) with SIEVE replacement on the main partition.

Small queue and ghost match :mod:`plugin_s3fifo` (nested ``FIFO`` + promotion threshold).
Main queue is a byte-capped doubly linked list with SIEVE's hand and 0/1 visited bit,
aligned with :mod:`plugin_sieve` / ``Sieve.c`` (decrement ``freq`` while scanning).
"""

from __future__ import annotations

from collections import deque

from libcachesim import CommonCacheParams, FIFO, Request


class _MainNode:
    __slots__ = ("obj_id", "obj_size", "freq", "prev", "next")

    def __init__(self, obj_id: int, obj_size: int) -> None:
        self.obj_id = obj_id
        self.obj_size = obj_size
        self.freq = 0
        self.prev: _MainNode | None = None
        self.next: _MainNode | None = None


class _ByteSieveMain:
    """SIEVE list + hand over the main partition; total bytes capped at ``max_bytes``."""

    __slots__ = ("max_bytes", "bytes", "head", "tail", "pointer", "nodes")

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.bytes = 0
        self.head: _MainNode | None = None
        self.tail: _MainNode | None = None
        self.pointer: _MainNode | None = None
        self.nodes: dict[int, _MainNode] = {}

    def get_occupied_byte(self) -> int:
        return self.bytes

    def _prepend(self, node: _MainNode) -> None:
        node.prev = None
        node.next = self.head
        if self.tail is None:
            self.tail = node
        if self.head is not None:
            self.head.prev = node
        self.head = node

    def _unlink(self, node: _MainNode) -> None:
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self.head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self.tail = node.prev

    def insert(self, req: Request) -> None:
        node = _MainNode(req.obj_id, req.obj_size)
        self.bytes += req.obj_size
        self._prepend(node)
        self.nodes[req.obj_id] = node

    def on_hit(self, req: Request) -> None:
        node = self.nodes.get(req.obj_id)
        if node is not None:
            node.freq = 1

    def evict_one(self) -> int | None:
        if self.head is None:
            return None
        obj = self.pointer if self.pointer is not None else self.tail
        assert obj is not None
        while obj.freq > 0:
            obj.freq -= 1
            obj = obj.prev if obj.prev is not None else self.tail  # type: ignore[assignment]
            assert obj is not None
        self.pointer = obj.prev
        oid = obj.obj_id
        self.bytes -= obj.obj_size
        self._unlink(obj)
        del self.nodes[oid]
        return oid

    def remove(self, obj_id: int) -> bool:
        node = self.nodes.get(obj_id)
        if node is None:
            return False
        if self.pointer is node:
            self.pointer = node.prev
        self.bytes -= node.obj_size
        self._unlink(node)
        del self.nodes[obj_id]
        return True

    def clear(self) -> None:
        self.bytes = 0
        self.head = self.tail = self.pointer = None
        self.nodes.clear()


class S3SieveCache:
    def __init__(
        self,
        cache_size: int,
        small_size_ratio: float = 0.1,
        ghost_size_ratio: float = 0.9,
        move_to_main_threshold: int = 2,
    ) -> None:
        self.cache_size = cache_size
        self.small_size_ratio = small_size_ratio
        self.ghost_size_ratio = ghost_size_ratio
        small_fifo_size = int(small_size_ratio * cache_size)
        main_fifo_size = cache_size - small_fifo_size
        ghost_fifo_size = int(ghost_size_ratio * cache_size)
        if small_fifo_size <= 0 or main_fifo_size <= 0:
            raise ValueError(
                f"S3Sieve invalid sizes: cache_size={cache_size}, "
                f"small={small_fifo_size}, main={main_fifo_size}"
            )

        self._small_fifo_size = small_fifo_size
        self._main_fifo_size = main_fifo_size
        self._ghost_fifo_size = ghost_fifo_size

        self.small_set: set[int] = set()
        self.main_set: set[int] = set()
        self.ghost_set: deque[int] = deque(maxlen=ghost_fifo_size)

        self.small_fifo = FIFO(small_fifo_size)
        self.ghost_fifo = FIFO(ghost_fifo_size)
        self.main_sieve = _ByteSieveMain(main_fifo_size)

        # Access count while in small FIFO (S3 promotion threshold only).
        self.freq: dict[int, int] = {}
        self.move_to_main_threshold = move_to_main_threshold
        self.has_evicted = False
        self.hit_on_ghost = False

    def cache_hit(self, req: Request) -> None:
        if self.small_fifo.find(req, update_cache=False):
            self.freq[req.obj_id] = self.freq.get(req.obj_id, 0) + 1
        if req.obj_id in self.main_sieve.nodes:
            self.main_sieve.on_hit(req)

    def cache_miss(self, req: Request) -> None:
        if not self.hit_on_ghost:
            obj = self.ghost_fifo.find(req, update_cache=False)
            if obj is not None:
                self.hit_on_ghost = True
                self.ghost_fifo.remove(req.obj_id)
                self.ghost_set.remove(req.obj_id)

        if not self.hit_on_ghost:
            if req.obj_size >= self.small_fifo.cache_size:
                # PluginCache may still insert; keep main state consistent.
                self.main_sieve.insert(req)
                self.main_set.add(req.obj_id)
                self.freq.pop(req.obj_id, None)
                return

            if (
                not self.has_evicted
                and self.small_fifo.get_occupied_byte() >= self.small_fifo.cache_size
            ):
                self.main_sieve.insert(req)
                self.main_set.add(req.obj_id)
            else:
                self.small_fifo.insert(req)
                self.small_set.add(req.obj_id)
                self.freq[req.obj_id] = 0
        else:
            self.main_sieve.insert(req)
            self.main_set.add(req.obj_id)
            self.hit_on_ghost = False

    def cache_evict_small(self, req: Request) -> int | None:
        has_evicted = False
        evicted_id: int | None = None
        real_evicted_id: int | None = None
        while not has_evicted and self.small_fifo.get_occupied_byte() > 0:
            obj_to_evict = self.small_fifo.to_evict(req)
            evicted_id = obj_to_evict.obj_id
            sz = obj_to_evict.obj_size
            if self.freq.get(evicted_id, 0) >= self.move_to_main_threshold:
                self.main_sieve.insert(Request(obj_id=evicted_id, obj_size=sz))
                self.main_set.add(evicted_id)
                self.freq.pop(evicted_id, None)
            else:
                self.ghost_fifo.get(Request(obj_id=evicted_id, obj_size=sz))
                self.ghost_set.append(evicted_id)
                has_evicted = True
                real_evicted_id = evicted_id
            flag = self.small_fifo.remove(evicted_id)
            self.small_set.remove(evicted_id)
            assert flag, "Should be able to remove"
        return real_evicted_id

    def cache_evict_main(self, req: Request) -> int | None:
        oid = self.main_sieve.evict_one()
        if oid is not None:
            self.main_set.discard(oid)
        return oid

    def cache_evict(self, req: Request) -> int | None:
        if not self.hit_on_ghost:
            obj = self.ghost_fifo.find(req, update_cache=False)
            if obj is not None:
                self.hit_on_ghost = True
                self.ghost_fifo.remove(req.obj_id)
                self.ghost_set.remove(req.obj_id)

        self.has_evicted = True
        cond = self.main_sieve.get_occupied_byte() > self._main_fifo_size
        if cond or (self.small_fifo.get_occupied_byte() == 0):
            obj_id = self.cache_evict_main(req)
        else:
            obj_id = self.cache_evict_small(req)

        if obj_id is not None:
            self.freq.pop(obj_id, None)

        return obj_id

    def cache_remove(self, obj_id: int) -> bool:
        removed = False
        removed |= self.small_fifo.remove(obj_id)
        removed |= self.ghost_fifo.remove(obj_id)
        removed |= self.main_sieve.remove(obj_id)
        if removed:
            self.small_set.discard(obj_id)
            self.main_set.discard(obj_id)
            self.freq.pop(obj_id, None)
        return removed


def init_hook(common_cache_params: CommonCacheParams) -> S3SieveCache:
    return S3SieveCache(common_cache_params.cache_size)


def hit_hook(data: S3SieveCache, req: Request) -> None:
    data.cache_hit(req)


def miss_hook(data: S3SieveCache, req: Request) -> None:
    data.cache_miss(req)


def eviction_hook(data: S3SieveCache, req: Request) -> int:
    evicted_id = None
    while evicted_id is None:
        evicted_id = data.cache_evict(req)
    return evicted_id


def remove_hook(data: S3SieveCache, obj_id: int) -> None:
    data.cache_remove(obj_id)


def free_hook(data: S3SieveCache) -> None:
    data.small_set.clear()
    data.main_set.clear()
    data.ghost_set.clear()
    data.freq.clear()
    data.has_evicted = False
    data.hit_on_ghost = False
    data.small_fifo = FIFO(data._small_fifo_size)
    data.ghost_fifo = FIFO(data._ghost_fifo_size)
    data.main_sieve.clear()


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
        cache_name="s3sieve",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
