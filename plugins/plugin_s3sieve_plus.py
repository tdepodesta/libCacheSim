"""
S3 admission + SIEVE main with Clock2Q+ (arXiv:2511.21958) style improvements.

Based on :mod:`plugin_s3sieve` (nested ``FIFO`` + byte-capped SIEVE main). Adds:

- **Correlation window** (paper §3.4): hits in the newest ``correlation_window_of_small``
  fraction of the Small FIFO (measured in bytes from the insertion head) do not advance
  promotion metadata, so short correlated bursts are less likely to pollute main.
- **Smaller ghost** (paper §3.4): default ``ghost_size_ratio=0.5`` vs S3-FIFO's 0.9.
- **Bounded main eviction scan** (paper §5.5.2): optional cap on SIEVE hand steps per
  eviction to limit worst-case CPU (default ``max_main_scan_steps=100``; ``None`` = unlimited).

Main replacement remains SIEVE (not Clock); only the admission / small-queue and
engineering knobs follow the paper.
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
    """SIEVE list + hand; bytes capped at ``max_bytes``; optional scan cap per eviction."""

    __slots__ = ("max_bytes", "bytes", "head", "tail", "pointer", "nodes", "max_scan_steps")

    def __init__(self, max_bytes: int, max_scan_steps: int | None = None) -> None:
        self.max_bytes = max_bytes
        self.bytes = 0
        self.head: _MainNode | None = None
        self.tail: _MainNode | None = None
        self.pointer: _MainNode | None = None
        self.nodes: dict[int, _MainNode] = {}
        self.max_scan_steps = max_scan_steps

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
        steps = 0
        cap = self.max_scan_steps
        while obj.freq > 0:
            if cap is not None and steps >= cap:
                break
            obj.freq -= 1
            obj = obj.prev if obj.prev is not None else self.tail  # type: ignore[assignment]
            assert obj is not None
            steps += 1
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


class S3SievePlusCache:
    def __init__(
        self,
        cache_size: int,
        small_size_ratio: float = 0.1,
        ghost_size_ratio: float = 0.5,
        move_to_main_threshold: int = 1,
        correlation_window_of_small: float = 0.5,
        max_main_scan_steps: int | None = 100,
    ) -> None:
        self.cache_size = cache_size
        self.small_size_ratio = small_size_ratio
        self.ghost_size_ratio = ghost_size_ratio
        self.correlation_window_of_small = correlation_window_of_small
        self.move_to_main_threshold = move_to_main_threshold
        self.max_main_scan_steps = max_main_scan_steps

        small_fifo_size = int(small_size_ratio * cache_size)
        main_fifo_size = cache_size - small_fifo_size
        ghost_fifo_size = max(0, int(ghost_size_ratio * cache_size))
        if small_fifo_size <= 0 or main_fifo_size <= 0:
            raise ValueError(
                f"S3Sieve+ invalid sizes: cache_size={cache_size}, "
                f"small={small_fifo_size}, main={main_fifo_size}"
            )

        self._small_fifo_size = small_fifo_size
        self._main_fifo_size = main_fifo_size
        self._ghost_fifo_size = ghost_fifo_size

        # Paper §3.4: window as fraction of Small FIFO capacity (bytes).
        self._corr_win_bytes = max(0, int(small_fifo_size * correlation_window_of_small))

        self.small_set: set[int] = set()
        self.main_set: set[int] = set()
        maxlen = ghost_fifo_size if ghost_fifo_size > 0 else None
        self.ghost_set: deque[int] = deque(maxlen=maxlen) if maxlen else deque()

        self.small_fifo = FIFO(small_fifo_size)
        self.ghost_fifo = FIFO(ghost_fifo_size) if ghost_fifo_size > 0 else None
        self.main_sieve = _ByteSieveMain(main_fifo_size, max_scan_steps=max_main_scan_steps)

        # Mirror libCacheSim FIFO order: insert prepends to q_head (newest); to_evict is q_tail
        # (oldest). Deque: append = newest (right), popleft = oldest (left).
        self._small_fifo_order: deque[int] = deque()
        self._small_obj_size: dict[int, int] = {}

        # Promotion score while in small (incremented only outside correlation window).
        self.freq: dict[int, int] = {}
        self.has_evicted = False
        self.hit_on_ghost = False

    def _small_byte_offset_from_insertion_head(self, obj_id: int) -> int:
        """Sum object sizes from newest side until ``obj_id`` (inclusive of its slot)."""
        n = 0
        for x in reversed(self._small_fifo_order):
            if x == obj_id:
                return n
            n += self._small_obj_size[x]
        return -1

    def _small_register_insert(self, req: Request) -> None:
        self._small_fifo_order.append(req.obj_id)
        self._small_obj_size[req.obj_id] = req.obj_size

    def _small_unregister(self, obj_id: int) -> None:
        self._small_obj_size.pop(obj_id, None)

    def cache_hit(self, req: Request) -> None:
        if self.small_fifo.find(req, update_cache=False):
            off = self._small_byte_offset_from_insertion_head(req.obj_id)
            if off >= 0 and off < self._corr_win_bytes:
                pass
            else:
                self.freq[req.obj_id] = self.freq.get(req.obj_id, 0) + 1
        if req.obj_id in self.main_sieve.nodes:
            self.main_sieve.on_hit(req)

    def cache_miss(self, req: Request) -> None:
        if not self.hit_on_ghost and self.ghost_fifo is not None:
            obj = self.ghost_fifo.find(req, update_cache=False)
            if obj is not None:
                self.hit_on_ghost = True
                self.ghost_fifo.remove(req.obj_id)
                self.ghost_set.remove(req.obj_id)

        if not self.hit_on_ghost:
            if req.obj_size >= self.small_fifo.cache_size:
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
                self._small_register_insert(req)
                self.freq[req.obj_id] = 0
        else:
            self.main_sieve.insert(req)
            self.main_set.add(req.obj_id)
            self.hit_on_ghost = False

    def _ghost_add(self, evicted_id: int, sz: int) -> None:
        if self.ghost_fifo is None:
            return
        self.ghost_fifo.get(Request(obj_id=evicted_id, obj_size=sz))
        if self._ghost_fifo_size > 0:
            self.ghost_set.append(evicted_id)

    def cache_evict_small(self, req: Request) -> int | None:
        has_evicted = False
        real_evicted_id: int | None = None
        while not has_evicted and self.small_fifo.get_occupied_byte() > 0:
            obj_to_evict = self.small_fifo.to_evict(req)
            evicted_id = obj_to_evict.obj_id
            sz = obj_to_evict.obj_size
            if self._small_fifo_order and self._small_fifo_order[0] == evicted_id:
                self._small_fifo_order.popleft()
            elif evicted_id in self._small_fifo_order:
                self._small_fifo_order.remove(evicted_id)
            self._small_unregister(evicted_id)

            if self.freq.get(evicted_id, 0) >= self.move_to_main_threshold:
                self.main_sieve.insert(Request(obj_id=evicted_id, obj_size=sz))
                self.main_set.add(evicted_id)
                self.freq.pop(evicted_id, None)
            else:
                self._ghost_add(evicted_id, sz)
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
        if not self.hit_on_ghost and self.ghost_fifo is not None:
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
        if self.ghost_fifo is not None:
            removed |= self.ghost_fifo.remove(obj_id)
        removed |= self.main_sieve.remove(obj_id)
        if removed:
            self.small_set.discard(obj_id)
            self.main_set.discard(obj_id)
            self.freq.pop(obj_id, None)
            if obj_id in self._small_fifo_order:
                self._small_fifo_order.remove(obj_id)
            self._small_unregister(obj_id)
        return removed


def init_hook(common_cache_params: CommonCacheParams) -> S3SievePlusCache:
    return S3SievePlusCache(common_cache_params.cache_size)


def hit_hook(data: S3SievePlusCache, req: Request) -> None:
    data.cache_hit(req)


def miss_hook(data: S3SievePlusCache, req: Request) -> None:
    data.cache_miss(req)


def eviction_hook(data: S3SievePlusCache, req: Request) -> int:
    evicted_id = None
    while evicted_id is None:
        evicted_id = data.cache_evict(req)
    return evicted_id


def remove_hook(data: S3SievePlusCache, obj_id: int) -> None:
    data.cache_remove(obj_id)


def free_hook(data: S3SievePlusCache) -> None:
    data.small_set.clear()
    data.main_set.clear()
    data.ghost_set.clear()
    data.freq.clear()
    data.has_evicted = False
    data.hit_on_ghost = False
    data._small_fifo_order.clear()
    data._small_obj_size.clear()
    data.small_fifo = FIFO(data._small_fifo_size)
    if data._ghost_fifo_size > 0:
        data.ghost_fifo = FIFO(data._ghost_fifo_size)
    else:
        data.ghost_fifo = None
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
        cache_name="s3sieve+",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
