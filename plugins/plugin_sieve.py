from __future__ import annotations

from libcachesim import CommonCacheParams, Request


class _Node:
    __slots__ = ("obj_id", "freq", "prev", "next")

    def __init__(self, obj_id: int):
        self.obj_id = obj_id
        self.freq = 0
        self.prev: _Node | None = None
        self.next: _Node | None = None


class SieveCache:

    __slots__ = ("cache_size", "head", "tail", "pointer", "nodes")

    def __init__(self, cache_size: int):
        self.cache_size = cache_size
        self.head: _Node | None = None
        self.tail: _Node | None = None
        self.pointer: _Node | None = None
        self.nodes: dict[int, _Node] = {}

    def _prepend(self, node: _Node) -> None:
        node.prev = None
        node.next = self.head
        if self.tail is None:
            self.tail = node
        if self.head is not None:
            self.head.prev = node
        self.head = node

    def _unlink(self, node: _Node) -> None:
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self.head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self.tail = node.prev

    def on_hit(self, req: Request) -> None:
        node = self.nodes.get(req.obj_id)
        if node is not None:
            node.freq = 1  # Sieve_find with update_cache

    def on_miss(self, req: Request) -> None:
        if req.obj_size > self.cache_size:
            return
        node = _Node(req.obj_id)
        node.freq = 0  # Sieve_insert
        self._prepend(node)
        self.nodes[req.obj_id] = node

    def evict(self, req: Request) -> int:
        if self.head is None:
            return 0
        obj = self.pointer if self.pointer is not None else self.tail
        assert obj is not None
        while obj.freq > 0:
            obj.freq -= 1
            obj = obj.prev if obj.prev is not None else self.tail  # type: ignore[assignment]
            assert obj is not None
        self.pointer = obj.prev
        oid = obj.obj_id
        self._unlink(obj)
        del self.nodes[oid]
        return oid

    def on_remove(self, obj_id: int) -> None:
        node = self.nodes.get(obj_id)
        if node is None:
            return
        if self.pointer is node:
            self.pointer = node.prev
        self._unlink(node)
        del self.nodes[obj_id]

    def clear(self) -> None:
        self.head = self.tail = self.pointer = None
        self.nodes.clear()


def init_hook(common_cache_params: CommonCacheParams) -> SieveCache:
    return SieveCache(common_cache_params.cache_size)


def hit_hook(data: SieveCache, req: Request) -> None:
    data.on_hit(req)


def miss_hook(data: SieveCache, req: Request) -> None:
    data.on_miss(req)


def eviction_hook(data: SieveCache, req: Request) -> int:
    return data.evict(req)


def remove_hook(data: SieveCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def free_hook(data: SieveCache) -> None:
    data.clear()


if __name__ == "__main__":
    from pathlib import Path

    from libcachesim import PluginCache, TraceReader, TraceType

    plugin_sieve_cache = PluginCache(
        cache_size=1024 * 1024,  # 1 MB
        cache_init_hook=init_hook,
        cache_hit_hook=hit_hook,
        cache_miss_hook=miss_hook,
        cache_eviction_hook=eviction_hook,
        cache_remove_hook=remove_hook,
        cache_free_hook=free_hook,
        cache_name="sieve",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_sieve_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
