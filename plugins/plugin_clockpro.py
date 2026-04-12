"""
PluginCache hooks for ClockPro (``libCacheSim/cache/eviction/ClockPro.c``).

For the same policy without hooks, use ``libcachesim.ClockPro``.

Nested ``run_cold`` / ``promote`` / ``run_hot`` / ``run_test`` are driven by an **explicit
LIFO stack** (no mutual recursion on the Python call stack).
"""

from __future__ import annotations

from collections import deque

from libcachesim import CommonCacheParams, Request

ST_TEST, ST_COLD, ST_HOT = 0, 1, 2

_INNER_CAP = 256


class _Node:
    __slots__ = ("oid", "prev", "next")

    def __init__(self, oid: int):
        self.oid = oid
        self.prev: _Node | None = None
        self.next: _Node | None = None


class ClockProCache:
    __slots__ = (
        "cache_size",
        "init_ref",
        "mem_cold_max",
        "mem_cold",
        "mem_test",
        "mem_hot",
        "hand_hot",
        "hand_cold",
        "hand_test",
        "nodes",
        "status",
        "referenced",
        "sizes",
        "in_test",
        "pending_evict",
        "_pending_set",
        "_stk",
    )

    def __init__(
        self,
        cache_size: int,
        *,
        init_ref: bool = False,
        init_ratio_cold: float = 1.0,
    ):
        self.cache_size = cache_size
        self.init_ref = init_ref
        self.mem_cold_max = int(cache_size * init_ratio_cold)
        self.mem_cold = 0
        self.mem_test = 0
        self.mem_hot = 0
        self.hand_hot: _Node | None = None
        self.hand_cold: _Node | None = None
        self.hand_test: _Node | None = None
        self.nodes: dict[int, _Node] = {}
        self.status: dict[int, int] = {}
        self.referenced: dict[int, bool] = {}
        self.sizes: dict[int, int] = {}
        self.in_test: set[int] = set()
        self.pending_evict: deque[int] = deque()
        self._pending_set: set[int] = set()
        self._stk: list[tuple] = []

    def _run_stack(self) -> None:
        guard = 0
        while self._stk:
            guard += 1
            if guard > 5_000_000:
                raise RuntimeError("clockpro plugin: scheduler step limit exceeded")
            op = self._stk.pop()
            self._step(op)

    def _push(self, *items: tuple) -> None:
        for it in items:
            self._stk.append(it)

    def _ensure(self, oid: int) -> _Node:
        n = self.nodes.get(oid)
        if n is None:
            n = _Node(oid)
            self.nodes[oid] = n
        return n

    def _fix_h(self, h: _Node | None, gone: _Node) -> _Node | None:
        if h is gone:
            nxt = gone.next
            return None if nxt is gone else nxt
        return h

    def _unlink(self, node: _Node) -> None:
        if node.prev is node:
            node.prev = node.next = None
            return
        p, n = node.prev, node.next
        assert p is not None and n is not None
        p.next, n.prev = n, p
        node.prev = node.next = None

    def _insert_cold(self, oid: int, sz: int) -> None:
        self.sizes[oid] = sz
        self.status[oid] = ST_COLD
        self.referenced[oid] = self.init_ref
        if self.hand_hot is None:
            n = self._ensure(oid)
            n.prev = n.next = n
            self.hand_hot = self.hand_cold = self.hand_test = n
        else:
            h = self.hand_hot
            assert h is not None
            hp = h.prev
            assert hp is not None
            obj = self._ensure(oid)
            obj.prev, obj.next = hp, h
            hp.next = h.prev = obj
        self.mem_cold += sz

    def _place_after_hot(self, obj: _Node) -> None:
        h = self.hand_hot
        assert h is not None
        hn = h.next
        assert hn is not None
        if h is hn:
            return
        if obj is h:
            obj.next = hn
            hn.prev = obj
            self.hand_hot = hn
            return
        if obj is hn and obj.prev is h:
            self.hand_hot = hn
            return
        p, n = obj.prev, obj.next
        assert p is not None and n is not None and p is not obj
        p.next, n.prev = n, p
        self.hand_hot = self._fix_h(self.hand_hot, obj)
        self.hand_cold = self._fix_h(self.hand_cold, obj)
        self.hand_test = self._fix_h(self.hand_test, obj)
        h = self.hand_hot
        assert h is not None
        hn = h.next
        assert hn is not None
        h.next = obj
        obj.prev = h
        obj.next = hn
        hn.prev = obj
        self.hand_hot = hn

    def _step(self, op: tuple) -> None:
        k = op[0]
        if k == "C":
            self._st_cold()
        elif k == "T":
            self._st_test()
        elif k == "H":
            self._st_hot()
        elif k == "P":
            self._st_promote(op[1])
        elif k == "Cm":
            self._st_cold_mem(op[1], op[2], op[3])
        elif k == "Cf":
            self._st_cold_fin(op[1])
        elif k == "Tt":
            self._st_test_tail(op[1])
        elif k == "Hc":
            self._st_hot_colds(op[1], op[2], op[3])
        elif k == "Hf":
            self._st_hot_fin(op[1])
        elif k == "Ph":
            self._st_promote_hot(op[1], op[2], op[3])
        elif k == "Pe":
            self._st_promote_end(op[1], op[2], op[3])
        else:
            raise RuntimeError(f"clockpro plugin: bad work item {op!r}")

    def _st_cold(self) -> None:
        if self.hand_cold is None:
            return
        obj = self.hand_cold
        oid = obj.oid
        if self.status[oid] != ST_COLD:
            self.hand_cold = obj.next
            return
        if self.referenced[oid]:
            self._push(("P", obj))
            return
        sz = self.sizes[oid]
        self.mem_cold -= sz
        self._push(("Cf", obj), ("Cm", obj, sz, 0))

    def _st_cold_mem(self, obj: _Node, sz: int, cap: int) -> None:
        if self.mem_test + sz <= self.cache_size or cap >= _INNER_CAP:
            return
        self._push(("Cm", obj, sz, cap + 1), ("T",))

    def _st_cold_fin(self, obj: _Node) -> None:
        oid = obj.oid
        sz = self.sizes[oid]
        self.status[oid] = ST_TEST
        self.referenced[oid] = self.init_ref
        self.in_test.add(oid)
        self.mem_test += sz
        self.hand_cold = obj.next
        self._append_pending(oid)

    def _st_test(self) -> None:
        if self.hand_test is None:
            return
        obj = self.hand_test
        oid = obj.oid
        if self.status[oid] != ST_TEST:
            self.hand_test = obj.next
            return
        sz = self.sizes[oid]
        self.mem_test -= sz
        if self.mem_cold_max > sz:
            self.mem_cold_max -= sz
        else:
            self.mem_cold_max = 0
        if self.hand_hot == obj:
            self.hand_hot = obj.next
        if self.hand_cold == obj:
            self.hand_cold = obj.next
        self.hand_test = self._fix_h(self.hand_test, obj)
        self._unlink(obj)
        del self.nodes[oid]
        del self.sizes[oid]
        del self.status[oid]
        del self.referenced[oid]
        self.in_test.discard(oid)
        self._push(("Tt", 0))

    def _st_test_tail(self, cap: int) -> None:
        if self.mem_cold <= self.mem_cold_max or cap >= _INNER_CAP:
            return
        self._push(("Tt", cap + 1), ("C",))

    def _st_hot(self) -> None:
        if self.hand_hot is None:
            return
        obj = self.hand_hot
        oid = obj.oid
        if self.status[oid] != ST_HOT:
            self.hand_hot = obj.next
            return
        if self.referenced[oid]:
            self.referenced[oid] = False
            self.hand_hot = obj.next
            return
        sz = self.sizes[oid]
        self._push(("Hf", obj), ("Hc", obj, sz, 0))

    def _st_hot_colds(self, obj: _Node, sz: int, cap: int) -> None:
        if self.mem_cold + sz <= self.mem_cold_max or cap >= _INNER_CAP:
            return
        self._push(("Hc", obj, sz, cap + 1), ("C",))

    def _st_hot_fin(self, obj: _Node) -> None:
        oid = obj.oid
        sz = self.sizes[oid]
        self.status[oid] = ST_COLD
        self.referenced[oid] = self.init_ref
        if self.hand_cold == obj:
            self.hand_cold = obj.next
        if self.hand_test == obj:
            self.hand_test = obj.next
        self._place_after_hot(obj)
        self.mem_hot -= sz
        self.mem_cold += sz

    def _st_promote(self, obj: _Node) -> None:
        oid = obj.oid
        sz = self.sizes[oid]
        st = self.status[oid]
        if st == ST_TEST:
            if self.mem_cold_max + sz > self.cache_size:
                self.mem_cold_max = self.cache_size
            else:
                self.mem_cold_max += sz
        hot_cap = self.cache_size - self.mem_cold_max
        if hot_cap < sz and sz <= self.cache_size:
            self.mem_cold_max = self.cache_size - sz
        self._push(("Pe", obj, st, sz), ("Ph", obj, sz, 0))

    def _st_promote_hot(self, obj: _Node, sz: int, cap: int) -> None:
        budget = self.cache_size - self.mem_cold_max
        if (self.mem_hot + sz) <= budget or cap >= _INNER_CAP:
            return
        self._push(("Ph", obj, sz, cap + 1), ("H",))

    def _st_promote_end(self, obj: _Node, old_st: int, sz: int) -> None:
        oid = obj.oid
        if self.hand_cold == obj:
            self.hand_cold = obj.next
        if self.hand_test == obj:
            self.hand_test = obj.next
        self.status[oid] = ST_HOT
        self.referenced[oid] = self.init_ref
        self._place_after_hot(obj)
        if old_st == ST_COLD:
            self.mem_cold -= sz
        elif old_st == ST_TEST:
            self.mem_test -= sz
            self.in_test.discard(oid)
        self.mem_hot += sz

    def on_hit(self, req: Request) -> None:
        oid = req.obj_id
        if oid in self.nodes and self.status.get(oid) != ST_TEST:
            if not self.referenced.get(oid, False):
                self.referenced[oid] = True

    def on_miss(self, req: Request) -> None:
        if req.obj_size > self.cache_size:
            return
        oid = req.obj_id
        if oid in self.in_test:
            self._stk.clear()
            self._push(("P", self.nodes[oid]))
            self._run_stack()
            return
        self._insert_cold(oid, req.obj_size)

    def on_remove(self, obj_id: int) -> None:
        node = self.nodes.get(obj_id)
        if node is None:
            return
        if obj_id in self._pending_set:
            self._pending_set.discard(obj_id)
            self.pending_evict = deque(x for x in self.pending_evict if x != obj_id)
        st = self.status.get(obj_id, ST_COLD)
        sz = self.sizes[obj_id]
        if st == ST_TEST:
            self.mem_test -= sz
            self.in_test.discard(obj_id)
        elif st == ST_COLD:
            self.mem_cold -= sz
        else:
            self.mem_hot -= sz
        self.hand_hot = self._fix_h(self.hand_hot, node)
        self.hand_cold = self._fix_h(self.hand_cold, node)
        self.hand_test = self._fix_h(self.hand_test, node)
        self._unlink(node)
        del self.nodes[obj_id]
        del self.sizes[obj_id]
        del self.status[obj_id]
        del self.referenced[obj_id]

    def _append_pending(self, oid: int) -> None:
        if oid not in self._pending_set:
            self._pending_set.add(oid)
            self.pending_evict.append(oid)

    def _pop_pending(self) -> int:
        oid = self.pending_evict.popleft()
        self._pending_set.discard(oid)
        return oid

    def _force_next_demotion(self) -> None:
        for oid, node in self.nodes.items():
            if oid in self.in_test:
                continue
            if self.status.get(oid) != ST_COLD:
                continue
            self.referenced[oid] = False
            self.hand_cold = node
            return
        self._stk.clear()
        self._push(("H",))
        self._run_stack()

    def evict(self, req: Request) -> int:
        if self.pending_evict:
            return self._pop_pending()
        n = max(1, len(self.nodes))
        limit = min(n * 8 + 64, 8192)
        for _ in range(limit):
            self._stk.clear()
            self._push(("C",))
            self._run_stack()
            if self.pending_evict:
                return self._pop_pending()
        self._force_next_demotion()
        if self.pending_evict:
            return self._pop_pending()
        return 0


def init_hook(common_cache_params: CommonCacheParams) -> ClockProCache:
    return ClockProCache(common_cache_params.cache_size)


def hit_hook(data: ClockProCache, req: Request) -> None:
    data.on_hit(req)


def miss_hook(data: ClockProCache, req: Request) -> None:
    data.on_miss(req)


def eviction_hook(data: ClockProCache, req: Request) -> int:
    return data.evict(req)


def remove_hook(data: ClockProCache, obj_id: int) -> None:
    data.on_remove(obj_id)


def free_hook(data: ClockProCache) -> None:
    data.nodes.clear()
    data.sizes.clear()
    data.status.clear()
    data.referenced.clear()
    data.in_test.clear()
    data.pending_evict.clear()
    data._pending_set.clear()
    data._stk.clear()
    data.hand_hot = data.hand_cold = data.hand_test = None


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
        cache_name="clockpro",
    )

    trace = Path(__file__).parent.parent / "data" / "cloudPhysicsIO.vscsi"
    reader = TraceReader(trace=str(trace), trace_type=TraceType.VSCSI_TRACE)

    req_miss_ratio, byte_miss_ratio = plugin_cache.process_trace(reader)
    print(f"Request miss ratio: {req_miss_ratio:.4f}")
    print(f"Byte miss ratio: {byte_miss_ratio:.4f}")
