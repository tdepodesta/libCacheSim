#!/usr/bin/env python3
"""
Compare built-in libCacheSim eviction policies on one trace.

Requires: pip install libcachesim

Plain .txt traces (one object id per line) typically use a default object size, so
many algorithms can tie; prefer formats that carry sizes (e.g. vscsi, csv, oracle
binary) for meaningful separation between policies.

Example:
  python3 scripts/compare_builtin_caches.py \\
    --trace data/cloudPhysicsIO.txt \\
    --cache-size $((1024*1024))

  python3 scripts/compare_builtin_caches.py \\
    --trace data/mytrace.vscsi \\
    --trace-type VSCSI_TRACE \\
    --cache-size $((1024*1024))
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from libcachesim import (
    ARC,
    FIFO,
    LRU,
    S3FIFO,
    Sieve,
    TraceReader,
    TraceType,
    TwoQ,
    WTinyLFU,
)

# pybind11 enums are not iterable; keep in sync with libcachesim.TraceType
TRACE_TYPE_NAMES = (
    "BIN_TRACE",
    "CSV_TRACE",
    "LCS_TRACE",
    "ORACLE_GENERAL_TRACE",
    "ORACLE_SIM_TWRNS_TRACE",
    "ORACLE_SIM_TWR_TRACE",
    "ORACLE_SYS_TWRNS_TRACE",
    "ORACLE_SYS_TWR_TRACE",
    "PLAIN_TXT_TRACE",
    "TWRNS_TRACE",
    "TWR_TRACE",
    "VALPIN_TRACE",
    "VSCSI_TRACE",
)


# Name -> (class, extra kwargs for __init__)
BUILTIN_ALGORITHMS: dict[str, tuple[type, dict]] = {
    "fifo": (FIFO, {}),
    "lru": (LRU, {}),
    "sieve": (Sieve, {}),
    "s3-fifo": (S3FIFO, {}),
    "s3fifo": (S3FIFO, {}),
    "wtinylfu": (WTinyLFU, {}),
    "arc": (ARC, {}),
    "twoq": (TwoQ, {}),
}

DEFAULT_ORDER = (
    "fifo",
    "lru",
    "sieve",
    "s3-fifo",
    "wtinylfu",
    "arc",
    "twoq",
)


def infer_trace_type(trace_path: Path) -> TraceType:
    suf = trace_path.suffix.lower()
    if suf == ".csv":
        return TraceType.CSV_TRACE
    if suf == ".txt":
        return TraceType.PLAIN_TXT_TRACE
    if suf == ".vscsi":
        return TraceType.VSCSI_TRACE
    if suf == ".bin":
        return TraceType.BIN_TRACE
    raise ValueError(
        f"Cannot infer TraceType from suffix {suf!r}; pass --trace-type explicitly"
    )


def run_algorithm(
    name: str,
    cache_size: int,
    trace: Path,
    trace_type: TraceType,
    hashpower: int,
    consider_obj_metadata: bool,
) -> tuple[float, float]:
    cls, extra = BUILTIN_ALGORITHMS[name.lower()]
    reader = TraceReader(trace=str(trace), trace_type=trace_type)
    cache = cls(
        cache_size,
        hashpower=hashpower,
        consider_obj_metadata=consider_obj_metadata,
        **extra,
    )
    return cache.process_trace(reader)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_trace = repo_root / "data" / "cloudPhysicsIO.txt"

    parser = argparse.ArgumentParser(
        description="Compare built-in libCacheSim caches on one trace."
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=default_trace,
        help=f"Trace file path (default: {default_trace})",
    )
    parser.add_argument(
        "--trace-type",
        choices=TRACE_TYPE_NAMES,
        default=None,
        help="Override auto-detected trace format",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=1024 * 1024,
        help="Cache size in bytes (default: 1 MiB)",
    )
    parser.add_argument(
        "--hashpower",
        type=int,
        default=24,
        help="Hash table power (default: 24)",
    )
    parser.add_argument(
        "--consider-obj-metadata",
        action="store_true",
        help="Charge metadata bytes like C cachesim can",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default=",".join(DEFAULT_ORDER),
        help=f"Comma-separated names (available: {', '.join(sorted(BUILTIN_ALGORITHMS))})",
    )
    parser.add_argument(
        "--list-algorithms",
        action="store_true",
        help="Print known algorithm keys and exit",
    )
    args = parser.parse_args()

    if args.list_algorithms:
        for k in sorted(BUILTIN_ALGORITHMS):
            cls, extra = BUILTIN_ALGORITHMS[k]
            tail = f" {extra}" if extra else ""
            print(f"  {k}: {cls.__name__}{tail}")
        return 0

    trace = args.trace.expanduser().resolve()
    if not trace.is_file():
        print(f"error: trace not found: {trace}", file=sys.stderr)
        return 1

    if args.trace_type is not None:
        trace_type = getattr(TraceType, args.trace_type)
    else:
        try:
            trace_type = infer_trace_type(trace)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    names = [x.strip().lower() for x in args.algorithms.split(",") if x.strip()]
    for n in names:
        if n not in BUILTIN_ALGORITHMS:
            print(f"error: unknown algorithm {n!r}", file=sys.stderr)
            print(f"  use: {', '.join(sorted(BUILTIN_ALGORITHMS))}", file=sys.stderr)
            return 1

    print(f"trace:      {trace}")
    print(f"trace_type: {trace_type.name}")
    print(f"cache_size: {args.cache_size} bytes")
    print()

    rows: list[tuple[str, float, float]] = []
    for name in names:
        req_mr, byte_mr = run_algorithm(
            name,
            args.cache_size,
            trace,
            trace_type,
            args.hashpower,
            args.consider_obj_metadata,
        )
        rows.append((name, req_mr, byte_mr))

    w_name = max(len(r[0]) for r in rows)
    header = f"{'algorithm':<{w_name}}  {'req_miss':>10}  {'byte_miss':>10}"
    print(header)
    print("-" * len(header))
    for name, req_mr, byte_mr in rows:
        print(f"{name:<{w_name}}  {req_mr:10.6f}  {byte_mr:10.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
