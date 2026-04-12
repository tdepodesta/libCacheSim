#!/usr/bin/env python3
"""
Evaluate a single Python eviction plugin against AWS cache-dataset catalog links.

Hardcoded entries match ``cache_dataset/assets/gen_links.py`` / README S3 link table
(plain ``[tag]: url`` lines). Index URLs point at the public index page; the script
resolves them to a concrete object under ``https://cache-datasets.s3.amazonaws.com/``
via the S3 ListObjectsV2 API, downloads into a local cache, and runs ``PluginCache``.

Example::

    python3 plugins/eval_plugins_cache_dataset.py plugins/plugin_clock2q_plus.py
    python3 plugins/eval_plugins_cache_dataset.py plugins/plugin_fifo.py --only-tag msr-s3-oracleGeneral
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


def _libcsim_root() -> Path:
    return Path(__file__).resolve().parent.parent


# Output of ``python3 assets/gen_links.py`` (catalog / landing URLs; index links use
# https://s3.amazonaws.com/cache-datasets/index.html#<prefix> — see cache_dataset README).
GEN_LINKS: tuple[tuple[str, str], ...] = (
    (
        "2007_wiki-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2007_wiki/",
    ),
    (
        "msr-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2008_msr/",
    ),
    (
        "2016_wiki-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2016_wiki/",
    ),
    (
        "systor-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2017_systor/",
    ),
    (
        "tencentPhoto-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2018_tencentPhoto/",
    ),
    (
        "2019_wiki-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2019_wiki/",
    ),
    (
        "tencentBlock-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2020_tencentBlock/",
    ),
    (
        "metaKV-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2022_metaKV/",
    ),
    (
        "metaCDN-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2023_metaCDN/",
    ),
    (
        "metaStorage-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2023_metaStorage/",
    ),
    (
        "google-s3-txt",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_txt/2024_google/",
    ),
    (
        "twitter-s3-txt",
        "https://cache-datasets.s3.amazonaws.com/cache_dataset_txt/2020_twr_cdn.zst",
    ),
    (
        "msr-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2007_msr/",
    ),
    (
        "cloudphysics-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2015_cloudphysics/",
    ),
    (
        "tencentPhoto-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2018_tencentPhoto/",
    ),
    (
        "wiki-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2019_wiki/",
    ),
    (
        "alibabaBlock-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2020_alibabaBlock/",
    ),
    (
        "tencentBlock-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2020_tencentBlock/",
    ),
    (
        "twitter-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2020_twitter/",
    ),
    (
        "metaCDN-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2022_metaCDN/",
    ),
    (
        "metaKV-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2022_metaKV/",
    ),
    (
        "metaStorage-s3-oracleGeneral",
        "https://s3.amazonaws.com/cache-datasets/index.html#cache_dataset_oracleGeneral/2022_metaStorage/",
    ),
)

S3_BUCKET_HOST = "cache-datasets.s3.amazonaws.com"
USER_AGENT = "libCacheSim-plugins-eval/1.0 (+https://github.com/cacheMon/libCacheSim)"


def list_s3_keys(prefix: str) -> list[str]:
    """List all object keys under prefix using S3 ListObjectsV2 (anonymous)."""
    keys: list[str] = []
    token: str | None = None
    while True:
        qs: list[tuple[str, str]] = [
            ("list-type", "2"),
            ("prefix", prefix),
            ("max-keys", "1000"),
        ]
        if token is not None:
            qs.append(("continuation-token", token))
        url = f"https://{S3_BUCKET_HOST}/?{urllib.parse.urlencode(qs)}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as resp:
            root = ET.fromstring(resp.read())
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0][1:]
        def q(name: str) -> str:
            return f"{{{ns}}}{name}" if ns else name

        for contents in root.findall(q("Contents")):
            key_el = contents.find(q("Key"))
            if key_el is not None and key_el.text:
                keys.append(key_el.text)
        is_trunc = root.findtext(q("IsTruncated"), default="false").lower() == "true"
        token_el = root.find(q("NextContinuationToken"))
        token = token_el.text if is_trunc and token_el is not None else None
        if not token:
            break
    return keys


def _pick_oracle_general_key(keys: list[str]) -> str | None:
    def is_oracle_general(k: str) -> bool:
        return k.endswith(".zst") and ".oracleGeneral." in k

    non_sample = sorted(
        k for k in keys if is_oracle_general(k) and "sample" not in k.lower()
    )
    if non_sample:
        return non_sample[0]
    cands = sorted(k for k in keys if is_oracle_general(k))
    return cands[0] if cands else None


def _pick_csv_key(keys: list[str]) -> str | None:
    cands = [k for k in keys if k.endswith(".csv.zst") and "sample" not in k.lower()]
    if not cands:
        cands = [k for k in keys if k.endswith(".csv.zst")]
    return sorted(cands)[0] if cands else None


@dataclass
class ResolvedWorkload:
    tag: str
    catalog_url: str
    stream_url: str
    trace_type_name: str  # TraceType enum name for messages
    trace_type_params: str | None = None


def resolve_catalog_link(tag: str, catalog_url: str) -> ResolvedWorkload | None:
    """
    Map a gen_links catalog URL to a downloadable https://cache-datasets... object.
    Returns None if no suitable trace object exists under the prefix.
    """
    # Direct object URL (twitter twr binary)
    if catalog_url.startswith(f"https://{S3_BUCKET_HOST}/") and catalog_url.endswith(
        ".zst"
    ):
        return ResolvedWorkload(
            tag,
            catalog_url,
            catalog_url,
            "TWR_TRACE",
            None,
        )

    if "#" not in catalog_url:
        return None
    fragment = catalog_url.split("#", 1)[1].strip("/")
    prefix = fragment + "/"
    try:
        keys = list_s3_keys(prefix)
    except OSError as e:
        print(f"  [skip {tag}] S3 list failed for {prefix!r}: {e}", file=sys.stderr)
        return None

    if "oracleGeneral" in prefix:
        key = _pick_oracle_general_key(keys)
        if not key:
            print(f"  [skip {tag}] no .oracleGeneral.zst under {prefix}", file=sys.stderr)
            return None
        stream = f"https://{S3_BUCKET_HOST}/{key}"
        return ResolvedWorkload(tag, catalog_url, stream, "ORACLE_GENERAL_TRACE", None)

    if "cache_dataset_txt" in prefix:
        key = _pick_csv_key(keys)
        if not key:
            print(
                f"  [skip {tag}] no .csv.zst under {prefix} (folder may hold tar/zip only)",
                file=sys.stderr,
            )
            return None
        stream = f"https://{S3_BUCKET_HOST}/{key}"
        return ResolvedWorkload(tag, catalog_url, stream, "CSV_TRACE", None)

    return None


def download_if_needed(stream_url: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(stream_url.encode()).hexdigest()[:20]
    name = stream_url.rstrip("/").split("/")[-1].split("?")[0] or "trace.bin"
    dest = cache_dir / f"{h}__{name}"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    print(f"    downloading -> {dest.name} ...", flush=True)
    req = urllib.request.Request(stream_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest


def _parse_cache_size(s: str) -> int:
    t = s.strip().lower().replace(" ", "")
    if not t:
        raise ValueError("empty cache size")
    for suffix, shift in (
        ("gib", 30),
        ("gb", 30),
        ("mib", 20),
        ("mb", 20),
        ("kib", 10),
        ("kb", 10),
    ):
        if t.endswith(suffix):
            return int(float(t[: -len(suffix)]) * (1 << shift))
    return int(t)


def load_plugin_module(plugin_path: Path):
    plugin_path = plugin_path.expanduser().resolve()
    if not plugin_path.is_file():
        raise FileNotFoundError(f"plugin file not found: {plugin_path}")
    if plugin_path.suffix != ".py":
        raise ValueError(f"expected a .py file, got {plugin_path}")
    plug_dir = str(plugin_path.parent)
    if plug_dir not in sys.path:
        sys.path.insert(0, plug_dir)
    spec = importlib.util.spec_from_file_location(
        f"_plugin_eval_{plugin_path.stem}", plugin_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load spec for {plugin_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in (
        "init_hook",
        "hit_hook",
        "miss_hook",
        "eviction_hook",
        "remove_hook",
        "free_hook",
    ):
        if not hasattr(mod, name):
            raise AttributeError(f"{plugin_path} missing required {name}()")
    return mod


def run_one(
    mod,
    *,
    cache_size: int,
    local_trace: Path,
    trace_type,
    trace_type_params: str | None,
    num_req: int | None,
    cache_name: str,
) -> tuple[float, float]:
    from libcachesim import PluginCache, TraceReader

    kw: dict = {
        "trace": str(local_trace),
        "trace_type": trace_type,
    }
    if trace_type_params:
        kw["trace_type_params"] = trace_type_params
    if num_req is not None:
        kw["num_req"] = num_req
    cache = PluginCache(
        cache_size=cache_size,
        cache_init_hook=mod.init_hook,
        cache_hit_hook=mod.hit_hook,
        cache_miss_hook=mod.miss_hook,
        cache_eviction_hook=mod.eviction_hook,
        cache_remove_hook=mod.remove_hook,
        cache_free_hook=mod.free_hook,
        cache_name=cache_name,
    )
    reader = TraceReader(**kw)
    return cache.process_trace(reader)


def main() -> int:
    default_cache_dir = Path(
        os.environ.get(
            "LIBCACHESIM_EVAL_CACHE",
            str(Path.home() / ".cache" / "libcachesim_plugin_eval"),
        )
    )

    parser = argparse.ArgumentParser(
        description="Run one Python plugin against cache-dataset catalog links (gen_links.py)."
    )
    parser.add_argument(
        "plugin",
        type=Path,
        help="Path to a single plugin .py (must define init_hook, hit_hook, ...)",
    )
    parser.add_argument(
        "--cache-size",
        type=str,
        default=str(1 << 30),
        help="Cache size in bytes or e.g. 1gb (default: 1GiB)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=default_cache_dir,
        help=f"Directory for downloaded traces (default: {default_cache_dir})",
    )
    parser.add_argument(
        "--num-req",
        type=int,
        default=None,
        help="Cap requests if TraceReader supports num_req",
    )
    parser.add_argument(
        "--only-tag",
        action="append",
        default=[],
        metavar="TAG",
        help="Only run workloads whose gen_links tag matches (repeatable)",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Print resolved stream URLs and exit (no download, no simulation)",
    )
    args = parser.parse_args()

    try:
        cache_size = _parse_cache_size(args.cache_size)
    except ValueError as e:
        print(f"error: invalid --cache-size: {e}", file=sys.stderr)
        return 1

    try:
        import libcachesim  # noqa: F401
    except ImportError:
        print("error: pip install libcachesim", file=sys.stderr)
        return 1

    from libcachesim import TraceType

    only = {t.strip() for t in args.only_tag if t.strip()}
    valid_tags = {t for t, _ in GEN_LINKS}
    if only:
        unknown = only - valid_tags
        if unknown:
            print(f"error: unknown --only-tag(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 1

    try:
        mod = load_plugin_module(args.plugin)
    except (OSError, ValueError, ImportError, AttributeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    cache_name = args.plugin.stem[:32]

    print(f"plugin:     {args.plugin.resolve()}")
    print(f"cache size: {cache_size} bytes")
    print(f"cache dir:  {args.cache_dir.resolve()}")
    print()

    errors = 0
    completed = 0
    for tag, catalog_url in GEN_LINKS:
        if only and tag not in only:
            continue
        resolved = resolve_catalog_link(tag, catalog_url)
        if resolved is None:
            continue
        if args.resolve_only:
            print(f"{tag:40} {resolved.trace_type_name}")
            print(f"  catalog: {resolved.catalog_url}")
            print(f"  stream:  {resolved.stream_url}")
            continue

        try:
            local = download_if_needed(resolved.stream_url, args.cache_dir)
        except OSError as e:
            print(f"  [fail {tag}] download: {e}", file=sys.stderr)
            errors += 1
            continue

        tt = getattr(TraceType, resolved.trace_type_name)
        try:
            req_miss, byte_miss = run_one(
                mod,
                cache_size=cache_size,
                local_trace=local,
                trace_type=tt,
                trace_type_params=resolved.trace_type_params,
                num_req=args.num_req,
                cache_name=cache_name,
            )
        except TypeError as e:
            if args.num_req is not None and "num_req" in str(e).lower():
                print(
                    "error: TraceReader does not accept num_req=; omit --num-req",
                    file=sys.stderr,
                )
                return 1
            print(f"  [fail {tag}] {e}", file=sys.stderr)
            errors += 1
        except Exception as e:  # noqa: BLE001
            print(f"  [fail {tag}] simulation: {e}", file=sys.stderr)
            errors += 1
        else:
            completed += 1
            print(
                f"{tag:40} req_miss={req_miss:.4f}  byte_miss={byte_miss:.4f}  "
                f"file={local.name}"
            )

    if args.resolve_only:
        return 0
    selected = [t for t, _ in GEN_LINKS if not only or t in only]
    if selected and completed == 0:
        print(
            "error: no successful simulation for selected workload(s)",
            file=sys.stderr,
        )
        return 1
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
