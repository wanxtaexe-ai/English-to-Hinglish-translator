#!/usr/bin/env python3
"""Inspect audited English -> Roman Hinglish dataset metadata, licenses, and reachability."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hinglish.data.schema import DATASET_REGISTRY


def probe_url(url: str, timeout: int = 6) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "hinglish-dataset-inspector"}, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return f"REACHABLE (HTTP {resp.status})"
    except urllib.error.HTTPError as exc:
        return f"REACHABLE (HTTP {exc.code})"
    except Exception as exc:
        return f"UNREACHABLE ({type(exc).__name__})"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect audited datasets, licenses, reported sizes, and live reachability."
    )
    parser.add_argument(
        "--check-network",
        action="store_true",
        help="Actively probe source URLs from the current environment.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON.",
    )
    args = parser.parse_args()

    entries = []
    for key, meta in DATASET_REGISTRY.items():
        item = meta.to_dict()
        if args.check_network:
            if meta.source_url.startswith("http"):
                item["live_reachability"] = probe_url(meta.source_url)
            else:
                item["live_reachability"] = "LOCAL_INTERNAL"
        entries.append(item)

    if args.as_json:
        print(json.dumps(entries, indent=2, ensure_ascii=False))
        return 0

    for e in entries:
        print(f"[{e['audit_status']}] {e['key']} — {e['name']}")
        print(f"  URL:       {e['source_url']}")
        print(f"  License:   {e['license']}")
        print(f"  Direction: {e['translation_direction']} | Script: {e['script_type']}")
        print(f"  Rows:      {e['reported_rows']} | Import allowed: {e['import_allowed_by_default']}")
        if "live_reachability" in e:
            print(f"  Network:   {e['live_reachability']}")
        print(f"  Notes:     {e['notes']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
