"""Prepare once before parallel workers; never mutate the original archive directory."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from cache_io import save_cache, sha256, synthetic_data

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import dcn_project as core  # noqa: E402 -- script lives two levels below the frozen core


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="Read-only directory containing ml-1m.zip")
    parser.add_argument("--output", type=Path, required=True, help="New immutable cache directory")
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--synthetic", action="store_true", help="192 fake rows; marks cache SMOKE_ONLY")
    parser.add_argument("--max-rows", type=int, help="Explicit smoke subset, at most 1000 rows")
    args = parser.parse_args(argv)
    if args.max_rows is not None and not 20 <= args.max_rows <= 1000:
        parser.error("--max-rows is smoke-only and must be 20..1000")
    if args.synthetic and args.max_rows is not None:
        parser.error("Use either --synthetic or --max-rows")
    archive = args.source_root / "ml-1m.zip" if args.source_root else None
    if not args.synthetic and (archive is None or not archive.is_file()):
        parser.error("--source-root must contain an existing ml-1m.zip; downloads are disabled")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.synthetic:
        metadata = save_cache(synthetic_data(args.split_seed), args.output, core_sha256=sha256(ROOT / "dcn_project.py"))
    else:
        # core.prepare_data writes a prepared subdirectory; isolate those writes inside
        # this new cache, then remove staging before publishing SUCCESS.
        with tempfile.TemporaryDirectory(prefix="prepare_", dir=args.output) as temporary:
            staging = Path(temporary)
            shutil.copyfile(archive, staging / "ml-1m.zip")
            data = core.prepare_data(staging, split_seed=args.split_seed, max_rows=args.max_rows)
            metadata = save_cache(data, args.output, core_sha256=sha256(ROOT / "dcn_project.py"), vocab_source=data["directory"] / "vocab.json")
    print(json.dumps({"cache": str(args.output.resolve()), **metadata}, indent=2))


if __name__ == "__main__":
    main()
