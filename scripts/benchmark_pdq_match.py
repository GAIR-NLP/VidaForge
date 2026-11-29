"""Profile one large PDQ match task using features from a completed pipeline run."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import time

import faiss

import vidaforge
from benchmark_pdq_pipeline import PeakRSS, TimedSearch, digest
from vidaforge.selection.dedup.config import PDQDedupConfig
from vidaforge.selection.dedup.pdq import PDQDeduplicator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path, required=True, help="PDQ feature shard root"
    )
    parser.add_argument(
        "--copies",
        type=int,
        default=48,
        help="copies of the source catalog with distinct clip IDs",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.copies < 1:
        parser.error("copies must be positive")
    faiss.omp_set_num_threads(4)
    with PeakRSS() as memory:
        dedup = PDQDeduplicator(PDQDedupConfig())
        dedup.load_features(args.features)
        source = dedup.features
        dedup.features = [
            replace(feature, clip_id=f"{copy:03d}/{feature.clip_id}")
            for copy in range(args.copies)
            for feature in source
        ]
        start = time.perf_counter()
        dedup._build_index()
        built = time.perf_counter()
        index = TimedSearch(dedup.faiss_hash_index)
        dedup.faiss_hash_index = index
        pairs = dedup.find_duplicate_pairs(0, len(dedup.features))
        matched = time.perf_counter()
        groups = dedup.build_rows(pairs)
        finished = time.perf_counter()
    report = {
        "revision": subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(vidaforge.__file__).resolve().parents[1]),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip(),
        "source_clips": len(source),
        "copies": args.copies,
        "clips": len(dedup.features),
        "hashes": index.ntotal,
        "faiss_version": faiss.__version__,
        "max_query_rows": index.max_queries,
        "faiss_result_bytes_per_call": index.max_result_bytes,
        "peak_process_tree_rss_bytes": memory.peak,
        "rss_samples": memory.samples,
        "build_seconds": built - start,
        "faiss_search_seconds": index.seconds,
        "match_seconds": matched - built,
        "group_seconds": finished - matched,
        "pairs": len(pairs),
        "groups": groups["summary"]["group_count"],
        "result_sha256": digest([pairs, groups]),
        "features_sha256": digest(
            [
                (feature.clip_id, hashlib.sha256(feature.hashes.tobytes()).hexdigest())
                for feature in source
            ]
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
