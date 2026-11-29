"""Time the Stage 3 clip-to-selection PDQ path on a fresh output directory."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from unittest.mock import patch

import av
import faiss
import psutil
import ray

import vidaforge
from vidaforge.common import strip_data_dir
from vidaforge.index import iter_parquet, write_parquet
from vidaforge.selection.context import ContextConfig, ContextOrchestrator
from vidaforge.selection.dedup import DedupConfig, DedupOrchestrator
from vidaforge.selection.dedup import orchestrator as dedup_orchestration
from vidaforge.selection.dedup.config import (
    DedupApplyConfig,
    DedupMatchConfig,
    PDQDedupConfig,
)
from vidaforge.selection.dedup.worker import DedupWorker
from vidaforge.selection.select import SelectConfig, SelectOrchestrator


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class TimedSearch:
    def __init__(self, index):
        self.index = index
        self.ntotal = index.ntotal
        self.seconds = 0.0
        self.max_result_bytes = 0
        self.max_queries = 0

    def search(self, queries, top_k):
        begin = time.perf_counter()
        result = self.index.search(queries, top_k)
        self.seconds += time.perf_counter() - begin
        self.max_queries = max(self.max_queries, len(queries))
        self.max_result_bytes = max(
            self.max_result_bytes, sum(array.nbytes for array in result)
        )
        return result


class TimedDedupWorker(DedupWorker):
    def __init__(self, *, profile_dir, **kwargs):
        super().__init__(**kwargs)
        self.profile_path = Path(profile_dir) / f"worker-{os.getpid()}.jsonl"

    def record(self, stage, begin, **details):
        event = {"stage": stage, "seconds": time.perf_counter() - begin, **details}
        with self.profile_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")

    def apply_batch(self, rows):
        begin = time.perf_counter()
        super().apply_batch(rows)
        self.record("hash", begin, clips=len(rows))

    def save_features(self, *, feature_root, shard_name):
        begin = time.perf_counter()
        super().save_features(feature_root=feature_root, shard_name=shard_name)
        self.record("write_features", begin)

    def load_features(self, *, feature_root):
        begin = time.perf_counter()
        super().load_features(feature_root=feature_root)
        index = self.deduplicators[0].faiss_hash_index
        if index is None:
            raise RuntimeError("No clip hashes were indexed")
        self.deduplicators[0].faiss_hash_index = TimedSearch(index)
        self.record("load_features_and_build_index", begin, hashes=index.ntotal)

    def find_duplicate_pairs(self, start, end):
        index = self.deduplicators[0].faiss_hash_index
        previous = index.seconds
        begin = time.perf_counter()
        pairs = super().find_duplicate_pairs(start, end)
        self.record(
            "match",
            begin,
            faiss_seconds=index.seconds - previous,
            pairs=len(pairs),
            max_faiss_queries=index.max_queries,
            max_faiss_result_bytes=index.max_result_bytes,
        )
        return pairs

    def build_duplicate_rows(self, duplicate_pairs):
        begin = time.perf_counter()
        result = super().build_duplicate_rows(duplicate_pairs)
        self.record("group", begin)
        pairs = sorted(
            duplicate_pairs, key=lambda row: (row["unit_id"], row["similar_unit_id"])
        )
        self.record("pair_digest", time.perf_counter(), sha256=digest(pairs))
        return result


class PeakRSS:
    """Sample the aggregate resident memory of the driver and its descendants."""

    def __init__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.peak = 0
        self.samples = 0

    def sample(self):
        while not self.stop.is_set():
            rss = 0
            for process in [self.process, *self.process.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak = max(self.peak, rss)
            self.samples += 1
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def clip_row(path):
    with av.open(str(path)) as media:
        video = media.streams.video[0]
        duration = (
            float(video.duration * video.time_base)
            if video.duration is not None
            else float(media.duration / av.time_base)
        )
        return {
            "clip_id": path.name,
            "clip_path": strip_data_dir(path),
            "clip_ok": 1,
            "clip_error": "",
            "has_audio": bool(media.streams.audio),
            "duration_sec": duration,
            "width": video.width,
            "height": video.height,
        }


def profile_events(profile_dir):
    times = defaultdict(float)
    stats = {
        "hashed_clips": 0,
        "indexed_hashes": 0,
        "candidate_pairs": 0,
        "max_faiss_queries": 0,
        "max_faiss_result_bytes": 0,
    }
    for file in sorted(profile_dir.glob("worker-*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            stage = event["stage"]
            if stage == "pair_digest":
                stats["pairs_sha256"] = event["sha256"]
                continue
            times[stage] += event["seconds"]
            if stage == "hash":
                stats["hashed_clips"] += event["clips"]
            elif stage == "load_features_and_build_index":
                stats["indexed_hashes"] += event["hashes"]
            elif stage == "match":
                times["faiss_search"] += event["faiss_seconds"]
                stats["candidate_pairs"] += event["pairs"]
                for field in ("max_faiss_queries", "max_faiss_result_bytes"):
                    stats[field] = max(stats[field], event[field])
    times["matching_other"] = times["match"] - times["faiss_search"]
    return dict(times), stats


def benchmark(args):
    clips = sorted(args.clips.resolve().glob("*.mp4"))
    if not clips:
        raise ValueError("Supply a directory containing MP4 clips")
    # Both clip files and generated context paths must resolve under DATA_DIR.
    args.output = args.output.resolve()
    os.environ["DATA_DIR"] = os.path.commonpath([args.clips.resolve(), args.output])
    args.output.mkdir(parents=True, exist_ok=False)
    profile_dir = args.output / "actor_timing"
    profile_dir.mkdir()
    prep_path = args.output / "clips.parquet"
    ctx_path = args.output / "context"
    dedup_path = args.output / "dedup"
    selection_path = args.output / "select"
    stages = {}
    production_dedup = dedup_orchestration.run_ray_actor_deduping

    def instrumented_dedup(**kwargs):
        kwargs["actor_cls"] = TimedDedupWorker
        for key in ("apply_actor_kwargs", "match_actor_kwargs"):
            kwargs[key] = {**kwargs[key], "profile_dir": str(profile_dir)}
        return production_dedup(**kwargs)

    with PeakRSS() as memory:
        start = time.perf_counter()
        ray.init(
            address="local",
            num_cpus=args.cpus,
            include_dashboard=False,
            object_store_memory=150 * 1024**2,
        )
        stages["ray_startup"] = time.perf_counter() - start
        pipeline_start = time.perf_counter()
        try:
            write_parquet((clip_row(path) for path in clips), prep_path)
            stages["prepare_input"] = time.perf_counter() - pipeline_start

            begin = time.perf_counter()
            context = ContextOrchestrator().build_context(
                ContextConfig(
                    prep_path,
                    args.output / "frames",
                    ctx_path,
                    "context",
                    "clips",
                    ffmpeg_bin=args.ffmpeg,
                )
            )
            stages["extract_frames"] = time.perf_counter() - begin
            if context.ok_count != len(clips):
                raise RuntimeError(
                    f"Frame extraction failed for {len(clips) - context.ok_count} clips"
                )

            begin = time.perf_counter()
            records = sorted(
                iter_parquet(ctx_path, unit="clip"), key=lambda row: row["clip_id"]
            )
            pdq_input = args.output / "pdq-input.parquet"
            # Run the PDQ-only path on every successfully decoded clip.
            write_parquet(({**row, "filter_ok": 1} for row in records), pdq_input)
            stages["context_handoff"] = time.perf_counter() - begin

            begin = time.perf_counter()
            with patch.object(
                dedup_orchestration, "run_ray_actor_deduping", instrumented_dedup
            ):
                grouped = DedupOrchestrator().dedup(
                    DedupConfig(
                        pdq_input,
                        dedup_path,
                        "dedup",
                        "context",
                        deduplicators=[PDQDedupConfig()],
                        apply=DedupApplyConfig(replicas=1, batch_size=16),
                        match=DedupMatchConfig(ray_num_cpus=args.cpus),
                    )
                )
            stages["dedup"] = time.perf_counter() - begin
            if grouped.ok_count != len(clips):
                raise RuntimeError("PDQ hashing or grouping returned failed clips")

            begin = time.perf_counter()
            selected = SelectOrchestrator().select(
                SelectConfig(
                    dedup_path,
                    selection_path,
                    "select",
                    "dedup",
                    dedup={
                        "dedup_ok": {"equals": 1, "reject_reason": "dedup_failed"},
                        "pdq": {
                            "keep_ratio": 1.0,
                            "min_keep": 1,
                            "max_keep": 1,
                            "reject_reason": "pdq_duplicate",
                        },
                    },
                )
            )
            stages["select"] = time.perf_counter() - begin
            if selected.ok_count != len(clips):
                raise RuntimeError("Selection returned failed clips")
        finally:
            pipeline_end = time.perf_counter()
            ray.shutdown()
            stages["ray_shutdown"] = time.perf_counter() - pipeline_end
        end = time.perf_counter()

    actor_times, actor_stats = profile_events(profile_dir)
    selected_rows = sorted(
        iter_parquet(selection_path, unit="clip"), key=lambda row: row["clip_id"]
    )
    decisions = [
        (
            row["clip_id"],
            json.loads(row["pdq_json"]),
            row["select_pass"],
            row["select_reject_reason"],
        )
        for row in selected_rows
    ]
    retained = [
        row["clip_id"] for row in iter_parquet(selection_path / "pass", unit="clip")
    ]
    fixture = {}
    for path in clips:
        with path.open("rb") as stream:
            fixture[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "ray": ray.__version__,
            "faiss": faiss.__version__,
            "pyav": av.__version__,
        },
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
        "config": {
            "cpus": args.cpus,
            "frame_fps": 2,
            "faiss_backend": "cpu_binary_flat",
            "top_k": 50,
        },
        "fixture_sha256": digest(fixture),
        "clips": len(clips),
        "sampled_frames": sum(
            json.loads(row["frame_json"])["sampled_frame_count"] for row in records
        ),
        "pipeline_seconds": pipeline_end - pipeline_start,
        "clips_per_second": len(clips) / (pipeline_end - pipeline_start),
        "session_seconds": end - start,
        "peak_process_tree_rss_bytes": memory.peak,
        "rss_samples": memory.samples,
        "stages": stages,
        "actor_seconds": actor_times,
        **actor_stats,
        "dedup_groups": grouped.deduplicator_match_summary,
        "decisions_sha256": digest(decisions),
        "retained_ids": retained,
        "retained_count": selected.pass_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--cpus", type=int, default=4)
    args = parser.parse_args()
    report = benchmark(args)
    (args.output / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{report['clips_per_second']:.3f} clips/s, {report['retained_count']} retained"
    )


if __name__ == "__main__":
    main()
