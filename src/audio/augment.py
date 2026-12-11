"""Build paired WAV/pitch augmentations for a pilot or the full corpus."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .augmentation_batch import run_pilot
from .augmentation_full import run_full
from .augmentation_io import MODALITY_SOURCES, load_source, read_index
from .feature_extractor import TARGET_SR
from .transforms import METHOD_PARAMETERS

ROOT = Path(__file__).resolve().parents[2]
MAX_CHUNKS = 4
CHUNK_KEY = re.compile(r"[A-Za-z0-9_-]+/chunk_[0-9]+")

METHOD_LIMITS = {
    "pitch_shift": (-5, 5, 0),
    "time_stretch": (0.82, 1.28, 1),
    "gain": (-14, 3, 0),
    "gaussian_noise": (13, 50, None),
    "ambient_noise": (14, 50, None),
    "microphone_eq": (1700, 7800, None),
    "dynamic_compression": (1.05, 4.8, None),
    "room_reverb": (0.01, 0.40, None),
}


def validate_keys(keys):
    keys = list(dict.fromkeys(keys))
    if not 1 <= len(keys) <= MAX_CHUNKS or any(not CHUNK_KEY.fullmatch(key) for key in keys):
        raise ValueError(f"provide 1–{MAX_CHUNKS} explicit TRACK_ID/chunk_NN selections")
    return keys


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.keys() != {"seed", "variants_per_method", "methods"}:
        raise ValueError("config must contain seed, variants_per_method and methods")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    count = config["variants_per_method"]
    if type(count) is not int or count not in (3, 4, 6):
        raise ValueError("variants_per_method must be 3, 4 or 6")
    methods = config["methods"]
    if not isinstance(methods, dict) or not methods or methods.keys() - METHOD_PARAMETERS.keys():
        raise ValueError("methods must contain supported transforms and their candidate values")
    for method, values in methods.items():
        low, high, neutral = METHOD_LIMITS[method]
        if not isinstance(values, list) or len(values) < count or any(
            type(value) not in (int, float) or not low <= value <= high or value == neutral
            for value in values
        ) or len(set(values)) != len(values):
            raise ValueError(f"{method} requires at least {count} distinct settings in [{low}, {high}]")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--chunk", action="append", metavar="TRACK_ID/CHUNK_ID")
    selection.add_argument("--all", action="store_true", help="Duyệt toàn bộ chỉ mục và lưu checkpoint.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--modality", choices=MODALITY_SOURCES, default="vocal")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without creating files.")
    args = parser.parse_args()
    try:
        default = "augmentation_full.json" if args.all else "augmentation.json"
        config = load_config(args.config or ROOT / "configs" / default)
        data = ROOT / "data"
        if args.all:
            index = read_index(data)
            if any(not CHUNK_KEY.fullmatch(key) for key in index):
                raise ValueError("Chỉ mục chứa track/chunk ID không hợp lệ.")
            if args.dry_run:
                tracks = len({row["track_id"] for row in index.values()})
                valid = sum(row["status"] == "ok" for row in index.values())
                print(f"{tracks} bài · {len(index)} chunk · {valid} dòng có trạng thái ok")
                print(f"{len(config['methods'])} phương pháp × {config['variants_per_method']} mẫu mỗi chunk")
                return 0
            return run_full(data, index, config, args.workers, modality=args.modality)

        if args.modality != "vocal":
            parser.error("--modality audio or melody requires --all")
        keys = validate_keys(args.chunk)
        if args.dry_run:
            index = read_index(data, set(keys))
            for key in keys:
                _, _, waveform, midi = load_source(data, key, index.get(key))
                print(f"{key}: ready ({len(waveform) / TARGET_SR:.3f} s, {np.isfinite(midi).sum()} voiced frames)")
            return 0

        manifest, results = run_pilot(data, keys, config, args.workers)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))

    for result in results:
        detail = result.get("reason") or f"{len(result['variants'])} pairs"
        print(f"{result['key']} {result.get('method', '')}: {result['status']} {detail}")
    print(f"Manifest: {manifest}")
    return int(any(result["status"] not in {"created", "reused"} for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
