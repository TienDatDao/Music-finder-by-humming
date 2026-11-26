"""Processed chunk and track index schemas and serialization."""

import csv
from pathlib import Path

import numpy as np

from .settings import CHUNKS_INDEX_CSV, DATA_DIR, TRACKS_INDEX_CSV

INDEX_FIELDS = [
    "track_id", "chunk_id", "status", "reason", "orig_duration_sec", "rms_dbfs",
    "voiced_ratio", "midi_median", "audio_path", "vocals_path", "melody_path",
    "pitch_path", "mel_path",
]
TRACK_FIELDS = [
    "track_id", "n_chunks", "n_ok", "n_rejected", "separation_mode",
    "mean_voiced_ratio", "separation_error",
]


def fmt(v, nd=3):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def rel(path):
    return Path(path).relative_to(DATA_DIR).as_posix()


def write_indexes(results, tracks, sep_mode, sep_error):
    results.sort(key=lambda r: (r["track_id"], r["chunk_id"]))
    with open(CHUNKS_INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(results)

    with open(TRACKS_INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRACK_FIELDS)
        w.writeheader()
        for t in tracks:
            rows = [r for r in results if r["track_id"] == t]
            oks = [r for r in rows if r["status"] == "ok"]
            vr = [float(r["voiced_ratio"]) for r in oks if r["voiced_ratio"] != ""]
            w.writerow({
                "track_id": t, "n_chunks": len(rows), "n_ok": len(oks),
                "n_rejected": len(rows) - len(oks), "separation_mode": sep_mode[t],
                "mean_voiced_ratio": fmt(float(np.mean(vr))) if vr else "",
                "separation_error": sep_error.get(t, ""),
            })
