"""Processed chunk and track index schemas and serialization."""

import csv
from pathlib import Path

import numpy as np

from .settings import CHUNKS_INDEX_CSV, DATA_DIR, PROCESSED_METADATA_CSV, TRACKS_INDEX_CSV

INDEX_FIELDS = [
    "track_id", "chunk_id", "status", "reason", "orig_duration_sec", "rms_dbfs",
    "voiced_ratio", "midi_median", "audio_path", "vocals_path", "melody_path",
    "pitch_path", "mel_path",
]
TRACK_FIELDS = [
    "track_id", "n_chunks", "n_ok", "n_rejected", "separation_mode",
    "mean_voiced_ratio", "separation_error",
]
CHUNK_PATH_FIELDS = ["audio_path", "vocals_path", "melody_path", "pitch_path", "mel_path"]


def fmt(v, nd=3):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def rel(path):
    return Path(path).relative_to(DATA_DIR).as_posix()


def processed_ready(track_ids):
    catalogs = (CHUNKS_INDEX_CSV, TRACKS_INDEX_CSV, PROCESSED_METADATA_CSV)
    if not all(path.is_file() for path in catalogs):
        return False
    for path in catalogs:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if {row["track_id"] for row in rows} != set(track_ids):
            return False
        if path == CHUNKS_INDEX_CSV:
            ok_rows = [row for row in rows if row["status"] == "ok"]
            if {row["track_id"] for row in ok_rows} != set(track_ids):
                return False
            if any(not (DATA_DIR / row[field]).is_file()
                   for row in ok_rows for field in CHUNK_PATH_FIELDS):
                return False
    return True


def write_indexes(results, tracks, sep_mode, sep_error, metadata_fields, metadata_rows):
    results.sort(key=lambda r: (r["track_id"], r["chunk_id"]))
    track_rows = []
    for t in tracks:
        rows = [r for r in results if r["track_id"] == t]
        oks = [r for r in rows if r["status"] == "ok"]
        vr = [float(r["voiced_ratio"]) for r in oks if r["voiced_ratio"] != ""]
        track_rows.append({
            "track_id": t, "n_chunks": len(rows), "n_ok": len(oks),
            "n_rejected": len(rows) - len(oks), "separation_mode": sep_mode[t],
            "mean_voiced_ratio": fmt(float(np.mean(vr))) if vr else "",
            "separation_error": sep_error.get(t, ""),
        })
    catalogs = (
        (CHUNKS_INDEX_CSV, INDEX_FIELDS, results),
        (TRACKS_INDEX_CSV, TRACK_FIELDS, track_rows),
        (PROCESSED_METADATA_CSV, metadata_fields, metadata_rows),
    )
    for path, fields, rows in catalogs:
        with path.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for path, _, _ in catalogs:
        path.with_suffix(".csv.tmp").replace(path)
