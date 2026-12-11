"""Windowed benchmark for the V3 notebook using the packaged V2 references."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf

from backend.runtime import SearchService, read_pitch
from src.audio.fast_viterbi import enable_for_worker

from .dtw import prepare_references, score_references
from .v2_candidates import candidate_scores, extract_query


SAMPLE_RATE = 16_000


def window_starts(total, width, step, minimum_tail):
    if total <= width:
        return [0]
    starts = list(range(0, total - width + 1, step))
    if total - (starts[-1] + width) >= minimum_tail:
        starts.append(total - width)
    return starts


def plan_windows(data_dir, manifest, *, seconds, stride, minimum_tail):
    width, step, tail = (
        round(value * SAMPLE_RATE) for value in (seconds, stride, minimum_tail)
    )
    if not (3 * SAMPLE_RATE <= width <= 10 * SAMPLE_RATE and 0 < step <= width
            and 0 < tail <= width):
        raise ValueError("Invalid benchmark window, stride or tail length")

    root = data_dir.parents[1]
    rows = []
    for row in manifest.itertuples(index=False):
        source = (root / row.path).resolve(strict=True)
        if not source.is_relative_to(data_dir.resolve()):
            raise ValueError(f"Audio path outside test directory: {row.path}")
        info = sf.info(source)
        if (info.channels, info.samplerate, info.subtype) != (1, SAMPLE_RATE, "PCM_16"):
            raise ValueError(f"Expected 16 kHz mono PCM16: {row.path}")
        for start in window_starts(info.frames, width, step, tail):
            rows.append({
                "path": row.path, "track_id": row.track_id, "track_name": row.track_name,
                "artist": row.artist, "source": row.source, "start": start,
                "end": min(start + width, info.frames),
            })
    return pd.DataFrame(rows)


def batch_windows(windows, workers):
    by_width = defaultdict(list)
    for i, row in enumerate(windows.to_dict("records")):
        rounded_width = round((row["end"] - row["start"]) * 50 / SAMPLE_RATE)
        by_width[rounded_width].append((i, row))

    jobs = []
    for width, group in by_width.items():
        if width == 500:
            jobs.extend((len(group[i:i + 10]), group[i:i + 10])
                        for i in range(0, len(group), 10))
        else:
            jobs.append((len(group) + 4, group))

    batches = [[] for _ in range(workers)]
    loads = [0] * workers
    for weight, group in sorted(jobs, key=lambda job: -job[0]):
        worker = min(range(workers), key=loads.__getitem__)
        batches[worker].extend(group)
        loads[worker] += weight
    return [batch for batch in batches if batch]


def score_batch(batch, root, artifacts, *, stride, step_penalty, threads, use_sparse):
    import faiss
    import librosa
    import numba
    import torch

    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(1)
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    service = SearchService(root, artifacts=artifacts)
    track_ids, positions = np.unique(service.refs.track_id.to_numpy(), return_inverse=True)
    reference_ids = {f"{row.track_id}/{row.chunk_id}": index
                     for index, row in enumerate(service.refs.itertuples(index=False))}
    tensors = np.load(artifacts / "reference_tensors.npy", mmap_mode="r")
    if tensors.shape != (len(positions), 2, 500):
        raise ValueError("Reference pitches are out of sync with the FAISS references")
    prepared = prepare_references(tensors, stride=stride)
    rows = []
    original_decoder = librosa.sequence._viterbi
    try:
        if use_sparse:
            enable_for_worker()
        for i, row in batch:
            duration_sec = (row["end"] - row["start"]) / SAMPLE_RATE
            excluded_reference = None
            started = perf_counter()
            try:
                if "pitch" in row:
                    query = read_pitch(Path(root) / row["pitch"], row["pitch_duration"])
                    excluded_reference = reference_ids.get(row["source"])
                else:
                    with sf.SoundFile(Path(root) / row["path"]) as handle:
                        handle.seek(row["start"])
                        samples = handle.read(row["end"] - row["start"], dtype="int16")
                    query = extract_query(samples, SAMPLE_RATE)
            except ValueError as error:
                rows.append((i, None, None, str(error), 0.0, 0.0, 0.0))
                continue
            pitch_seconds = perf_counter() - started
            started = perf_counter()
            cnn = candidate_scores(service, query, duration_sec, positions,
                                   excluded_reference=excluded_reference)
            cnn_seconds = perf_counter() - started
            started = perf_counter()
            by_reference = score_references(query, prepared, step_penalty=step_penalty)
            if excluded_reference is not None:
                by_reference[excluded_reference] = np.inf
            dtw = np.full(len(track_ids), np.inf, dtype=np.float32)
            np.minimum.at(dtw, positions, by_reference)
            dtw_seconds = perf_counter() - started
            rows.append((i, cnn, dtw, "", pitch_seconds, cnn_seconds, dtw_seconds))
    finally:
        librosa.sequence._viterbi = original_decoder
    return rows


def track_ranks(scores, *, descending):
    scores = np.asarray(scores)
    order = np.argsort(-scores if descending else scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, scores.shape[1] + 1), order.shape), axis=1)
    return np.where(np.isfinite(scores), ranks, scores.shape[1] + 1)


def target_ranks(rank_matrix, expected):
    return rank_matrix[np.arange(len(expected)), expected]


def reciprocal_scores(ranks, offset):
    return np.where(ranks <= ranks.shape[1], 1.0 / (offset + ranks), 0.0)


def fusion_ranks(cnn, dtw, *, offset, dtw_weight):
    scores = (1 - dtw_weight) * reciprocal_scores(cnn, offset)
    scores += dtw_weight * reciprocal_scores(dtw, offset)
    return track_ranks(np.where(scores > 0, scores, -np.inf), descending=True)
