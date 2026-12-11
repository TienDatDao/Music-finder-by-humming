"""Constrained subsequence DTW for V2's relative pitch and voicing tensors."""

import warnings
from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@dataclass(frozen=True)
class PreparedReferences:
    pitches: np.ndarray
    lengths: np.ndarray
    stride: int


def _downsample(tensors, stride):
    tensors = np.asarray(tensors, dtype=np.float32)
    if tensors.ndim != 3 or tensors.shape[1] != 2 or not tensors.shape[0] or not tensors.shape[2]:
        raise ValueError("Expected pitch tensors with shape (clips, 2, frames).")
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("DTW stride must be a positive integer.")

    pitch = tensors[:, 0] * 12
    voiced = (tensors[:, 1] > 0.5) & np.isfinite(pitch)
    padded = np.pad(np.where(voiced, pitch, np.nan), ((0, 0), (0, (-pitch.shape[1]) % stride)),
                    constant_values=np.nan)
    blocks = padded.reshape(len(tensors), -1, stride)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        reduced = np.nanmedian(blocks, axis=-1)
    reduced[(np.isfinite(blocks).sum(axis=-1) * 2) < stride] = np.nan

    lengths = np.zeros(len(tensors), dtype=np.int32)
    pitches = np.full_like(reduced, np.nan)
    for index, contour in enumerate(reduced):
        valid = np.isfinite(contour)
        positions = np.flatnonzero(valid)
        if positions.size < 4:
            continue
        start, stop = positions[0], positions[-1] + 1
        lengths[index] = stop - start
        pitches[index, :lengths[index]] = contour[start:stop] - np.median(contour[valid])
    return pitches, lengths


def prepare_references(tensors, stride=4):
    """Downsample contours once, trimming outer silence and centering voiced pitch."""
    pitches, lengths = _downsample(tensors, stride)
    return PreparedReferences(pitches=pitches, lengths=lengths, stride=stride)


@njit(cache=True, inline="always")
def _frame_cost(left, right):
    if np.isnan(left):
        return 0.03 if np.isnan(right) else 0.8
    if np.isnan(right):
        return 0.8
    return min(abs(left - right) * 0.25, 1.0)


@njit(cache=True)
def _align(query, target, step_penalty):
    width = len(target)
    older = np.full(width + 1, np.inf)
    previous = np.zeros(width + 1)
    current = np.empty(width + 1)
    for i in range(len(query)):
        current[0] = np.inf
        for j in range(1, width + 1):
            local = _frame_cost(query[i], target[j - 1])
            best = previous[j - 1] + local
            if j >= 2:
                # A stretched frame accounts for both target positions.
                stretched = previous[j - 2] + 0.5 * (local + _frame_cost(query[i], target[j - 2]))
                best = min(best, stretched + step_penalty)
            if i >= 1:
                # A compressed step still pays for both query frames.
                compressed = older[j - 1] + local + _frame_cost(query[i - 1], target[j - 1])
                best = min(best, compressed + step_penalty)
            current[j] = best
        older, previous, current = previous, current, older
    return np.min(previous[1:]) / len(query)


@njit(cache=True, parallel=True)
def _score_all(query, pitches, lengths, step_penalty):
    distances = np.full(len(lengths), np.inf)
    for index in prange(len(lengths)):
        length = lengths[index]
        if length >= 4 and length * 2 >= len(query):
            distances[index] = _align(query, pitches[index, :length], step_penalty)
    return distances


def score_references(query, prepared, *, step_penalty=0.06):
    """Score one query against every reference segment. Lower distance is better."""
    if not np.isfinite(step_penalty) or step_penalty < 0:
        raise ValueError("DTW step penalty must be finite and nonnegative.")
    pitch, lengths = _downsample(np.asarray(query)[None], prepared.stride)
    length = lengths[0]
    if length == 0:
        return np.full(len(prepared.lengths), np.inf)
    return _score_all(pitch[0, :length], prepared.pitches, prepared.lengths, step_penalty)
