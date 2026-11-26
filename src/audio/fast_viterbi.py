"""Sparse Viterbi kernel for the installed librosa 0.11 pYIN decoder."""

import librosa
import numpy as np
from numba import njit


@njit(cache=True)
def decode(log_prob, log_initial, floor, offsets, predecessors, weights):
    steps, states = log_prob.shape
    previous = log_prob[0] + log_initial
    current = np.empty(states, dtype=np.float64)
    backtrack = np.zeros((steps, states), dtype=np.uint16)
    path = np.empty(steps, dtype=np.uint16)

    for frame in range(1, steps):
        # All omitted transitions have the same finite score in librosa.
        base = 0
        base_score = previous[0] + floor
        for src in range(1, states):
            score = previous[src] + floor
            if score > base_score:
                base, base_score = src, score
        for dst in range(states):
            best, best_score = base, base_score
            for edge in range(offsets[dst], offsets[dst + 1]):
                src = predecessors[edge]
                score = previous[src] + weights[edge]
                if score > best_score or (score == best_score and src < best):
                    best, best_score = src, score
            current[dst] = log_prob[frame, dst] + best_score
            backtrack[frame, dst] = best
        previous, current = current, previous

    path[-1] = np.argmax(previous)
    for frame in range(steps - 2, -1, -1):
        path[frame] = backtrack[frame + 1, path[frame + 1]]
    return path, previous[path[-1]:path[-1] + 1]


def sparse_viterbi(log_prob, log_trans, log_initial):
    floor = float(log_trans.min())
    target, source = np.nonzero(log_trans.T > floor)
    offsets = np.empty(log_trans.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    offsets[1:] = np.cumsum(np.bincount(target, minlength=log_trans.shape[0]))
    return decode(log_prob, log_initial, floor, offsets, source, log_trans[source, target])


def enable_for_worker():
    # Keep other librosa versions and regular preprocessing on the stock path.
    if librosa.__version__ == "0.11.0" and hasattr(librosa.sequence, "_viterbi"):
        librosa.sequence._viterbi = sparse_viterbi
