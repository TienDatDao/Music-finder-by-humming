"""Generate and publish an independently validated folder per method."""

import json
import shutil
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from .augmentation_io import (
    checked_metadata, copy_reference, digest, load_source, now, read_index, read_wave, sha256,
    source_path, write_json,
)
from .feature_extractor import TARGET_LEN, TARGET_SR, extract_pitch, read_pitch_csv, write_pitch_csv
from .transforms import METHOD_PARAMETERS, augment_waveform, contour_metrics

VERSION = "pilot-v3"
PILOT_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError)


def accepted_vocal_labels(parent, method, identity):
    """Find labels from exactly the same vocal source and augmentation settings."""
    matches = (
        "source_pitch_sha256", "source_valid_samples", "seed", "dependencies",
    )
    for folder in (parent / f"vocal_{method}", parent / method):
        receipt = folder / "variants.json"
        try:
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            reference = saved["identity"]
            if (
                reference["version"] != "full-v1" or reference["method"] != method
                or reference["source_audio_sha256"] != identity["pitch_reference_audio_sha256"]
                or any(reference[field] != identity[field] for field in matches)
            ):
                continue
            return {
                variant["parameters"][METHOD_PARAMETERS[method]]:
                    (folder / f"{variant['stem']}.csv", variant)
                for variant in saved["variants"]
            }
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {}


def render_variant(
    scratch, waveform, midi, method, value, seed, *, qc_waveform=None, cached_label=None,
):
    augmented, valid, expected, params = augment_waveform(
        waveform, midi, method, value, np.random.default_rng(seed),
    )
    wav, pitch = scratch / "candidate.wav", scratch / "candidate.csv"
    sf.write(wav, augmented, TARGET_SR, subtype="PCM_16")
    encoded = read_wave(wav)
    if np.max(np.abs(encoded)) >= 0.999 or np.any(encoded[valid:]):
        raise ValueError("clipping or nonzero padding")
    if qc_waveform is None:
        write_pitch_csv(pitch, extract_pitch(encoded, valid))
    elif cached_label is not None:
        shutil.copyfile(cached_label, pitch)
    else:
        reference, reference_valid, _, _ = augment_waveform(
            qc_waveform, midi, method, value, np.random.default_rng(seed),
        )
        if reference_valid != valid:
            raise ValueError("transformed vocal and mix do not share the same time grid")
        reference_file = scratch / "pitch_reference.wav"
        sf.write(reference_file, reference, TARGET_SR, subtype="PCM_16")
        write_pitch_csv(pitch, extract_pitch(read_wave(reference_file), valid))
    measured = read_pitch_csv(pitch, valid)
    metrics = contour_metrics(expected, measured)
    stats = {
        "parameters": params, "quality": metrics, "seed": seed,
        "valid_samples": valid, "padded_samples": TARGET_LEN - valid,
    }
    if qc_waveform is not None:
        stats["pitch_measurement"] = (
            "verified_existing_transformed_vocal_csv" if cached_label is not None
            else "aligned_transformed_vocal_stem"
        )
    if (
        metrics["within_50_cents"] < 0.80 or metrics["median_error_cents"] is None
        or metrics["median_error_cents"] > 35
    ):
        return {**stats, "reason": "contour fidelity below pilot gates"}
    return {**stats, "audio_sha256": sha256(wav), "pitch_sha256": sha256(pitch)}


def run_method(data, parent, key, method, identity, waveform, midi, *, qc_waveform=None):
    modality = identity.get("modality", "vocal")
    prefix = "" if modality == "vocal" else f"{modality}_"
    destination = parent / f"{prefix}{method}"
    if destination.resolve() != destination:
        raise ValueError("unexpected redirected method directory")
    if destination.exists():
        saved = checked_metadata(destination, identity)
        return {**saved, "status": "partial" if saved["status"] == "partial" else "reused"}

    result = {
        "key": key, "method": method, "identity": identity,
        "created_at": now(), "variants": [], "rejections": [],
    }
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=parent) as temp:
        scratch = Path(temp)
        payload = scratch / method
        payload.mkdir()
        published_hashes = set()
        vocal_labels = accepted_vocal_labels(parent, method, identity) if modality == "audio" else {}
        source_hash = identity.get("pitch_reference_audio_sha256", identity["source_audio_sha256"])
        for value in identity["candidate_values"]:
            seed = int(digest([source_hash, key, method, value, identity["seed"]])[:16], 16)
            try:
                cached = None
                if value in vocal_labels:
                    path, label = vocal_labels[value]
                    if (
                        label["seed"] == seed and path.is_file()
                        and sha256(path) == label["pitch_sha256"]
                    ):
                        cached = path
                variant = render_variant(
                    scratch, waveform, midi, method, value, seed,
                    qc_waveform=qc_waveform, cached_label=cached,
                )
            except PILOT_ERRORS as exc:
                result["rejections"].append({"value": value, "reason": str(exc)})
                continue
            if "reason" in variant or variant.get("audio_sha256") in published_hashes:
                reason = variant.get("reason", "duplicate WAV content")
                result["rejections"].append({"value": value, **variant, "reason": reason})
                continue
            stem = f"{prefix}sample_{len(result['variants']) + 1:02d}"
            for filename, suffix, field in [
                ("candidate.wav", "wav", "audio_path"), ("candidate.csv", "csv", "pitch_path"),
            ]:
                name = f"{stem}.{suffix}"
                (scratch / filename).rename(payload / name)
                variant[field] = (destination / name).relative_to(data).as_posix()
            result["variants"].append({"stem": stem, **variant})
            published_hashes.add(variant["audio_sha256"])
            if len(result["variants"]) == identity["target_count"]:
                break
        incomplete = len(result["variants"]) < identity["target_count"]
        if incomplete and (not identity["version"].startswith("full-v1") or not result["variants"]):
            return {
                **result, "status": "rejected", "reason": "not enough settings passed QC",
                "accepted_candidates": len(result["variants"]), "variants": [],
            }
        result["status"] = "partial" if incomplete else "created"
        write_json(payload / "variants.json", result)
        try:
            payload.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            saved = checked_metadata(destination, identity)
            return {**saved, "status": "partial" if saved["status"] == "partial" else "reused"}
    return result


def run_chunk(data, output, key, row, config, env, *, full=False, progress=None, modality="vocal"):
    try:
        parent = output / key
        if parent.resolve() != parent:
            raise ValueError("unexpected redirected pilot path")
        if progress:
            progress("Đọc và kiểm tra nguồn WAV/CSV")
        wav, pitch, waveform, midi = load_source(data, key, row, full=full, modality=modality)
        prefix = "" if modality == "vocal" else f"{modality}_"
        original_audio = parent / f"{prefix}original.wav"
        original_pitch = parent / f"{prefix}original.csv"
        run_version = ("full-v1" if not prefix else f"full-v1-{modality}") if full else VERSION
        source = {
            "key": key, "version": run_version, "dependencies": env, "seed": config["seed"],
            "source_audio": wav.relative_to(data).as_posix(),
            "source_pitch": pitch.relative_to(data).as_posix(),
            "source_audio_sha256": sha256(wav), "source_pitch_sha256": sha256(pitch),
            "source_valid_samples": len(waveform),
            "reference_audio": original_audio.relative_to(data).as_posix(),
            "reference_pitch": original_pitch.relative_to(data).as_posix(),
            "target_count": config["variants_per_method"],
        }
        qc_waveform = None
        if modality != "vocal":
            source["modality"] = modality
            source["pitch_origin"] = (
                "aligned_transformed_vocal_stem" if modality == "audio" else "measured_on_output"
            )
        if modality == "audio":
            reference = source_path(data, key, row, "vocals_path", "vocals.wav")
            qc_waveform = read_wave(reference)[:len(waveform)]
            source["pitch_reference_audio"] = reference.relative_to(data).as_posix()
            source["pitch_reference_audio_sha256"] = sha256(reference)
        parent.mkdir(parents=True, exist_ok=True)
        copy_reference(wav, original_audio, source["source_audio_sha256"])
        copy_reference(pitch, original_pitch, source["source_pitch_sha256"])
        if full and not np.isfinite(midi).any():
            return [{
                "key": key, "status": "skipped", "reason": "no voiced frames in the reference pitch",
                "reference_audio": source["reference_audio"], "reference_pitch": source["reference_pitch"],
            }]
    except PILOT_ERRORS as exc:
        return [{"key": key, "status": "skipped", "reason": str(exc)}]
    results = []
    for position, (method, values) in enumerate(config["methods"].items(), 1):
        identity = {**source, "method": method, "candidate_values": values}
        if progress:
            progress(f"Phương pháp {position}/{len(config['methods'])} {method} · tạo WAV và đo lại pitch")
        try:
            result = run_method(data, parent, key, method, identity, waveform, midi, qc_waveform=qc_waveform)
        except PILOT_ERRORS as exc:
            result = {"key": key, "method": method, "status": "failed", "reason": str(exc)}
        results.append(result)
        if progress:
            progress(
                f"{method} · {len(result.get('variants', []))}/{source['target_count']} mẫu lưu"
                f" · {len(result.get('rejections', []))} ứng viên loại · {result['status']}"
            )
    return results


def run_pilot(data, keys, config, workers):
    index = read_index(data, set(keys))
    output, run_dir = data / "augmented", data / "augmentation_runs"
    if output.resolve() != output or run_dir.resolve() != run_dir:
        raise ValueError("pilot output paths must stay under data")
    env = {name: version(name) for name in ("librosa", "numpy", "scipy", "soundfile", "soxr")}
    completed = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(keys))) as pool:
        jobs = {
            pool.submit(run_chunk, data, output, key, index.get(key), config, env): key
            for key in keys
        }
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                completed[key] = job.result()
            except PILOT_ERRORS as exc:
                completed[key] = [{"key": key, "status": "failed", "reason": str(exc)}]
            print(f"Processed {key}", flush=True)
    results = [result for key in keys for result in completed[key]]
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / f"{VERSION}-{uuid.uuid4().hex}.json"
    write_json(manifest, {"version": VERSION, "created_at": now(), "config": config, "results": results})
    return manifest, results
