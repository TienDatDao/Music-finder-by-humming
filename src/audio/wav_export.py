"""Prepare full-length mix, vocal and melody with pitch for each saved WAV."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from data.processed.audio_io import fit_length, read_mono
from data.processed.chunk_processing import synth_melody
from data.processed.separation import load_demucs, separate_vocals
from data.processed.settings import DEFAULT_MODEL
from .feature_extractor import TARGET_SR, extract_pitch, write_pitch_csv


def write_pair(folder, stem, signal):
    if not np.isfinite(signal).all():
        raise ValueError(f"{stem}.wav có mẫu âm thanh không hợp lệ")
    peak = float(np.max(np.abs(signal)))
    if peak > 1.0:
        signal = signal / peak
    wav = folder / f"{stem}.wav"
    sf.write(wav, signal, TARGET_SR, subtype="PCM_16")

    # Measure the exported signal after conversion to PCM.
    saved, _ = sf.read(wav, dtype="float32")
    pitch = extract_pitch(saved, len(saved))
    write_pitch_csv(folder / f"{stem}.csv", pitch)
    return pitch


def export_wav(
    source: Path, output: Path, *, model_name=DEFAULT_MODEL, device="auto", progress=None,
) -> Path:
    """Read one WAV and publish a new folder containing three WAV/CSV pairs."""
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Thư mục đầu ra đã tồn tại · {output}")
    if source.suffix.lower() != ".wav" or sf.info(source).format not in {"WAV", "WAVEX", "RF64"}:
        raise ValueError("Đầu vào phải là tệp WAV")
    audio = read_mono(source)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Tệp WAV rỗng hoặc chứa mẫu âm thanh không hợp lệ")

    if progress:
        progress(f"Đang nạp Demucs ({model_name}) và tách vocal")
    try:
        model, resolved_device = load_demucs(model_name, device, announce=False)
    except SystemExit as exc:
        raise RuntimeError(str(exc)) from exc
    vocal = fit_length(separate_vocals(model, resolved_device, source), len(audio))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".wav-export-") as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        if progress:
            progress("Đang đo pitch cho audio và vocal")
        write_pair(stage, "audio", audio)
        vocal_pitch = write_pair(stage, "vocal", vocal)

        if progress:
            progress("Đang tổng hợp melody và đo pitch")
        melody = synth_melody(vocal_pitch.midi, vocal_pitch.voiced, vocal_pitch.times, len(audio))
        write_pair(stage, "melody", melody)
        stage.rename(output)
    return output
