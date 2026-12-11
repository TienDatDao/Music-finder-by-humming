"""Locations and settings used by the preprocessing pipeline."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent           # .../data
SONGS_DIR = DATA_DIR / "raw" / "songs"
CHUNKS_DIR = DATA_DIR / "raw" / "chunks"
OUT_DIR = DATA_DIR / "processed" / "songs"
CACHE_DIR = DATA_DIR / "processed" / "_cache" / "vocals"
CHUNKS_INDEX_CSV = DATA_DIR / "processed" / "chunks_index.csv"
TRACKS_INDEX_CSV = DATA_DIR / "processed" / "tracks_index.csv"
METADATA_CSV = DATA_DIR / "metadata.csv"
PROCESSED_METADATA_CSV = DATA_DIR / "processed" / "metadata.csv"
TRAIN_TRACKS_FILE = DATA_DIR.parent / "configs" / "humming_test_tracks.txt"
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# ----------------------------- Tham số -------------------------------
MIN_SEC = 3.0                  # chunk ngắn hơn bị loại
MIN_RMS_DBFS = -50.0           # chunk im lặng bị loại
PEAK_TARGET = 0.95
HIGHPASS_HZ = 40

DEFAULT_MODEL = "htdemucs"
