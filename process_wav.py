"""Export three WAV and pitch CSV pairs from one WAV file."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import gettempdir

from data.processed.settings import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Tách vocal, tạo melody và xuất pitch từ một file WAV.")
    parser.add_argument("input", type=Path, metavar="INPUT.wav", help="Tệp WAV nguồn")
    parser.add_argument(
        "-o", "--output-dir", type=Path, help="Thư mục đầu ra mới. Mặc định nằm cạnh WAV nguồn.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model Demucs (mặc định {DEFAULT_MODEL})")
    args = parser.parse_args()
    destination = args.output_dir or args.input.with_name(f"{args.input.stem}_processed")

    # Numba needs a writable cache even when the Python installation is read-only.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(gettempdir()) / "music-finder-numba"))
    from src.audio.fast_viterbi import enable_for_worker
    from src.audio.wav_export import export_wav

    try:
        enable_for_worker()
        output = export_wav(
            args.input, destination, model_name=args.model, device=args.device,
            progress=lambda message: print(message, flush=True),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Lỗi xử lý WAV · {exc}\n")
    print(f"Đã lưu 3 cặp WAV–CSV tại {output}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
