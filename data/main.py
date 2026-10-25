import os
import math
import librosa
import soundfile as sf


def split_audio(audio_path: str, output_base_dir: str, chunk_duration: int = 10):
    """
    Splits an audio file into fixed-length segments and saves them into
    a directory named after the audio file (without extension).
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    output_dir = os.path.join(output_base_dir, base_name)
    os.makedirs(output_dir, exist_ok=True)

    y, sr = librosa.load(audio_path, sr=None, mono=False)

    samples_per_chunk = chunk_duration * sr
    
    total_samples = y.shape[-1]
    num_chunks = math.ceil(total_samples / samples_per_chunk)

    for i in range(num_chunks):
        start_sample = i * samples_per_chunk
        end_sample = min((i + 1) * samples_per_chunk, total_samples)

        chunk_data = y[..., start_sample:end_sample]

        chunk_filename = f"chunk_{i + 1:02d}.wav"
        output_file_path = os.path.join(output_dir, chunk_filename)

        if chunk_data.ndim > 1:
            data_to_write = chunk_data.T
        else:
            data_to_write = chunk_data

        sf.write(output_file_path, data_to_write, sr)
        print(f"Saved: {output_file_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    songs_dir = os.path.normpath(os.path.join(script_dir, "..", "data", "raw", "songs"))
    chunks_dir = os.path.normpath(os.path.join(script_dir, "..", "data", "raw", "chunks"))
    
    # Supported audio extensions
    supported_extensions = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

    audio_files = [
        os.path.join(songs_dir, f)
        for f in os.listdir(songs_dir)
        if f.lower().endswith(supported_extensions)
    ]
    # Find all audio files in the songs directory
    if not audio_files:
        print(f"No audio files found in: {songs_dir}")
        return

    print(f"Found {len(audio_files)} audio file(s) to process.\n")

    for index, audio_path in enumerate(audio_files, start=1):
        filename = os.path.basename(audio_path)
        print(f"[{index}/{len(audio_files)}] Processing: {filename}")
        
        try:
            split_audio(audio_path, output_base_dir=chunks_dir, chunk_duration=10)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
