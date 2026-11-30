from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

LENGTH, EMBED_DIM, MIN_VOICED = 500, 128, 25

def pitch_tensor(times, midi, voiced, duration=10.0):
    times, midi, voiced = np.asarray(times), np.asarray(midi), np.asarray(voiced, bool)
    keep = np.isfinite(times)
    times, midi, voiced = times[keep], midi[keep], voiced[keep]
    if not len(times):
        raise ValueError('Không có khung pitch')
    order = np.argsort(times)
    times, midi, voiced = times[order], midi[order], voiced[order]
    grid = np.arange(LENGTH) / 50.0
    idx = np.searchsorted(times, grid)
    right = np.clip(idx, 0, len(times)-1)
    left = np.clip(idx-1, 0, len(times)-1)
    nearest = np.where(abs(times[left]-grid) <= abs(times[right]-grid), left, right)
    valid = voiced[nearest] & np.isfinite(midi[nearest]) & (grid < duration)
    valid &= (grid <= times[-1] + .011)
    if valid.sum() < MIN_VOICED:
        raise ValueError('Quá ít khung có cao độ hợp lệ')
    p = np.zeros(LENGTH, np.float32)
    values = midi[nearest][valid]
    p[valid] = np.clip((values - np.median(values)) / 12., -3., 3.)
    return np.stack([p, valid.astype(np.float32)])


def read_pitch(path, duration=10.):
    df = pd.read_csv(path)
    midi_col = 'midi' if 'midi' in df else 'f0_midi'
    return pitch_tensor(df.time_sec.to_numpy(float), df[midi_col].to_numpy(float),
                        df.voiced.fillna(0).to_numpy() == 1, duration)


class PitchEncoder(nn.Module):
    def __init__(self, dim=128, n_tracks=30):
        super().__init__()
        layers = []
        for cin, cout in ((2,32),(32,64),(64,128)):
            layers += [nn.Conv1d(cin,cout,5,stride=2,padding=2),
                       nn.GroupNorm(8,cout), nn.ReLU()]
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                     nn.Linear(128*8,dim))
        self.classifier = nn.Linear(dim,n_tracks)
    def forward(self, x):
        return F.normalize(self.encoder(x), dim=1)



class SearchService:
    """Load frozen artifacts and search without any training state."""
    def __init__(self, root, artifacts=None):
        import faiss
        self.root = Path(root)
        self.art = Path(artifacts) if artifacts else self.root/'artifacts/qbh_pitch_combined_v2'
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(self.art/'best.pt',map_location=self.device,weights_only=True)
        self.model = PitchEncoder(ckpt['dim'],len(ckpt['tracks'])).to(self.device)
        self.model.load_state_dict(ckpt['state_dict']); self.model.eval()
        self.index = faiss.read_index(str(self.art/'songs.faiss'))
        self.refs = pd.read_csv(self.art/'references.csv')
        metadata_path = self.art/'metadata.csv'
        if not metadata_path.is_file():
            metadata_path = self.root/'data/metadata.csv'  # Older artifact bundles.
        self.metadata = pd.read_csv(metadata_path).set_index('track_id')
        if self.index.ntotal != len(self.refs): raise ValueError('Index/metadata size mismatch')
        manifest = __import__('json').loads((self.art/'index_manifest.json').read_text())
        import hashlib
        if manifest['checkpoint_sha256'] != hashlib.sha256((self.art/'best.pt').read_bytes()).hexdigest():
            raise ValueError('Checkpoint changed. Rebuild the FAISS index.')
        self._window_cache = {}
        self._reference_tensors = None
        self._demucs = None

    def duration_index(self, seconds):
        """Match the padding/position distribution of short queries without retraining."""
        import faiss
        width = min(LENGTH, max(150, int(round(seconds * 50))))
        if width == LENGTH:
            return self.index, np.arange(len(self.refs))
        if width in self._window_cache:
            return self._window_cache[width]
        if self._reference_tensors is None:
            tensor_path = self.art/'reference_tensors.npy'
            if tensor_path.is_file():
                self._reference_tensors = np.load(tensor_path, mmap_mode='r')
            else:
                self._reference_tensors = np.stack([
                    read_pitch(self.root/'data'/r.pitch_path, float(r.orig_duration_sec))
                    for r in self.refs.itertuples()
                ])
            if self._reference_tensors.shape != (len(self.refs), 2, LENGTH):
                raise ValueError('Reference tensors do not match the FAISS index.')
        windows, owners = [], []
        starts = sorted(set([*range(0, LENGTH-width+1, 50), LENGTH-width]))
        for owner, ref in enumerate(self._reference_tensors):
            for start in starts:
                window = np.zeros_like(ref)
                window[:, :width] = ref[:, start:start+width]
                valid = window[1] > .5
                if valid.sum() < MIN_VOICED:
                    continue
                window[0, valid] -= np.median(window[0, valid])
                windows.append(window); owners.append(owner)
        if not windows:
            raise ValueError('No reference windows with sufficient pitch.')
        vectors = np.concatenate([self.encode(np.stack(windows[i:i+128]))
                                  for i in range(0,len(windows),128)])
        index = faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors)
        result = (index, np.asarray(owners))
        if len(self._window_cache) >= 4:
            self._window_cache.pop(next(iter(self._window_cache)))
        self._window_cache[width] = result
        return result

    @torch.no_grad()
    def encode(self, x):
        return self.model(torch.as_tensor(x,device=self.device)).cpu().numpy().astype('float32')

    def search(self, audio_path, input_mode='humming'):
        import librosa
        import soundfile as sf
        from data.processed.audio_io import preprocess_signal
        from data.processed.settings import MIN_RMS_DBFS
        from src.audio.feature_extractor import extract_pitch
        if not audio_path: raise ValueError('Record or upload audio first.')
        sr = 16000
        if input_mode not in {'humming', 'music'}:
            raise ValueError('Input mode must be humming or music.')
        # Preserve stereo for Demucs, as in corpus preprocessing.
        y, input_sr = librosa.load(audio_path,
                                   sr=sr if input_mode == 'humming' else None,
                                   mono=input_mode == 'humming',duration=30.)
        if y.shape[-1] < 3*input_sr: raise ValueError('At least 3 seconds of audio required.')
        if not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-5:
            raise ValueError('Silent or invalid audio.')
        if input_mode == 'music':
            import tempfile
            from data.processed.separation import load_demucs, separate_vocals
            if self._demucs is None:
                try:
                    self._demucs = load_demucs('htdemucs', str(self.device), announce=False)
                except SystemExit as exc:
                    raise RuntimeError('Music mode requires Demucs: pip install demucs') from exc
            with tempfile.TemporaryDirectory(prefix='qbh-vocal-') as folder:
                path = Path(folder)/'mix.wav'
                sf.write(path,y.T if y.ndim == 2 else y,input_sr,subtype='FLOAT')
                y = separate_vocals(*self._demucs,path)
        y = preprocess_signal(np.asarray(y,dtype=np.float32))
        if not np.isfinite(y).all():
            raise ValueError('Invalid audio after cleaning.')
        rms_db = 20*np.log10(np.sqrt(np.mean(y.astype(np.float64)**2)) + 1e-12)
        if rms_db < MIN_RMS_DBFS:
            raise ValueError('Audio is too quiet after cleaning.')
        trimmed, span = librosa.effects.trim(y,top_db=35)
        # Augmentation CSVs were extracted at the WAV's own level. Raising
        # every query to a 0.95 peak changes the pYIN voiced mask and can
        # move an exact augmented example away from its reference contour.
        peak = float(np.max(np.abs(y)))
        if peak < .1:
            y = y * (.1 / peak)
        # Corpus pitch keeps the original ten-second time axis. Trimming a
        # quiet lead-in shifts every pitch frame and breaks exact-source
        # matching, so search the original timing as well as a trimmed view.
        waveforms = [y]
        if len(y) > 10*sr and len(trimmed) >= 3*sr and (span[0] >= sr or len(y)-span[1] >= 2*sr):
            waveforms.append(y[span[0]:span[1]])
        queries=[]
        durations=[]
        for waveform in waveforms:
            if len(waveform) <= 10*sr:
                starts = [0]
            else:
                starts = list(range(0,len(waveform)-10*sr+1,5*sr))
                final_start = len(waveform)-10*sr
                if starts[-1] != final_start:
                    starts.append(final_start)
            for start in starts:
                chunk=waveform[start:start+10*sr]
                if len(chunk)<3*sr: continue
                # Training CSVs are extracted from ten-second waveforms;
                # shorter final windows are padded on the right.
                padded=np.pad(chunk,(0,10*sr-len(chunk)))
                frames=extract_pitch(padded,len(chunk))
                try:
                    queries.append(pitch_tensor(frames.times,frames.midi,frames.voiced,len(chunk)/sr))
                    durations.append(len(chunk)/sr)
                except ValueError: continue
        if not queries: raise ValueError('Not enough valid pitch. Try humming clearly.')
        best={}
        for vector, duration in zip(self.encode(np.stack(queries)), durations):
            index, owners = self.duration_index(duration)
            scores, positions = index.search(vector[None],index.ntotal)
            ds, ids = scores[0], positions[0]
            for score,pos in zip(ds,ids):
                if pos<0: continue
                row=self.refs.iloc[int(owners[pos])]; track=row.track_id
                if track not in best or float(score)>best[track][0]:
                    best[track]=(float(score),row.chunk_id)
        output=[]
        for track,(score,chunk) in sorted(best.items(),key=lambda item:-item[1][0])[:5]:
            info=self.metadata.loc[track]
            output.append([info.track_name,info.artist,round(score,4),chunk,info.track_url])
        return pd.DataFrame(output,columns=['Song','Artist','Cosine','Matched chunk','Link'])
