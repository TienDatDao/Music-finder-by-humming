"""Build FAISS from the trained checkpoint: python -m backend.build_index."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=None)
    args = parser.parse_args()
    import hashlib, json
    import faiss
    import pandas as pd
    import numpy as np
    import torch
    from backend.runtime import PitchEncoder, read_pitch
    ART=args.artifacts.resolve() if args.artifacts else ROOT/'artifacts/qbh_pitch_combined_v2'
    DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load(ART/'best.pt',map_location=DEVICE,weights_only=True)
    model=PitchEncoder(checkpoint['dim'],len(checkpoint['tracks'])).to(DEVICE)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    chunk_index=pd.read_csv(ROOT/'data/processed/chunks_index.csv')
    ref_x, refs, ref_bad = [], [], []
    for row in chunk_index[chunk_index.status == 'ok'].to_dict('records'):
        path = ROOT / 'data' / row['pitch_path']
        if not path.is_file():
            ref_bad.append({'path':str(path), 'reason':'missing'}); continue
        try:
            x = read_pitch(path,float(row['orig_duration_sec']))
            ref_x.append(x); refs.append(row)
        except ValueError as exc:
            ref_bad.append({'path':str(path),'reason':str(exc)})
    if not ref_x: raise ValueError('Cần tải data/processed/songs để xây kho tham chiếu')
    ref_x, refs = np.stack(ref_x), pd.DataFrame(refs)
    missing_tracks = set(checkpoint['tracks']) - set(refs.track_id)
    assert not missing_tracks, f'Thiếu tham chiếu cho các bài: {missing_tracks}'
    print('Reference chunks:',len(refs),'tracks:',refs.track_id.nunique(),'rejected:',len(ref_bad))

    @torch.no_grad()
    def encode_reference(x):
        return np.concatenate([model(torch.as_tensor(x[i:i+128],device=DEVICE)).cpu().numpy()
                               for i in range(0,len(x),128)]).astype('float32')
    vectors=encode_reference(ref_x)
    index=faiss.IndexFlatIP(checkpoint['dim']); index.add(vectors)
    faiss.write_index(index,str(ART/'songs.faiss'))
    refs.to_csv(ART/'references.csv',index=False)
    np.save(ART/'reference_tensors.npy',ref_x)
    (ART/'metadata.csv').write_bytes((ROOT/'data/metadata.csv').read_bytes())
    (ART/'index_manifest.json').write_text(json.dumps({
        'checkpoint_sha256':hashlib.sha256((ART/'best.pt').read_bytes()).hexdigest(),
        'reference_chunks':len(refs),'dim':checkpoint['dim']},indent=2),encoding='utf-8')
    print('Index saved:',index.ntotal,'vectors')

if __name__ == '__main__':
    main()
