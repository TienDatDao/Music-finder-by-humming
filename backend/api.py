"""FastAPI endpoints; start with python -m backend."""

from contextlib import asynccontextmanager
from pathlib import Path
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile, Form
from backend.config import ROOT, artifacts_path
from backend.runtime import SearchService

MAX_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    app.state.search = SearchService(ROOT, artifacts=artifacts_path())
    yield


app = FastAPI(title="QbH search", lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ok', 'reference_chunks': app.state.search.index.ntotal}


@app.post('/search')
def search(file: UploadFile, input_mode: str = Form('humming')):
    suffix = Path(file.filename or 'query.wav').suffix.lower()
    if suffix not in {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.webm'}:
        raise HTTPException(400, 'Unsupported audio extension')
    try:
        with tempfile.TemporaryDirectory(prefix='qbh-query-') as folder:
            path = Path(folder) / ('query' + suffix)
            size = 0
            with path.open('wb') as output:
                while block := file.file.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_BYTES:
                        raise HTTPException(413, 'Audio exceeds 25 MB')
                    output.write(block)
            if not size:
                raise HTTPException(400, 'Empty audio file')
            # Serialize GPU inference when simultaneous queries arrive.
            with SEARCH_LOCK:
                result = app.state.search.search(path, input_mode=input_mode)
            return {'results': result.to_dict('records')}
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        file.file.close()


from threading import Lock
SEARCH_LOCK = Lock()
