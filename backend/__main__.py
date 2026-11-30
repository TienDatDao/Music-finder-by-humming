"""Start the API using backend/.env: python -m backend."""

import os
import uvicorn

from . import config  # Load .env before importing the API.


def main():
    uvicorn.run('backend.api:app', host=os.environ.get('QBH_HOST', '127.0.0.1'),
                port=int(os.environ.get('QBH_PORT', '8000')))


if __name__ == '__main__':
    main()
