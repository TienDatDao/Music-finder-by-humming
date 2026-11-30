"""Gradio client for the QbH backend. Run: python -m demo."""

import argparse
import os
from pathlib import Path

from src.env_file import load_env


def create_demo(api_url):
    import gradio as gr
    import pandas as pd
    import requests

    def search(audio_path, input_mode):
        if not audio_path:
            raise gr.Error('Hãy thu âm hoặc tải file audio.')
        try:
            with open(audio_path, 'rb') as stream:
                response = requests.post(
                    api_url.rstrip('/') + '/search',
                    files={'file': (Path(audio_path).name, stream)},
                    data={'input_mode':input_mode}, timeout=600,
                )
            if not response.ok:
                try:
                    detail = response.json().get('detail', response.text)
                except ValueError:
                    detail = response.text
                raise gr.Error(str(detail))
            return pd.DataFrame(response.json()['results'],
                                columns=['Song', 'Artist', 'Cosine', 'Matched chunk', 'Link'])
        except requests.RequestException as exc:
            raise gr.Error(f'Không kết nối được backend: {exc}') from exc

    return gr.Interface(
        fn=search,
        inputs=[gr.Audio(sources=['microphone', 'upload'], type='filepath', label='Ngân nga 5–10 giây'),
                gr.Dropdown(choices=[('Ngân nga / hát không nhạc nền','humming'),
                                     ('Bài hát có nhạc nền (tách vocal)','music')],
                            value='humming',label='Loại audio')],
        outputs=gr.Dataframe(label='Top 5 bài hát'),
        title='Query by Humming',
        description=('Backend lọc âm, tách vocal nếu có nhạc nền, trích pitch bằng cùng pipeline '
                     'với dữ liệu train rồi mới tìm kiếm. Điểm cosine không phải xác suất.'),
    )


def main():
    load_env(Path(__file__).with_name('.env'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-url', default=os.environ.get('QBH_API_URL', 'http://127.0.0.1:8000'))
    parser.add_argument('--host', default=os.environ.get('QBH_DEMO_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('QBH_DEMO_PORT', '7860')))
    args = parser.parse_args()
    create_demo(args.api_url).launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == '__main__':
    main()
