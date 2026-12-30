"""Refresh predictions and serve the web app locally using only Python."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from export_web import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--skip-export', action='store_true', help='Serve the existing prediction snapshot')
    args = parser.parse_args()
    if not args.skip_export:
        export()
    directory = Path(__file__).resolve().parents[1] / 'web' / 'dist'
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        print(f'vballPredictor: http://127.0.0.1:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
