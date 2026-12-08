"""Native synthesis API entry point for isolated service hosts."""
import argparse
import os
from pathlib import Path
import uvicorn
from .app import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8772)
    options = parser.parse_args()
    os.environ['IMAGE2PPT_RUNTIME_JOBS_ROOT'] = str(options.root.resolve())
    uvicorn.run(create_app(root=options.root), host='127.0.0.1', port=options.port, access_log=False)


if __name__ == '__main__':
    main()
