"""Launch the Movements pipe inspection application. Run `python gui.py --help`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='0', help='CUDA index (default 0), or cpu')
    parser.add_argument('--conf', type=float, default=.25, help='Detection confidence threshold (default 0.25)')
    parser.add_argument('--replay', type=Path, help='Review saved predictions.jsonl without running the model')
    parser.add_argument('--folder', type=Path, help='Use images in this folder, recursively')
    parser.add_argument('--input-list', type=Path, help='Use a JSON/JSONL list of input images')
    parser.add_argument('--playlist', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--all', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--web', action='store_true', help='Browser GUI; works without DISPLAY over SSH')
    parser.add_argument('--host', default='127.0.0.1', help='Browser server bind address')
    parser.add_argument('--port', type=int, default=8765, help='Browser server port')
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parent / 'data' / 'selected_manifest.jsonl'
    if not any((args.folder, args.input_list, args.playlist, args.replay)) and not manifest.is_file():
        parser.error('Provide B-scans with --folder, --input-list, or --replay.')
    import os
    if args.web or (sys.platform.startswith('linux') and not os.environ.get('DISPLAY')):
        if not args.web:
            print('디스플레이가 없어 브라우저 GUI로 실행합니다.', flush=True)
        from movements_runtime.web_demo import main as web_main
        return web_main(args)
    try:
        import tkinter as tk
        from movements_runtime.demo_gui import DemoApp
    except ImportError as error:
        print('GUI 모듈을 불러올 수 없습니다: '+str(error), file=sys.stderr)
        print('Ubuntu/Jetson: sudo apt-get install python3-tk fonts-nanum', file=sys.stderr)
        print('Pillow: python -m pip install pillow', file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print('GUI 화면을 열 수 없습니다: '+str(error), file=sys.stderr)
        print('Jetson/Linux의 그래픽 데스크톱 터미널에서 실행하세요. SSH만으로는 화면이 열리지 않습니다.', file=sys.stderr)
        return 1
    app = DemoApp(root, args)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
