"""本地记忆实验室启动器：默认只启动网页，不探测或启动模型。"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WEB = 'http://127.0.0.1:18380/'


def main():
    print('浏览器打开 ' + WEB + '。本次仅启动网页；本地模型需由用户另行启动或在页面中指定。', flush=True)
    command = [sys.executable, '-B', '-X', 'utf8', str(ROOT / 'backend' / 'lab' / 'run_local.py')]
    try:
        result = subprocess.run(command, check=False)
    except KeyboardInterrupt:
        return
    if result.returncode not in (0, 130):
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
