"""在仓库根目录运行：python backend/lab/run_local.py（或在 backend 中 python -m lab）。"""
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .model import local_url

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description='MemoryChat 本地记忆实验室，仅监听本机。')
    parser.add_argument('--db', type=Path, default=ROOT / '.memorychat-lab' / 'trial.sqlite3')
    parser.add_argument('--port', type=int, default=18380)
    parser.add_argument('--model-url', default=None, help='可选：显式写入本地模型地址，不会探测或启动模型。')
    parser.add_argument('--model', default=None, help='可选：与 --model-url 同时提供，仅写入非 secret 的初始模型名。')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口必须在 1–65535 之间。')
    if (args.model_url is None) != (args.model is None):
        parser.error('--model-url 与 --model 必须同时提供，且默认不配置模型。')
    db = args.db.resolve()
    production_data = ROOT / 'backend' / 'data'
    if db.is_relative_to(production_data.resolve()):
        parser.error('试用库不能放在正式应用的数据目录。')
    initial = None
    if args.model_url is not None and args.model is not None:
        model = args.model.strip()
        if not 1 <= len(model) <= 200:
            parser.error('--model 必须是 1–200 字符的模型名。')
        try:
            url = local_url(args.model_url)
        except ValueError:
            parser.error('--model-url 必须是无凭据的本机 /v1 地址。')
        initial = {'base_url': url, 'model': model}
    db.parent.mkdir(parents=True, exist_ok=True)
    app = create_app(db, initial_model=initial)
    uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
