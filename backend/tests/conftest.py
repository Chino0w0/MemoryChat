"""测试收集也不准打开真实聊天库；此保护只装在 pytest 进程内。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest


def pytest_configure(config):
    data_dir = Path(__file__).resolve().parents[1] / 'data'
    configured = os.getenv('MEMORYCHAT_DB_PATH')
    protected = Path(configured).resolve() if configured else None

    def guard(event, args):
        if event != 'sqlite3.connect' or not args or args[0] == ':memory:':
            return
        name = os.fsdecode(args[0])
        if name.startswith('file:'):
            uri = urlsplit(name)
            if uri.path == ':memory:':
                return
            name = url2pathname(('//' + uri.netloc if uri.netloc else '') + uri.path)
        candidate = Path(name).resolve()
        if candidate.is_relative_to(data_dir) or candidate == protected:
            raise PermissionError('测试禁止连接应用数据库。请显式传入 tmp_path 下的新文件。')

    sys.addaudithook(guard)


@pytest.fixture(scope='session')
def fixture_gate_weights(tmp_path_factory):
    # 测试明确训练自己的夹具；干净检出也不依赖可能属于使用者的权重。
    from ml.memory_gate import MemoryGateClassifier
    artifact = tmp_path_factory.mktemp('fixture-gate') / 'gate.joblib'
    MemoryGateClassifier().save(artifact)
    return artifact


@pytest.fixture(autouse=True)
def isolate_gate(monkeypatch, fixture_gate_weights):
    monkeypatch.setenv('MEMORYCHAT_GATE_MODEL_PATH', str(fixture_gate_weights))
