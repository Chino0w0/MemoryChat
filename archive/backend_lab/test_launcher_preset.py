"""实验室启动只创建网页服务，测试不接触真实配置、模型或网络。"""
import builtins
import importlib.util
from pathlib import Path
import runpy
import socket
import subprocess
import sys
from unittest.mock import Mock

import pytest

from lab import __main__ as web_launcher


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('启动入口不得尝试联网或探测模型')

    monkeypatch.setattr(socket, 'create_connection', unexpected)
    monkeypatch.setattr(socket.socket, 'connect', unexpected)
    monkeypatch.setattr(socket.socket, 'connect_ex', unexpected)
    monkeypatch.setattr(socket, 'getaddrinfo', unexpected)


def test_script_imports_no_model_launcher_and_only_starts_web(monkeypatch):
    original_import = builtins.__import__

    def no_lab_model(name, *args, **kwargs):
        if name.split('.')[-1] == 'lab_model':
            pytest.fail('网页启动器不得导入 lab_model')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_lab_model)
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(subprocess, 'Popen', Mock(side_effect=AssertionError('不得另外启动模型进程')))
    spec = importlib.util.spec_from_file_location('test_web_launcher', ROOT / 'scripts' / 'start_lab.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.main()
    run.assert_called_once_with(
        [sys.executable, '-B', '-X', 'utf8', str(ROOT / 'backend' / 'lab' / 'run_local.py')], check=False,
    )


@pytest.fixture
def app_calls(monkeypatch):
    # 替换 app 工厂和 mkdir；默认库路径只作为参数记录，不实际打开或创建。
    mkdir = Mock()
    create_app = Mock()
    run = Mock()
    monkeypatch.setattr(Path, 'mkdir', mkdir)
    monkeypatch.setattr(web_launcher, 'create_app', create_app)
    monkeypatch.setattr(web_launcher.uvicorn, 'run', run)
    return create_app, run, mkdir


@pytest.mark.parametrize('entry', ['module', 'run_local'])
def test_web_entry_defaults_to_no_model_seed(monkeypatch, app_calls, entry):
    create_app, run, mkdir = app_calls
    monkeypatch.setattr(sys, 'argv', ['lab'])
    if entry == 'run_local':
        monkeypatch.setattr(sys, 'path', sys.path.copy())
        runpy.run_path(str(ROOT / 'backend' / 'lab' / 'run_local.py'), run_name='__main__')
    else:
        web_launcher.main()
    create_app.assert_called_once_with((ROOT / '.memorychat-lab' / 'trial.sqlite3').resolve(), initial_model=None)
    run.assert_called_once_with(create_app.return_value, host='127.0.0.1', port=18380, access_log=False)
    mkdir.assert_called_once_with(parents=True, exist_ok=True)


def test_explicit_local_pair_only_passes_nonsecret_seed(monkeypatch, app_calls):
    create_app, run, _ = app_calls
    path = ROOT / 'backend' / 'lab' / '.mock-only.sqlite3'
    monkeypatch.setattr(sys, 'argv', [
        'lab', '--db', str(path), '--port', '19981', '--model-url', 'http://localhost:9999', '--model', ' test-fixture ',
    ])
    web_launcher.main()
    create_app.assert_called_once_with(path.resolve(), initial_model={
        'base_url': 'http://127.0.0.1:9999/v1', 'model': 'test-fixture',
    })
    run.assert_called_once_with(create_app.return_value, host='127.0.0.1', port=19981, access_log=False)


@pytest.mark.parametrize('args', [
    ['--model', 'test-fixture'],
    ['--model-url', 'http://localhost:9999'],
    ['--model-url', 'https://models.example.invalid/v1', '--model', 'test-fixture'],
    ['--model-url', 'http://user:synthetic@127.0.0.1/v1', '--model', 'test-fixture'],
    ['--model-url', 'http://localhost:9999', '--model', ' '],
])
def test_invalid_local_overrides_never_touch_database(monkeypatch, app_calls, args):
    create_app, run, mkdir = app_calls
    monkeypatch.setattr(sys, 'argv', ['lab', *args])
    with pytest.raises(SystemExit) as error:
        web_launcher.main()
    assert error.value.code == 2
    mkdir.assert_not_called()
    create_app.assert_not_called()
    run.assert_not_called()
