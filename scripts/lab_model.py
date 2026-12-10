r"""Windows x64 CPU 本地推理实验。以下命令在仓库根目录运行（需要 Python 3.11+）。

新机：先运行 `python -B scripts/lab_model.py download`，再运行
`python -B scripts/lab_model.py prepare`。download 使用 curl.exe 从固定官方
HTTPS 地址下载；默认直连，下载中断后用原命令重试，服务端支持 Range 时从
`.part` 续传。已完成的工件通过大小和 SHA-256 校验后直接复用，不重新下载。
离线复用时，将下面两个完整文件复制到 `.memorychat-lab/runtime/`，直接运行
prepare；它会再次校验大小、SHA-256 和 GGUF 文件头，然后解压便携运行时。
若校验失败，脚本不会自动覆盖现有文件；请检查报错所指的文件再重新准备。

llama-b12932-bin-win-cpu-x64.zip
  SHA-256: 08aab4545871d71af4ab893d04195be01fa3345c7de1bcbeb98a0c65d8b087ff
qwen3-4b-instruct-2507-q4_K_M.gguf
  SHA-256: 85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9

交互使用：运行 `python -B scripts/lab_model.py serve`，保持该终端运行；
在另一终端运行 `python -B scripts/lab_model.py smoke`。在 serve 终端按 Ctrl+C
停止本次启动的服务。start 仅适用于允许子进程脱离命令生命周期的环境。

FastCtx 托管：prepare 后，用 run_background 在仓库根目录运行以下 Bash 命令：
  cd .memorychat-lab/runtime/llama-b12932-cpu && \
  exec ./llama-server.exe --model ../qwen3-4b-instruct-2507-q4_K_M.gguf \
    --alias memorychat-local --host 127.0.0.1 --port 18381 --ctx-size 8192 \
    --parallel 1 --n-gpu-layers 0 --threads 8 --jinja --no-ui
用 job_output 查看返回的 job ID；仅在明确要停止时，用同一 ID 调用 job_kill。
重启时重新运行 run_background 并记录新 ID。没有按端口杀进程的 stop 子命令，
停止作业也不会删除工件。API 未设密钥，仅限回环使用，不要改成公网绑定。
"""
import argparse
import hashlib
import http.client
import json
import os
import socket
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / '.memorychat-lab' / 'runtime'
HOST, PORT, ALIAS = '127.0.0.1', 18381, 'memorychat-local'
RELEASE = 'b12932'
ZIP_NAME = f'llama-{RELEASE}-bin-win-cpu-x64.zip'
MODEL_NAME = 'qwen3-4b-instruct-2507-q4_K_M.gguf'
MODEL_DIGEST = '85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9'
ARTIFACTS = (
    (ZIP_NAME, ZIP_NAME + '.part', 25_569_457,
     '08aab4545871d71af4ab893d04195be01fa3345c7de1bcbeb98a0c65d8b087ff',
     f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ZIP_NAME}'),
    (MODEL_NAME, 'qwen3-4b-instruct-2507-q4_K_M.ollama.part', 2_497_280_480, MODEL_DIGEST,
     f'https://registry.ollama.com/v2/library/qwen3/blobs/sha256:{MODEL_DIGEST}'),
)


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, partial, size, digest, url in ARTIFACTS:
        target = ROOT / partial
        if not (ROOT / name).is_file() and not (target.is_file() and target.stat().st_size == size):
            # 中断保留 .part；下次对同一个固定官方资产继续下载。
            subprocess.run(['curl.exe', '--disable', '--noproxy', '*', '--fail', '--location',
                            '--http1.1', '--proto', '=https', '--proto-redir', '=https',
                            '--connect-timeout', '10', '--max-time', '1800', '--continue-at', '-',
                            '--output', str(target), url], check=True, timeout=1810)
        verified(name, partial, size, digest)



def verified(name, partial, size, digest):
    final = ROOT / name
    source = final if final.is_file() else ROOT / partial
    if source.stat().st_size != size:
        raise ValueError(f'{source.name}: unexpected download size')
    with source.open('rb') as artifact:
        actual = hashlib.file_digest(artifact, 'sha256').hexdigest()
    if actual != digest:
        raise ValueError(f'{source.name}: SHA-256 mismatch')
    if source != final:
        source.rename(final)
    print(f'{final.name}: SHA-256 {actual}', flush=True)
    return final


def request(path, payload=None):
    # 固定回环直连，不读取代理配置、不跟随重定向。
    conn = http.client.HTTPConnection(HOST, PORT, timeout=60 if payload else 2)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode() if payload else None
        conn.request('POST' if payload else 'GET', path, body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{path}: HTTP {response.status}')
        return json.load(response)
    finally:
        conn.close()


def model_info():
    return next(model for model in request('/v1/models')['data'] if model['id'] == ALIAS)


def prepare():
    archive, model = (verified(*artifact[:4]) for artifact in ARTIFACTS)
    with model.open('rb') as data:
        if data.read(4) != b'GGUF':
            raise ValueError('Invalid GGUF header')
    base = ROOT / 'llama-b12932-cpu'
    base.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        if any(not (base / entry).resolve().is_relative_to(base.resolve()) for entry in bundle.namelist()):
            raise ValueError('Unsafe archive entry')
        bundle.extractall(base)
    return base, model


def start(hold=False):
    # 不替换或关闭占用目标端口的现有进程。
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind((HOST, PORT))
    base, model = prepare()
    threads = str(min(8, max(1, (os.cpu_count() or 2) // 2)))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('LLAMA_ARG_', 'GGML_'))}
    log_path = ROOT / 'llama-server.log'
    with log_path.open('ab') as log:
        child = subprocess.Popen(
            [str(base / 'llama-server.exe'), '--model', str(model), '--alias', ALIAS, '--host', HOST,
             '--port', str(PORT), '--ctx-size', '8192', '--parallel', '1', '--n-gpu-layers', '0',
             '--threads', threads, '--jinja', '--no-ui'],
            cwd=base, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    try:
        deadline = time.monotonic() + 70
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(f'llama-server exited ({child.returncode}); see {log_path}')
            try:
                request('/health')
                info = model_info()
            except (OSError, ValueError, RuntimeError, StopIteration):
                time.sleep(0.75)
            else:
                print(json.dumps({'pid': child.pid, 'host': HOST, 'port': PORT, 'model': info}))
                if hold:
                    code = child.wait()
                    if code:
                        raise SystemExit(code)
                    return
                return child
        raise RuntimeError(f'llama-server PID {child.pid} not ready; see {log_path}')
    except KeyboardInterrupt:
        # 只停止本次启动并持有句柄的子进程，不接触已托管或占用端口的服务。
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        raise SystemExit(130)


def smoke():
    model_info()
    result = request('/v1/chat/completions', {
        'model': ALIAS, 'messages': [{'role': 'user', 'content': '用一句中文写一个虚构故事的开头，主角叫纸舟猫，场景是月亮图书馆。'}],
        'max_tokens': 72, 'temperature': 0, 'stream': False,
    })
    text = result['choices'][0]['message']['content'].strip()
    if not any('\u4e00' <= ch <= '\u9fff' for ch in text) or result['usage']['completion_tokens'] <= 0:
        raise ValueError('Expected actual Chinese generation')
    print(json.dumps({'text': text, 'usage': result['usage'], 'timings': result.get('timings')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('download', 'prepare', 'start', 'serve', 'smoke'))
    if os.name != 'nt':
        parser.error('This launcher requires Windows')
    {'download': download, 'prepare': prepare, 'start': start, 'serve': lambda: start(hold=True), 'smoke': smoke}[parser.parse_args().action]()
