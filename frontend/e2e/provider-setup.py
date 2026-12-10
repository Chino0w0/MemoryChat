"""Isolated official API + loopback fake provider for provider-setup.mjs."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread

import httpx
import uvicorn

API_PORT = 14800
MOCK_PORT = 14801
VITE_PORT = 14173
MOCK = f'http://127.0.0.1:{MOCK_PORT}'
MODEL = 'qa-browser-model'
PROMPT = 'Provider setup browser QA canary.'
REPLY = 'Isolated mock verified the browser chat.'
KEY = sys.stdin.readline().strip()  # 发端只生成一次，不用环境、参数或文件传入。
if not KEY.startswith('qa-fake-'):
    raise SystemExit('Missing synthetic QA key')
root = Path(sys.argv[1]).resolve(strict=True)
db = root / 'official-fresh.sqlite'
if db.exists():
    raise SystemExit('Refuse to open a previously existing SQLite database')

records = []
blocked = []


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_data(self, value, *, status=200, content_type='application/json'):
        data = value if isinstance(value, bytes) else json.dumps(value).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/qa-state':
            return self.send_data({'requests': records, 'blocked_upstreams': len(blocked)})
        if self.path not in ('/v1/models', '/deepseek/models', '/deepseek/v1/models'):
            return self.send_data({}, status=404)
        match = hmac.compare_digest(self.headers.get('Authorization', ''), f'Bearer {KEY}')
        records.append({'path': self.path, 'bearer_matches': match})
        if not match:
            return self.send_data({'error': {'message': 'Expected synthetic Bearer'}}, status=401)
        self.send_data({'object': 'list', 'data': [{'id': MODEL, 'object': 'model'}, {'id': 'deepseek-v4-pro', 'object': 'model'}]})

    def do_POST(self):
        if self.path not in ('/v1/chat/completions', '/deepseek/chat/completions', '/deepseek/v1/chat/completions'):
            return self.send_data({}, status=404)
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        match = hmac.compare_digest(self.headers.get('Authorization', ''), f'Bearer {KEY}')
        prompt_matches = sum(m.get('role') == 'user' and m.get('content') == PROMPT for m in payload.get('messages', [])) == 1
        records.append({'path': self.path, 'bearer_matches': match, 'prompt_matches_once': prompt_matches,
                        'expected_model': payload.get('model') in (MODEL, 'deepseek-v4-pro'), 'stream': payload.get('stream') is True})
        if not match:
            return self.send_data({'error': {'message': 'Expected synthetic Bearer'}}, status=401)
        frames = [{'choices': [{'delta': {'content': chunk}, 'finish_reason': None}]} for chunk in ('Isolated mock ', 'verified the browser chat.')]
        frames.append({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})
        body = ''.join(f'data: {json.dumps(frame)}\n\n' for frame in frames) + 'data: [DONE]\n\n'
        self.send_data(body.encode('utf-8'), content_type='text/event-stream')


class LoopbackOnly(httpx.BaseTransport):
    def __init__(self):
        self.inner = httpx.HTTPTransport(trust_env=False)

    def handle_request(self, request):
        url = request.url
        if url.scheme == 'https' and url.host == 'api.deepseek.com' and url.port is None and not url.userinfo and not url.query:
            if url.path in {'/models', '/v1/models', '/chat/completions', '/v1/chat/completions'}:
                request.url = httpx.URL(f'{MOCK}/deepseek{url.path}')
                request.headers['Host'] = f'127.0.0.1:{MOCK_PORT}'
                return self.inner.handle_request(request)
        if url.scheme == 'http' and url.host == '127.0.0.1' and url.port == MOCK_PORT and not url.userinfo and not url.query:
            if url.path in {'/v1/models', '/v1/chat/completions'}:
                return self.inner.handle_request(request)
        blocked.append(True)
        raise httpx.ConnectError('Non-mock provider requests are disabled in QA', request=request)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'backend'))
    from main import create_app

    # 禁用 BGE、分类器。正式 API factory 接收明确的全新路径，无默认入口。
    app = create_app(db_path=db, skills_dir=root, llm_transport=LoopbackOnly(),
                     use_bge_if_cached=False, gate_model_path=root / 'absent-gate.joblib',
                     bge_model_dir=root / 'absent-bge', cors_origins=[f'http://127.0.0.1:{VITE_PORT}'])
    with ThreadingHTTPServer(('127.0.0.1', MOCK_PORT), MockHandler) as mock:
        Thread(target=mock.serve_forever, daemon=True).start()
        try:
            uvicorn.run(app, host='127.0.0.1', port=API_PORT, log_level='warning', access_log=False)
        finally:
            mock.shutdown()
