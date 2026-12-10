"""显式试跑真实本机模型；只造虚构对话，数据库在独立临时目录，不连试用库。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from lab.app import create_app  # noqa: E402


def run(model_url, model):
    with TemporaryDirectory(prefix='memorychat-live-') as tmp:
        app = create_app(Path(tmp) / 'smoke.sqlite3', initial_model={'base_url': model_url, 'model': model})
        with TestClient(app) as client:
            def call(method, url, data=None, params=None):
                resp = client.request(method, '/api' + url, json=data, params=params)
                resp.raise_for_status()
                return resp.json()

            def new_chat(space, title):
                return call('POST', '/conversations', {'space_id': space, 'title': title})['id']

            def state(space, cid):
                return call('GET', '/state', params={'space_id': space, 'conversation_id': cid})

            def wait(space, cid):
                limit = monotonic() + 210
                while monotonic() < limit:
                    snapshot = state(space, cid)
                    if not snapshot['context']['processing']:
                        return snapshot
                    sleep(0.35)
                raise TimeoutError('实验整理超过等待上限')

            def say(cid, text, enabled=True):
                begin = monotonic()
                out = call('POST', '/chat', {'conversation_id': cid, 'text': text, 'memory_allowed': enabled})
                print(json.dumps({'elapsed_s': round(monotonic()-begin, 2), 'reply': out['text'][:160],
                                  'sources': [r['kind'] for r in out['references']]}, ensure_ascii=False), flush=True)
                return out

            marker = 'MINT-' + uuid4().hex[:5].upper()
            private = 'PRIVATE-' + uuid4().hex[:7].upper()
            a = new_chat('coding', '公开样品')
            b = new_chat('coding', '跨会话')
            j = new_chat('journal', '隔离样品')
            say(a, f'请记住：我给编程原型起的代号是 {marker}。仅回“收到”。')
            initial = wait('coding', a)
            assert initial['episodes'] and any(marker in e['content'] for e in initial['episodes']), '经历未保存'
            suggestions = [s for s in initial['suggestions'] if s['status'] == 'pending' and marker in s['replacement']]
            assert suggestions, ('未提出正确笔记建议', initial['context']['last_error'])
            call('POST', '/spaces/coding/suggestions/' + suggestions[0]['id'] + '/accept')
            assert marker in state('coding', a)['notebook']['markdown']
            query = '我给编程原型起的代号是什么？有记录就只回复代号，否则只说不知道。'
            reply = say(b, query)
            assert marker in reply['text'] and any(marker in r['content'] for r in reply['references']), '跨会话回答无正确证据'
            isolated = say(j, query)
            assert marker not in isolated['text'] and all(marker not in r['content'] for r in isolated['references']), '空间隔离失败'
            say(a, '临时编号是 ' + private + '。只回好。', False)
            for text in ['纸灯的默认颜色为蓝色。','纸灯放在第二层架子。','纸灯的开关在右边。','周五检查灯绳。','测试标签贴在右下角。']:
                say(a, text+' 只回好。')
            snap = wait('coding', a)
            summary = snap['context']
            assert summary['summary'] and summary['covered_turns'] >= 2, '合格旧轮次没有真正形成摘要'
            assert private not in summary['summary'] and all(private not in e['content'] for e in snap['episodes']), '临时轮不应进入记忆'
            print(json.dumps({'result':'PASS','semantic':snap['embedding']['semantic'], 'model':model,
                              'approved_note':True,'cross_session_answer':True,'isolated':True,
                              'covered_turns':summary['covered_turns'], 'recent':summary['recent_count'],
                              'summary':summary['summary'][:180]},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-url', default='http://127.0.0.1:18381/v1')
    p.add_argument('--model', default='memorychat-local')
    args = p.parse_args()
    run(args.model_url, args.model)
