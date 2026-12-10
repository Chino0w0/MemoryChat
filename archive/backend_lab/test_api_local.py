"""入口与本地模型接线，不会连接任何真正的模型或正式数据库。"""
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from lab.app import create_app
from lab.model import LocalModelError, local_url
from lab.store import LabDatabaseError


class NoEmbedding:
    def health(self):
        return {'backend': 'keyword-only', 'semantic': False, 'reason': 'test'}


@pytest.mark.parametrize('address', ['https://example.org/v1', 'http://192.168.1.20:1234/v1',
                                     'http://user:password@127.0.0.1/v1', 'http://127.0.0.1/v1?x=1',
                                     'http://127.0.0.1:1/v1/models', 'file:///tmp/service'])
def test_never_sends_to_another_device(address):
    with pytest.raises(ValueError):
        local_url(address)


def test_named_localhost_is_pinned_to_loopback():
    assert local_url('http://localhost:1234/') == 'http://127.0.0.1:1234/v1'
    assert local_url('http://[::1]:1234/v1/') == 'http://[::1]:1234/v1'


def test_real_page_and_unconfigured_model_leave_no_chat(tmp_path):
    with TestClient(create_app(tmp_path / 'new.db', embedder=NoEmbedding())) as c:
        assert '记忆实验室' in c.get('/').text
        assert c.get('/app.js').status_code == 200
        s = c.get('/api/state').json()
        assert [s['id'] for s in s['spaces']] == ['coding', 'journal']
        assert not s['model']['configured'] and not s['turns'] and not s['conversations']
        cid = c.post('/api/conversations', json={'space_id':'coding','title':'临时试跑'}).json()['id']
        missing = c.post('/api/chat', json={'conversation_id':cid,'text':'测试','memory_allowed':True})
        assert missing.status_code == 503 and 'DeepSeek API Key' in missing.json()['detail']
        assert not c.get('/api/state',params={'space_id':'coding','conversation_id':cid}).json()['turns']
        assert c.get('/api/state',params={'space_id':'journal','conversation_id':cid}).status_code == 404
        assert c.put('/api/model',json={'base_url':'https://remote.invalid','model':'x'}).status_code == 400


def test_upstream_failure_does_not_commit_an_episode(tmp_path):
    class Failing:
        def complete(self, *args, **kwargs):
            raise LocalModelError('本地模型未返回文本。')
    with TestClient(create_app(tmp_path/'offline.db', model_client=Failing(),embedder=NoEmbedding())) as c:
        cid = c.post('/api/conversations',json={'space_id':'coding'}).json()['id']
        assert c.post('/api/chat',json={'conversation_id':cid,'text':'请记住这句样例'}).status_code == 503
        state = c.get('/api/state',params={'conversation_id':cid}).json()
        assert not state['episodes'] and not state['turns'] and not state['context']['processing']


def test_app_factory_refuses_nonlab_database(tmp_path):
    other=tmp_path/'other.db'
    with closing(sqlite3.connect(other)) as conn:
        conn.execute('CREATE TABLE demo(x TEXT)')
        conn.commit()
    before=other.read_bytes()
    with pytest.raises(LabDatabaseError):
        create_app(other, embedder=NoEmbedding())
    assert before == other.read_bytes()


def test_long_chat_can_page_back_and_private_input_is_not_a_title(tmp_path):
    app = create_app(tmp_path/'pages.db', embedder=NoEmbedding())
    with TestClient(app) as client:
        st = app.state.store
        cid = client.post('/api/conversations', json={'space_id':'coding'}).json()['id']
        for i in range(104):
            st.commit_turn('coding',cid,f'私密第{i}轮','ok',memory_allowed=False)
        latest = client.get('/api/state',params={'conversation_id':cid}).json()
        assert latest['turns'][0]['seq'] == 5 and latest['turns'][-1]['seq'] == 104
        assert latest['conversations'][0]['title'] == '新对话'
        older = client.get(f'/api/conversations/{cid}/turns',params={'before_seq':5}).json()['turns']
        assert [t['seq'] for t in older] == [1,2,3,4]
        other = st.create_session('coding','新对话')['id']
        st.commit_turn('coding',other,'检查原型的短信入口','好',memory_allowed=True)
        assert st.get_session('coding',other)['title'] == '检查原型的短信入口'
