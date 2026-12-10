// @vitest-environment node
import { readFileSync } from 'node:fs';
import { JSDOM } from 'jsdom';
import { expect, it, vi } from 'vitest';

const asset = name => readFileSync(new URL('../../../backend/lab/web/' + name, import.meta.url), 'utf8');

it('实验页首屏可填 Key；保存失败能重试，成功才显示聊天框', async () => {
  const dom = new JSDOM(asset('index.html'), { url: 'http://127.0.0.1/', runScripts: 'outside-only' });
  const win = dom.window;
  const byId = id => win.document.getElementById(id);
  const model = { provider: 'deepseek', base_url: 'https://api.deepseek.com', model: 'deepseek-v4-pro', has_key: false, configured: false, allow_remote_organizer: false };
  const writes = [];
  let reject = true;
  win.fetch = async (path, options) => {
    if (path.startsWith('/api/state')) return Response.json({ spaces: [{id:'coding',name:'编程'}], active_space_id: 'coding', conversations: [], turns: [], model });
    if (path !== '/api/model' || options.method !== 'PUT') throw new Error('非预期请求');
    writes.push(JSON.parse(options.body));
    if (reject) return Response.json({detail:'测试失败'}, {status:400});
    model.has_key = model.configured = true;
    return Response.json(model);
  };
  try {
    win.eval(asset('app.js'));
    await vi.waitFor(() => expect(byId('model-lock').hidden).toBe(false));
    const field = byId('quick-key');
    expect(field.type).toBe('password');
    expect(byId('chat-form').hidden).toBe(true);
    field.value = 'fictional-test-key';
    byId('save-quick-key').click();
    await vi.waitFor(() => expect(byId('quick-key-error').textContent).toContain('未能保存'));
    expect(field.value).toBe('fictional-test-key');
    expect(byId('chat-form').hidden).toBe(true);
    reject = false;
    byId('save-quick-key').click();
    await vi.waitFor(() => expect(byId('chat-form').hidden).toBe(false));
    expect(field.value).toBe('');
    expect(byId('chat-input').disabled).toBe(false);
    expect(writes).toEqual(Array(2).fill({base_url:model.base_url, model:model.model, api_key:'fictional-test-key'}));
  } finally { win.close(); }
});
