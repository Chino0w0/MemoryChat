// Windows: run from the repository root via the project's terminal timeout wrapper.
// Requires existing Chrome, Node 22+, backend Python deps, and frontend node_modules.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const here = path.dirname(fileURLToPath(import.meta.url));
const front = path.resolve(here, '..');
const workspace = path.dirname(front);
const base = 'http://127.0.0.1:14173';
const api = 'http://127.0.0.1:14800';
const mock = 'http://127.0.0.1:14801';
const key = `qa-fake-${randomUUID()}`;
const deepseek = process.argv.includes('--deepseek');
const narrowFirst = process.argv.includes('--narrow-first');
const model = deepseek ? 'deepseek-v4-pro' : 'qa-browser-model';
const prompt = 'Provider setup browser QA canary.';
const reply = 'Isolated mock verified the browser chat.';
const saveAt = process.argv.find((arg) => arg.startsWith('--screens='))?.slice('--screens='.length);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let stage = 'preflight';
let temp, backend, vite, chrome, ws, send;
const diagnostics = { browserNonLocalBlocked: 0, pageExceptions: 0 };

async function poll(fn, ms = 6500) {
  for (let until = Date.now() + ms; Date.now() < until;) {
    const result = await fn();
    if (result) return result;
    await sleep(100);
  }
  throw new Error(`Timed out in ${stage}`);
}

async function reserve(port) {
  return new Promise((resolve, reject) => {
    const server = net.createServer().once('error', reject);
    server.listen({ port, host: '127.0.0.1', exclusive: true }, () => server.close(resolve));
  });
}

function allowedEnv(allowlist) {
  return Object.fromEntries(Object.entries(process.env).filter(([k]) => allowlist.has(k.toUpperCase())));
}
const childEnv = allowedEnv(new Set(['PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'SYSTEMDRIVE', 'COMSPEC', 'PATHEXT', 'LOCALAPPDATA', 'USERPROFILE', 'PROGRAMFILES']));

async function connect(url) {
  ws = new WebSocket(url);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', () => reject(new Error('Could not connect to isolated Chrome')), { once: true });
  });
  let seq = 0;
  const pending = new Map();
  ws.addEventListener('message', ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.id) {
      pending.get(msg.id)?.(msg);
    } else if (msg.method === 'Fetch.requestPaused') {
      const { requestId, request } = msg.params;
      const allowed = new URL(request.url).origin === base;
      if (!allowed) diagnostics.browserNonLocalBlocked++;
      void send(allowed ? 'Fetch.continueRequest' : 'Fetch.failRequest', allowed ? { requestId } : { requestId, errorReason: 'BlockedByClient' }, msg.sessionId).catch(() => {});
    } else if (msg.method === 'Runtime.exceptionThrown') {
      diagnostics.pageExceptions++;
    }
  });
  send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++seq;
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`Chrome command timed out: ${method}`));
    }, 4000);
    pending.set(id, (msg) => {
      clearTimeout(timer);
      pending.delete(id);
      if (msg.error) reject(new Error(`Chrome command failed: ${method}`));
      else resolve(msg.result);
    });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
}

async function exerciseBrowser() {
  const debugFile = path.join(temp, 'chrome', 'DevToolsActivePort');
  await mkdir(path.dirname(debugFile));
  chrome = spawn(process.env.QA_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
    '--headless=new', '--disable-gpu', '--disable-background-networking', '--disable-component-update',
    '--disable-default-apps', '--disable-extensions', '--disable-sync', '--no-first-run', '--no-default-browser-check',
    // Browser control and requests remain loopback; fail any unintended nonlocal fetch inside its isolated tab.
    `--proxy-server=${mock}`, '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
    '--remote-debugging-port=0', `--user-data-dir=${path.dirname(debugFile)}`, 'about:blank',
  ], { env: childEnv, stdio: 'ignore', windowsHide: true });
  chrome.on('error', () => {});
  const debug = await poll(() => readFile(debugFile, 'utf8').catch(() => ''));
  const [port, route] = debug.trim().split(/\r?\n/);
  assert.match(port, /^\d+$/);
  assert.match(route, /^\/devtools\/browser\/[a-f0-9-]+$/);
  await connect(`ws://127.0.0.1:${port}${route}`);
  const { product: browser } = await send('Browser.getVersion');
  console.log(JSON.stringify({browser, narrow_first: narrowFirst}));
  const { targetInfos } = await send('Target.getTargets');
  const { sessionId } = await send('Target.attachToTarget', { targetId: targetInfos.find((x) => x.type === 'page').targetId, flatten: true });
  const cdp = (method, params = {}) => send(method, params, sessionId);
  await cdp('Page.enable');
  await cdp('Runtime.enable');
  await cdp('Fetch.enable', { patterns: [{ urlPattern: '*' }] });
  const evaluate = async (expression) => {
    const outcome = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (outcome.exceptionDetails) throw new Error(`Browser evaluation failed in ${stage}`);
    return outcome.result.value;
  };
  const find = `(spec) => Array.from(document.querySelectorAll(spec.selector))\n    .filter(el => el.getClientRects().length && getComputedStyle(el).visibility === 'visible' && !el.disabled)\n    .find(el => !spec.text || spec.text === el.textContent.trim() || (spec.contains && el.textContent.trim().includes(spec.text)))`;
  const spec = (selector, text, contains = false) => ({ selector, text, contains });
  const findExpression = (target) => `(${find})(${JSON.stringify(target)})`;
  const exists = (target) => evaluate(`Boolean(${findExpression(target)})`);
  const within = async (target, scroll = false) => evaluate(`(el => {
    if (!el) return null;
    if (${scroll}) el.scrollIntoView({block:'center',inline:'nearest'});
    const {x,y,width,height,right,bottom}=el.getBoundingClientRect();
    const cx=x+width/2, cy=y+height/2;
    const hit=el.contains(document.elementFromPoint(cx,cy));
    return {x:Math.round(cx),y:Math.round(cy),visible:hit && x>=-1 && y>=-1 && right<=innerWidth+1 && bottom<=innerHeight+1};
  })(${findExpression(target)})`);
  const click = async (target) => {
    const p = await poll(async () => { const p = await within(target, true); return p?.visible && p; });
    for (const type of ['mousePressed', 'mouseReleased']) await cdp('Input.dispatchMouseEvent', { type, x: p.x, y: p.y, button: 'left', clickCount: 1 });
  };
  const fill = async (target, value) => {
    await click(target);
    await evaluate(`document.activeElement.select()`);
    await cdp('Input.insertText', { text: value });
    assert.equal(await evaluate(`document.activeElement.value === ${JSON.stringify(value)}`), true, 'Browser typed text into the intended control');
  };
  const viewport = (width, height) => cdp('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  const image = async (name) => {
    if (!saveAt) return;
    assert.equal(await evaluate(`Array.from(document.querySelectorAll('input')).every(el => !el.value.includes(${JSON.stringify(key)}))`), true);
    const { data } = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
    await writeFile(path.join(saveAt, `${name}.png`), Buffer.from(data, 'base64'));
  };
  const choose = spec('button[aria-label="切换或配置模型"]');
  const dlg = spec('dialog[open]');
  const inputKey = spec('dialog input[aria-label="API 密钥"], dialog input[type=password]');
  const eye = spec('dialog button[aria-label="显示密钥"]');
  const btn = (text, contains) => spec('dialog button', text, contains);
  const open = async () => {
    await click(choose);
    await poll(async () => await exists(dlg) || await exists(spec('[role=menu]')));
    if (!(await exists(dlg))) await click(spec('[role=menu] button', '配置模型服务商', true));
    await poll(() => exists(dlg));
  };
  const layout = async () => {
    const controls = { api_key: inputKey, reveal: eye, test: btn('检查配置'), save: btn('保存配置') };
    const visible = {};
    for (const [k, locator] of Object.entries(controls)) visible[k] = Boolean((await within(locator))?.visible);
    const reachable = {};
    for (const [k, locator] of Object.entries(controls)) reachable[k] = Boolean((await within(locator, true))?.visible);
    const pageOverflow = await evaluate('document.documentElement.scrollWidth > innerWidth');
    return { visible, reachable, pageOverflow };
  };

  stage = 'fresh chat entry and provider settings';
  await viewport(narrowFirst ? 390 : 1440, narrowFirst ? 720 : 900);
  await cdp('Page.navigate', { url: base });
  await click(spec('main button', '配置模型与 API Key'));
  await poll(() => exists(dlg));
  if (process.argv.includes('--browser-preflight')) {
    await viewport(390, 720);
    await sleep(150);
    assert.equal(Boolean((await within(inputKey, true))?.visible), true);
    console.log(JSON.stringify({browser_preflight:true, real_chrome:true, key_control_reachable:true}));
    return;
  }
  if (deepseek) {
    await click(btn('DeepSeek', true));
  } else {
    await click(btn('添加服务商'));
    await fill(spec('dialog input[aria-label="服务商名称"]'), 'Synthetic Browser Provider');
    await fill(spec('dialog input[aria-label="API 地址"]'), `${mock}/v1`);
  }
  await viewport(1440, 900);
  await sleep(150);
  await image('desktop-settings');
  const desktop = await layout();
  stage = 'narrow settings';
  await viewport(390, 720);
  await sleep(200);
  await evaluate(`document.querySelector('dialog').scrollTop=0; for (const el of document.querySelectorAll('dialog form, dialog .mc-settings-body')) el.scrollTop=0; window.scrollTo(0,0);`);
  await image('narrow-settings-initial');
  const narrow = await layout();
  await within(inputKey, true);
  await image('narrow-settings-key');
  console.log(JSON.stringify({ desktop_1440x900: desktop, narrow_390x720: narrow }));
  assert.equal(desktop.pageOverflow || narrow.pageOverflow, false);
  assert.equal(narrow.visible.api_key && narrow.visible.reveal && narrow.visible.test && narrow.visible.save, true, 'Key, test and save must be visible together on a narrow screen');
  assert.equal(desktop.reachable.api_key && desktop.reachable.test && desktop.reachable.save, true, 'Key, test and save must be reachable on desktop');

  stage = 'only key entry, provider test and save';
  await fill(inputKey, key);
  assert.equal(await evaluate(`${findExpression(inputKey)}.type === 'password'`), true);
  await click(btn('检查配置'));
  await poll(() => evaluate(`document.querySelector('dialog [role=status]')?.textContent.includes('检查通过')`));
  const modelPill = btn(model);
  if (await exists(modelPill) && !(await evaluate(`${findExpression(modelPill)}.getAttribute('aria-pressed') === 'true'`))) {
    await click(modelPill);
  } else if (!deepseek && !(await exists(modelPill))) {
    throw new Error('Mock model did not surface from the connection test');
  }
  await click(btn('保存配置'));
  await poll(async () => !(await exists(dlg)));
  await poll(() => evaluate(`${findExpression(choose)}?.textContent.includes(${JSON.stringify(model)})`));

  stage = 'official React chat to real FastAPI stream';
  const incog = spec('button[aria-label="关闭本会话记忆"]');
  if (!(await evaluate(`${findExpression(incog)}?.getAttribute('aria-pressed') === 'true'`))) await click(incog);
  const composer = spec('textarea[aria-label="消息输入框"]');
  const narrowComposer = Boolean((await within(composer, true))?.visible);
  console.log(JSON.stringify({narrow_composer_reachable_after_save:narrowComposer}));
  assert.equal(narrowComposer, true, 'Saving a provider must return to a usable chat, without a sidebar over the composer');
  await fill(composer, prompt);
  await click(spec('button[aria-label="发送消息"]'));
  await poll(() => evaluate(`document.body.innerText.includes(${JSON.stringify(reply)})`));
  await poll(async () => !(await exists(spec('button[aria-label="停止生成"]'))));
  await image('narrow-chat');

  stage = 'reload and persisted dialog state';
  await cdp('Page.reload');
  await poll(() => evaluate(`document.body.innerText.includes(${JSON.stringify(reply)})`));
  await open();
  assert.equal(await evaluate(`(el => el.value === '' && el.type === 'password')(${findExpression(inputKey)})`), true);
  const providerListSafe = await evaluate(`fetch('/api/providers').then(async r => r.ok && !(await r.text()).includes(${JSON.stringify(key)}))`);
  assert.equal(providerListSafe, true);
  assert.equal(diagnostics.pageExceptions, 0);

  stage = 'mock evidence';
  const state = await fetch(`${mock}/qa-state`, { signal: AbortSignal.timeout(2000) }).then((r) => r.json());
  console.log(JSON.stringify({ mock: state, ...diagnostics, reply_survived_reload: true, key_empty_and_masked_on_reopen: true, api_roster_omits_raw_key: true }));
  assert.equal(state.requests.length, 2);
  assert.match(state.requests[0].path, /\/models$/);
  assert.match(state.requests[1].path, /\/chat\/completions$/);
  assert.equal(deepseek, state.requests.every((r) => r.path.startsWith('/deepseek/')));
  assert.equal(state.requests.every((r) => r.bearer_matches), true);
  assert.equal(state.requests[1].stream && state.requests[1].expected_model && state.requests[1].prompt_matches_once, true);
  assert.equal(state.blocked_upstreams, 0);
}

async function terminate(child) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return;
  const done = new Promise((resolve) => child.once('exit', resolve));
  child.kill();
  await Promise.race([done, sleep(2000)]);
}

try {
  await Promise.all([14173, 14800, 14801].map(reserve));
  temp = await mkdtemp(path.join(workspace, '.memorychat-browser-qa-'));
  if (saveAt) await mkdir(saveAt, { recursive: true });
  stage = 'start isolated official API and loopback mock';
  backend = spawn(process.env.QA_PYTHON || 'python', ['-B', '-X', 'utf8', path.join(here, 'provider-setup.py'), temp], {
    cwd: front, env: childEnv, stdio: ['pipe', 'ignore', 'pipe'], windowsHide: true,
  });
  backend.on('error', () => {});
  backend.stdin.on('error', () => {});
  backend.stderr.on('data', (d) => {
    // Do not print Python payloads, HTTP bodies, exception details or a token.
    if (!String(d).includes(key)) console.error(String(d).split(/\r?\n/).filter((line) => /^\w+Error: [\w :./'()-]+$/.test(line)).join('\n'));
  });
  backend.stdin.end(`${key}\n`);
  await poll(async () => {
    if (backend.exitCode !== null) throw new Error('QA backend exited during startup');
    return fetch(`${api}/api/health`, { signal: AbortSignal.timeout(500) }).then((r) => r.ok).catch(() => false);
  }, 12000);
  stage = 'start project Vite with isolation proxy';
  vite = await createServer({ root: front, configFile: path.join(front, 'vite.config.ts'), envFile: false,
    cacheDir: path.join(temp, 'vite-cache'),
    optimizeDeps: process.argv.includes('--preflight') ? { noDiscovery: true, include: [] } : { entries: ['index.html'] },
    server: { host: '127.0.0.1', port: 14173, strictPort: true, hmr: false, proxy: { '/api': { target: api, changeOrigin: true } } },
  });
  await vite.listen();
  const health = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(2500) }).then((r) => r.json());
  assert.equal(health.storage?.status, 'current');
  const roster = await fetch(`${base}/api/providers`, { signal: AbortSignal.timeout(2500) }).then((r) => r.json());
  assert.equal(roster.length, 0);
  if (!process.argv.includes('--preflight')) await exerciseBrowser();
  else console.log(JSON.stringify({ preflight: true, fresh_sqlite: true, providers_empty: true, vite_port:14173, api_port:14800, mock_port:14801 }));
} catch (e) {
  console.error(String(e.stack || e).replaceAll(key, '[redacted]'));
  process.exitCode = 1;
} finally {
  if (send && ws?.readyState === WebSocket.OPEN) await send('Browser.close').catch(() => {});
  ws?.close();
  await terminate(chrome);
  await vite?.close();
  await terminate(backend);
  if (temp) {
    assert.equal(path.dirname(await realpath(temp)), await realpath(workspace));
    assert.match(path.basename(temp), /^\.memorychat-browser-qa-[a-z0-9]+$/i);
    await rm(temp, { recursive: true, maxRetries: 10, retryDelay: 200 }).catch(() => console.error('Isolated temp cleanup was incomplete'));
  }
}
