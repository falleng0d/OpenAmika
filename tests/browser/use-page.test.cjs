const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const fs = require('node:fs/promises');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
let browser;
before(async () => {
  browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] });
});
after(async () => { await browser?.close(); });

// Serve the real UI through routing: no server, models, account, or running stack.
// Media uses Chromium's synthetic devices. API responses and dialog sockets are fixtures.
async function open(t, viewport = { width: 1440, height: 900 }, deviceScaleFactor = 1, readyAvatar = false, options = {}) {
  const context = await browser.newContext({ viewport, deviceScaleFactor, permissions: ['camera', 'microphone'],
    userAgent: options.userAgent });
  t.after(() => context.close());
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  t.after(() => assert.deepEqual(errors, [], 'no browser script errors'));
  const visionReplies = [...(options.visionReplies || [])];       // one for each request, then options.vision
  // pet.py's make_room and end_room: the window really gets larger and goes back
  if (options.room) await page.exposeBinding('resizeWindow', (_, size) => page.setViewportSize(size || viewport));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    const p = url.pathname;
    if (url.hostname !== 'localhost') return route.fulfill({ body: '', contentType: 'text/css' });
    if (p === '/use' || p.startsWith('/ui/')) {
      const f = path.join(root, p === '/use' ? 'ui/use.html' : p.slice(1));
      const contentType = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png', '.webp': 'image/webp', '.woff2': 'font/woff2' }[path.extname(f)];
      if ((readyAvatar || options.pendingAvatar) && p === '/ui/live2d-engine.js') {
        // Simulate a loaded model and observe the busy-display API without licensed model assets.
        const body = await fs.readFile(f, 'utf8') + `
          OpenAmikaAvatar.init = async options => {
            fixture.avatarOptions = options;
            ${options.pendingAvatar ? 'return new Promise((resolve, reject) => { fixture.completeAvatar = resolve; fixture.failAvatar = reject; });' : 'return { ok: true };'}
          };
          fixture.busyHistory = [];
          OpenAmikaAvatar.setBusy = on => { fixture.busy = on; fixture.busyHistory.push(on); };
          const flush = OpenAmikaAvatar.flush;
          fixture.flushCount = 0;
          OpenAmikaAvatar.flush = () => { fixture.flushCount++; flush(); };
          const pause = OpenAmikaAvatar.setPaused;
          OpenAmikaAvatar.setPaused = on => { fixture.paused = on; pause(on); };
        `;
        return route.fulfill({ body, contentType });
      }
      return route.fulfill({ body: await fs.readFile(f), contentType });
    }
    if (p === '/api/vision' && visionReplies.length) {
      const reply = visionReplies.shift();
      return reply ? route.fulfill({ json: reply }) : route.fulfill({ status: 503, body: 'vision status unavailable' });
    }
    const fixtures = {
      '/api/build_f/persona': { onboarded: true },
      '/api/stage': { blur: 12, background: null },
      '/api/avatar/models': { models: [], emotions: [] },
      '/api/vision': options.vision || { enabled: true },
      '/api/pet': options.petInfo || { supported: true, local: false },
    };
    return route.fulfill({ json: fixtures[p] || {} });
  });
  await page.addInitScript(({ host, handover, mediaDevices, savedDevices, outputFailure, inputFailure, platform,
    startMove, noScreenShare, room, fast }) => {
    if (fast) {                                                     // what the page asks every few seconds: ten times as often
      const every = window.setInterval;
      window.setInterval = (run, ms, ...rest) => every(run, ms >= 2500 ? ms / 10 : ms, ...rest);
    }
    window.fixture = { sockets: [], streams: [], requests: [], pending: [], holdMedia: false, denyMedia: false,
      screens: [], screenRequests: [], pendingScreen: [], holdScreen: false, refuseScreen: '', screenSize: [1920, 1080], surface: '' };
    // A shared screen: a canvas of the screen's size stands in for it (no picker, no real screen). refuseScreen names
    // the error of a closed picker ('NotAllowedError') or of a browser that cannot share ('NotFoundError').
    if (noScreenShare) navigator.mediaDevices.getDisplayMedia = undefined;            // a phone's browser has none
    else navigator.mediaDevices.getDisplayMedia = async options => {
      fixture.screenRequests.push(options);
      if (fixture.holdScreen) await new Promise(resolve => fixture.pendingScreen.push(resolve));
      if (fixture.refuseScreen) throw new DOMException(fixture.refuseWords || 'Test: nothing shared', fixture.refuseScreen);
      const canvas = document.createElement('canvas');
      [canvas.width, canvas.height] = fixture.screenSize;
      const ink = canvas.getContext('2d');
      const paint = () => { ink.fillStyle = '#1d3557'; ink.fillRect(0, 0, canvas.width, canvas.height); };
      paint();
      const stream = canvas.captureStream(10), track = stream.getVideoTracks()[0], settings = track.getSettings.bind(track);
      if (fixture.surface) track.getSettings = () => ({ ...settings(), displaySurface: fixture.surface });
      const repaint = setInterval(() => stream.getTracks().some(t => t.readyState === 'live') ? paint() : clearInterval(repaint), 100);
      fixture.screens.push(stream);
      return stream;
    };
    for (const [kind, id] of Object.entries(savedDevices || {})) localStorage.setItem('openamika-' + kind + 'Device', id);
    if (mediaDevices) {
      navigator.mediaDevices.enumerateDevices = async () => mediaDevices;
      fixture.sinks = [];
      const setSink = AudioContext.prototype.setSinkId;
      AudioContext.prototype.setSinkId = function(id) {
        fixture.sinks.push(id);
        if (id && outputFailure) return Promise.reject(new DOMException('Test output refusal', 'NotAllowedError'));
        return setSink.call(this, '');
      };
    }
    if (host) {
      fixture.hostCalls = [];
      window.pywebview = { api: Object.fromEntries(['zoom', 'full_page', 'close'].map(name =>
        [name, (...args) => { fixture.hostCalls.push([name, ...args]); return Promise.resolve(); }])) };
      if (platform) window.pywebview.platform = platform;           // pywebview's own: edgechromium, qtwebengine
      if (startMove !== undefined) {                                // pet.py PetApiLinux.start_move
        fixture.startMove = startMove;
        window.pywebview.api.start_move = async () => { fixture.hostCalls.push(['start_move']); return fixture.startMove; };
      }
      const change = async size => { room.late ? setTimeout(() => resizeWindow(size), room.late) : await resizeWindow(size); };
      if (room) Object.assign(window.pywebview.api, {              // pet.py PetApi.room, make_room, end_room
        room: async (...size) => { fixture.hostCalls.push(['room', ...size]); return room.place; },
        // (late: the answer comes first and the new size after it, as with a window that takes its time)
        make_room: async (...size) => { fixture.hostCalls.push(['make_room', ...size]); await change(room.size || { width: size[0], height: size[1] }); return true; },
        end_room: async () => { fixture.hostCalls.push(['end_room']); await change(null); return true; },
      });
      if (handover) window.pywebview.api.handover = async () => {
        fixture.hostCalls.push(['handover']);
        const state = handover; handover = null; return state;
      };
      window.pywebview.api.handover_done = async error => fixture.hostCalls.push(['handover_done', error || null]);
    }
    window.WebSocket = class {
      constructor(url) {
        this.url = url; this.readyState = 0; this.bufferedAmount = 0; this.sent = [];
        fixture.sockets.push(this);
        setTimeout(() => {
          if (fixture.refuseSockets) { this.readyState = 3; this.onclose?.({}); }        // the gateway does not answer
          else if (this.readyState === 0) { this.readyState = 1; this.onopen?.({}); }
        }, 0);
      }
      send(data) { this.sent.push(data); }
      close() { this.readyState = 3; setTimeout(() => this.onclose?.({}), 40); }
    };
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async constraints => {
      fixture.requests.push(constraints);
      if (fixture.holdMedia) await new Promise(resolve => fixture.pending.push(resolve));
      if (fixture.denyMedia) throw new DOMException('Test permission refusal', 'NotAllowedError');
      if (inputFailure && constraints.audio?.deviceId?.exact) throw new DOMException('Test disconnected input', 'OverconstrainedError');
      let actual = constraints;
      if (mediaDevices?.some(d => d.kind === 'audioinput' && d.deviceId === constraints.audio?.deviceId?.exact)) {
        actual = { ...constraints, audio: { ...constraints.audio } }; delete actual.audio.deviceId;
      }
      const stream = await get(actual);
      fixture.streams.push(stream);
      return stream;
    };
  }, { host: !!options.host, handover: options.handover, mediaDevices: options.mediaDevices,
    savedDevices: options.savedDevices, outputFailure: options.outputFailure, inputFailure: options.inputFailure,
    platform: options.platform, startMove: options.startMove, noScreenShare: !!options.noScreenShare, room: options.room,
    fast: !!options.fast });
  await page.goto('http://localhost:53999/use?' + (options.pet ? 'pet=1' : 'kiosk=1'));
  await page.waitForFunction(({ ready, pending }) => window.OA && window.OpenAmikaAvatar &&
    (pending ? !!fixture.avatarOptions : ready ? Array.isArray(fixture.busyHistory) && fixture.busyHistory.length
      : !document.querySelector('#stageEmpty').hidden), { ready: readyAvatar, pending: !!options.pendingAvatar });
  return page;
}
const pressed = (page, id, value) => page.waitForFunction(([id, value]) => document.getElementById(id).getAttribute('aria-pressed') === String(value), [id, value]);
const noTracks = page => page.waitForFunction(() => fixture.streams.every(s => s.getTracks().every(t => t.readyState === 'ended')));
const noScreens = page => page.waitForFunction(() => fixture.screens.every(s => s.getTracks().every(t => t.readyState === 'ended')));
const toastSays = (page, words) => page.waitForFunction(words => [...document.querySelectorAll('.oa-toast')].some(e => e.textContent.includes(words)), words);
const screenSockets = page => page.evaluate(() => fixture.sockets.filter(s => s.url.includes('/ws/camera?source=screen&')).length);
// What her other window shows her, as the gateway tells it: whose camera and whose screen she sees (camera_by, screen_by;
// null: nobody's) and what she sees there. stops: what was switched off from here (POST /api/vision/stop).
async function otherWindow(page, shows) {
  const other = { ...shows, stops: [], asked: 0 };
  await page.route('**/api/vision*', route => {
    if (route.request().url().includes('brief=1')) other.asked++;                      // not the camera's own question
    return route.fulfill({ json: { enabled: true, camera_by: other.camera == null ? null : 'other1', description: other.camera || '',
      screen_by: other.screen == null ? null : 'other1', screen_description: other.screen || '' } });
  });
  await page.route('**/api/vision/stop', route => {
    const { source } = route.request().postDataJSON();
    other.stops.push([source, route.request().headers()['x-build-f-action']]);
    other[source] = null;
    return route.fulfill({ json: { ok: true, source, stopped: true } });
  });
  return other;
}
const lit = (page, id) => page.evaluate(id => { const b = document.getElementById(id); return [b.getAttribute('aria-pressed'), b.querySelector('use').getAttribute('href')]; }, id);

async function engineFunctions(names, bindings = {}) {
  const source = (await fs.readFile(path.join(root, 'ui/live2d-engine.js'), 'utf8')).replace(/\r\n/g, '\n');
  const helpers = source.includes('function assetFilename(') ? ['assetFilename'] : [];
  const pieces = [...helpers, ...names].map(name => {
    let start = source.indexOf('function ' + name + '(');
    assert.ok(start >= 0, name + ' exists');
    if (source.slice(start - 6, start) === 'async ') start -= 6;
    const end = source.indexOf('\n  }\n', start);
    assert.ok(end > start, name + ' body exists');
    return source.slice(start, end + 5);
  });
  return new Function(...Object.keys(bindings), pieces.join('\n') + '; return {' + names.join(',') + '};')(...Object.values(bindings));
}

test('versioned motion URLs stay intact without duplicating existing motions', async () => {
  const entries = [
    { type: 'motion', file: 'idle.motion3.json', path: '/avatar_models/Model/idle.motion3.json?v=one' },
    { type: 'motion', file: 'new.motion3.json', path: '/avatar_models/Model/sub/new.motion3.json?v=two' },
    { type: 'expression', file: 'smile.exp3.json', path: '/avatar_models/Model/smile.exp3.json?v=three' },
  ];
  const { injectExternalMotions: inject } = await engineFunctions(['injectExternalMotions'], {
    fetch: async () => ({ json: async () => entries }),
  });
  const manager = { definitions: { Idle: [{ File: 'idle.motion3.json?v=one' }] } };
  await inject(manager, { motions_url: '/registry' });
  await inject(manager, { motions_url: '/registry' });
  assert.deepEqual(manager.definitions.Idle.map(m => m.File), [
    'idle.motion3.json?v=one', '/avatar_models/Model/sub/new.motion3.json?v=two',
  ]);
});

test('agent idle and state motions match versioned URLs without changing the download URL', async () => {
  for (const [name, file] of [
    ['idle1', 'idle1.motion3.json'],
    ['idle1', 'motions/idle1.motion3.json?v=content'],
    ['think1', '/avatar_models/Host/think1.motion3.json?v=content#motion'],
    ['talk one', '/avatar_models/Host/talk%20one.motion3.json?v=content'],
  ]) {
    const calls = [];
    const definitions = { Idle: [{ File: 'other.motion3.json' }, { File: file }] };
    const agent = { model: { internalModel: { motionManager: { definitions } }, motion: (...args) => calls.push(args) } };
    const { agentPlay } = await engineFunctions(['agentPlay'], { agent });
    assert.equal(agentPlay(name), true, file);
    assert.deepEqual(calls, [['Idle', 1, 3]]);
    assert.equal(agent.lastMotion, name);
    assert.equal(definitions.Idle[1].File, file, 'keep cache version for the actual request');
    assert.equal(agentPlay('missing'), false);
  }
});

test('versioned expressions use the expression manager and retain the missing-definition fallback', async () => {
  for (const file of ['smile.exp3.json', 'expressions/smile.exp3.json?v=content',
    '/avatar_models/Amika/smile.exp3.json?v=content#expression']) {
    const managed = [], fallback = [], activeExpressions = new Set();
    const asset = { name: 'smile', file: 'smile.exp3.json', path: '/avatar_models/Amika/smile.exp3.json?v=content' };
    const definitions = [{ Name: 'smile', File: file }];
    const live2dModel = { internalModel: { motionManager: { expressionManager: {
      definitions, setExpression: index => managed.push(index),
    } } } };
    const { activateExpressionByName } = await engineFunctions(['activateExpressionByName'], {
      expressionAssets: [asset], activeExpressions, live2dModel,
      applyExpressionFromPath: (...args) => fallback.push(args),
    });
    activateExpressionByName('smile');
    activateExpressionByName('smile');
    assert.deepEqual(managed, [0], file + ' uses library fading/blending once');
    assert.deepEqual(fallback, []);
    assert.equal(definitions[0].File, file);
    activeExpressions.clear(); definitions.length = 0;
    activateExpressionByName('smile');
    assert.deepEqual(fallback, [[asset.path, asset.file]], 'unknown definitions still use the original fallback URL');
  }
});

test('avatar loading shows each stage without blocking controls or shifting the layout', async t => {
  for (const viewport of [{ width: 1440, height: 900 }, { width: 412, height: 915 }]) {
    const p = await open(t, viewport, 1, false, { pendingAvatar: true });
    const loading = p.locator('#avatarLoading');
    assert.equal(await loading.isVisible(), true);
    assert.equal(await p.locator('#avatarLoadingText').textContent(), 'Loading avatar…');
    const before = await p.locator('#stageArea').boundingBox();
    await p.locator('#sayInput').fill('Keep this while she loads');
    await p.locator('#lockBtn').click();
    await pressed(p, 'lockBtn', true);
    await p.evaluate(() => fixture.avatarOptions.onProgress(40));
    assert.equal(await p.locator('#avatarLoadingText').textContent(), 'Downloading avatar…');
    await p.evaluate(() => fixture.avatarOptions.onProgress(90));
    assert.equal(await p.locator('#avatarLoadingText').textContent(), 'Preparing avatar…');
    await p.emulateMedia({ reducedMotion: 'reduce' });
    assert.equal(await p.locator('.u-avatar-spinner').evaluate(e => getComputedStyle(e).animationName), 'none');
    await p.evaluate(() => fixture.completeAvatar({ ok: true }));
    await loading.waitFor({ state: 'hidden' });
    assert.deepEqual(await p.locator('#stageArea').boundingBox(), before);
    assert.equal(await p.locator('#sayInput').inputValue(), 'Keep this while she loads');
    assert.equal(await p.locator('#stageEmpty').isHidden(), true);
  }
});

test('avatar loading ends for missing models, failed requests and rejected initialization', async t => {
  const empty = await open(t);
  assert.equal(await empty.locator('#avatarLoading').isHidden(), true);
  assert.equal(await empty.locator('#stageEmpty .big').textContent(), 'No Live2D model yet');
  for (const failure of ['registry', 'load-failed', 'rejection']) {
    const p = await open(t, undefined, 1, false, { pendingAvatar: true });
    await p.evaluate(reason => reason === 'rejection' ? fixture.failAvatar(new Error('fixture startup failure'))
      : fixture.completeAvatar({ ok: false, reason }), failure);
    await p.locator('#avatarLoading').waitFor({ state: 'hidden' });
    assert.equal(await p.locator('#stageEmpty .big').textContent(), "Avatar couldn't load");
    assert.equal(await p.locator('#stageEmpty').isVisible(), true);
  }
});

const localPet = { supported: true, local: true, installed: true, running: false };

test('muted handoff asks first, restores mute on failure, then enables approved spoken replies', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await p.locator('#t-set').click(); await p.locator('#voiceOutToggle').uncheck();
  let success = false, payload, calls = 0;
  await p.route('**/api/pet/open', route => {
    calls++;
    payload = route.request().postDataJSON();
    return route.fulfill({ json: { ok: success, reason: 'Window failed' } });
  });
  await p.route('**/api/pet/close', route => route.fulfill({ json: { ok: true, had_session: true } }));
  await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petVoice').waitFor({ state: 'visible' });
  assert.equal(calls, 0);
  await pressed(p, 'powerBtn', true);
  await p.locator('#petVoiceYes').click();
  await p.waitForFunction(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog')).length === 2 && !petBtn.disabled);
  assert.equal(payload.voice_output, true, 'spoken replies are enabled only after acceptance');
  assert.equal(await p.locator('#voiceOutToggle').isChecked(), false);
  await p.waitForFunction(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog')).at(-1).sent.length);
  assert.equal(await p.evaluate(() => JSON.parse(fixture.sockets.filter(s => s.url.includes('/ws/dialog')).at(-1).sent[0]).voice_output), false);
  success = true;
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petVoice').waitFor({ state: 'visible' });
  await p.locator('#petVoiceYes').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.equal(calls, 2);
  assert.equal(await p.locator('#voiceOutToggle').isChecked(), true);
  const pet = await open(t, undefined, 1, true, { pet: true, host: true, handover: payload });
  await pet.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
  await pressed(pet, 'powerBtn', true);
  await pet.locator('#powerBtn').click(); await pressed(pet, 'powerBtn', false);
  await pet.locator('#powerBtn').click(); await pressed(pet, 'powerBtn', true);
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
  await pressed(p, 'powerBtn', true);
  for (const page of [p, pet]) {
    await page.waitForFunction(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog')).at(-1).sent.length);
    const settings = await page.evaluate(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog'))
      .flatMap(s => s.sent.filter(v => typeof v === 'string').map(JSON.parse)).filter(v => v.type === 'settings'));
    assert.ok(settings.length >= 2);
    assert.equal(settings.at(-1).voice_output, true, 'the accepted choice survives reconnect and return');
    if (page === pet) assert.ok(settings.every(s => s.voice_output === true));
  }
});

test('cancel, Escape and outside dismissal leave muted web media and draft untouched', async t => {
  for (const width of [1440, 412]) {
    const p = await open(t, { width, height: 915 }, 1, true, { petInfo: localPet });
    await p.locator('#t-set').click(); await p.locator('#voiceOutToggle').uncheck();
    let calls = 0;
    await p.route('**/api/pet/open', route => { calls++; return route.fulfill({ json: { ok: true } }); });
    await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
    await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
    await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
    await p.locator('#sayInput').fill('Keep this draft');
    for (const dismiss of ['cancel', 'escape', 'outside']) {
      await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
      await p.locator('#petVoice').waitFor({ state: 'visible' });
      assert.equal(await p.locator('#petVoiceNo').evaluate(el => el === document.activeElement), true);
      const box = await p.locator('#petVoice').boundingBox();
      assert.ok(box.x >= 0 && box.x + box.width <= width, 'prompt fits the viewport');
      if (dismiss === 'cancel') await p.locator('#petVoiceNo').click();
      else if (dismiss === 'escape') await p.keyboard.press('Escape');
      else await p.locator('#stageArea').click({ position: { x: 20, y: 300 } });
      await p.locator('#petVoice').waitFor({ state: 'hidden' });
      if (dismiss !== 'outside') assert.equal(await p.locator('#fsBtn').evaluate(el => el === document.activeElement), true);
      assert.equal(await p.locator('#petVoice').evaluate(el => el.contains(document.activeElement)), false);
      assert.equal(await p.locator('#voiceOutToggle').isChecked(), false);
      assert.equal(await p.locator('#sayInput').inputValue(), 'Keep this draft');
      await pressed(p, 'powerBtn', true); await pressed(p, 'micBtn', true); await pressed(p, 'camBtn', true);
      assert.equal(await p.evaluate(() => fixture.streams.every(s => s.getTracks().every(t => t.readyState === 'live'))), true);
      assert.equal(calls, 0);
    }
    assert.equal(await p.evaluate(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog')).length), 1);
  }
});

test('muted handoff asks after installation and ignores repeated confirmation during opening', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: { ...localPet, installed: false } });
  await p.locator('#t-set').click(); await p.locator('#voiceOutToggle').uncheck();
  await p.route('**/api/pet/install', route => route.fulfill({ json: { ok: true } }));
  let calls = 0, finish;
  await p.route('**/api/pet/open', async route => {
    calls++; await new Promise(resolve => { finish = resolve; });
    await route.fulfill({ json: { ok: true } });
  });
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petInstallBtn').click();
  await p.locator('#petVoice').waitFor({ state: 'visible' });
  assert.equal(calls, 0);
  await p.keyboard.press('Shift+Tab');
  assert.equal(await p.locator('#petVoiceYes').evaluate(el => el === document.activeElement), true);
  await p.keyboard.press('Enter');
  await p.waitForFunction(() => petVoiceYes.disabled);
  await p.locator('#petVoiceYes').evaluate(el => el.click());
  await p.waitForFunction(() => powerDetail.textContent.includes('opening'));
  assert.equal(calls, 1);
  finish();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.equal(await p.locator('#voiceOutToggle').isChecked(), true);
});

test('the install prompt keeps its words on Windows and names the Linux download', async t => {
  const cases = [
    [{}, 'One small install first', 'Her desktop window needs pywebview. Install it into her brain environment to continue.'],
    [{ download_mb: 220 }, 'A one-time download first', 'Her desktop window needs Qt6 WebEngine (pywebview and ' +
      'PyQt6-WebEngine): about 220 MB from PyPI into her brain environment, once. It can take several minutes.'],
  ];
  for (const [extra, title, note] of cases) {
    const p = await open(t, undefined, 1, true, { petInfo: { ...localPet, installed: false, ...extra } });
    await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
    await p.locator('#petSetup').waitFor({ state: 'visible' });
    assert.equal(await p.locator('#petSetupTitle').textContent(), title);
    assert.equal(await p.locator('#petSetup .note').textContent(), note);
  }
});

test('on Linux the install answers at once and the page follows it until her window opens or it fails', async t => {
  const linux = { ...localPet, installed: false, download_mb: 220 };
  // joined: the page was loaded again while pip ran; Desktop pet then waits for that install
  for (const outcome of ['installed', 'failed', 'joined']) {
    const p = await open(t, undefined, 1, true, { petInfo: linux });
    const ended = outcome === 'failed'
      ? { ...linux, install_error: 'ERROR: No matching distribution found for PyQt6-WebEngine-Qt6' }
      : { ...linux, installed: true };
    let posted = outcome === 'joined', polls = 0, opened = 0;
    const labels = [];
    await p.route('**/api/pet', route => route.fulfill({ json: !posted ? linux
      : ++polls <= 2 ? { ...linux, installing: true, install_mb: 88.6 } : ended }));
    await p.route('**/api/pet/install', route => { posted = true; return route.fulfill({ json: { ok: true, installing: true } }); });
    await p.route('**/api/pet/open', route => { opened++; return route.fulfill({ json: { ok: true } }); });
    await p.exposeFunction('sawLabel', text => labels.push(text));
    await p.evaluate(() => new MutationObserver(() => window.sawLabel(petInstallBtn.textContent))
      .observe(petInstallBtn, { childList: true, characterData: true, subtree: true }));
    await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
    await p.locator('#petSetup').waitFor({ state: 'visible' });
    if (outcome !== 'joined') await p.locator('#petInstallBtn').click();
    await p.waitForFunction(() => petInstallBtn.textContent.startsWith('Installing'));
    await p.waitForFunction(() => !petInstallBtn.disabled && petInstallBtn.textContent === 'Install and open',
      null, { timeout: 15000 });
    assert.ok(labels.includes('Installing… 89 MB'), labels.join(' | '));
    if (outcome === 'failed') {
      assert.equal(opened, 0);
      assert.match(await p.locator('.oa-toast').textContent(), /No matching distribution found for PyQt6-WebEngine-Qt6/);
      assert.equal(await p.locator('#petSetup').isVisible(), true);
    } else {
      await p.locator('#petAway').waitFor({ state: 'visible' });
      assert.equal(opened, 1, outcome);
    }
  }
});

test('idle native handoff retains voice-output choice until power is switched on', async t => {
  for (const voice_output of [false, true]) {
    const p = await open(t, undefined, 1, true, { pet: true, host: true,
      handover: { power: false, mic: false, voice_output, audio: { mic: '', speaker: '' } } });
    await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
    assert.equal(await p.locator('#voiceOutToggle').isChecked(), voice_output);
    await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
    await p.waitForFunction(() => fixture.sockets.find(s => s.url.includes('/ws/dialog'))?.sent.length);
    const first = await p.evaluate(() => JSON.parse(fixture.sockets.find(s => s.url.includes('/ws/dialog')).sent[0]));
    assert.deepEqual(first, { type: 'settings', voice_output });
  }
});

test('desktop pet handoff takes the microphone along, keeps the camera and the draft, and returns to the browser', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  let out = false, closes = 0;
  // Her window stays open until the page closes it, so the 2.5 s status poll cannot end the away state early.
  await p.route('**/api/pet', route => route.fulfill({ json: { ...localPet, running: out } }));
  await p.route('**/api/pet/open', async route => {
    assert.deepEqual(route.request().postDataJSON(), { power: true, mic: true, voice_output: true, audio: { mic: '', speaker: '' }, camera: '' });
    assert.equal(route.request().headers()['x-build-f-action'], 'open-pet');
    out = true;
    await route.fulfill({ json: { ok: true } });
  });
  await p.route('**/api/pet/close', route => { closes++; out = false; return route.fulfill({ json: { ok: true, had_session: true } }); });
  await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
  await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.locator('#sayInput').fill('Keep my draft');
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  // her session and the microphone go with her; the camera goes on here, and she sees it out there
  const live = () => p.evaluate(() => fixture.streams.map(s => s.getTracks()[0].kind + ' ' + s.getTracks()[0].readyState));
  assert.deepEqual(await live(), ['audio ended', 'video live']);
  await pressed(p, 'micBtn', false); await pressed(p, 'camBtn', true);
  assert.equal(await p.evaluate(() => fixture.paused), true);
  assert.equal(await p.locator('#petAwayTitle').evaluate(e => e === document.activeElement), true);
  const count = await p.evaluate(() => fixture.requests.length);
  await p.keyboard.press('m');
  assert.equal(await p.evaluate(() => fixture.requests.length), count, 'the microphone is hers out there');
  // Focus rests on the title, one Tab before the button: a stray Space or Enter does not call her back.
  await p.keyboard.press('Space'); await p.keyboard.press('Enter');
  await p.keyboard.press('Tab');
  assert.equal(await p.locator('#petBackBtn').evaluate(e => e === document.activeElement), true);
  assert.equal(await p.locator('#petAway').isVisible(), true);
  await p.keyboard.press('Enter');
  await p.locator('#petAway').waitFor({ state: 'hidden' });
  assert.equal(closes, 1, 'only the button itself closes her window');
  await pressed(p, 'powerBtn', true);
  assert.equal(await p.evaluate(() => fixture.paused), false);
  assert.equal(await p.locator('#sayInput').inputValue(), 'Keep my draft');
  assert.equal(await p.locator('#fsBtn').evaluate(e => e === document.activeElement), true);
});

test('failed desktop handoff restores the session and mic without losing the draft', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await p.route('**/api/pet/open', route => route.fulfill({ json: { ok: false, reason: 'Window failed' } }));
  await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
  await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
  await p.locator('#sayInput').fill('Retry this');
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.waitForFunction(() => fixture.sockets.filter(s => s.url.includes('/ws/dialog')).length === 2);
  await pressed(p, 'micBtn', true); await pressed(p, 'powerBtn', true);
  assert.equal(await p.locator('#petAway').isHidden(), true);
  assert.equal(await p.locator('#sayInput').inputValue(), 'Retry this');
  await p.locator('#powerBtn').click(); await noTracks(p);
});

test('Desktop pet has its own button in the dock and makes the same move as the expand menu', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  let out = false, closes = 0;
  const opens = [];
  await p.route('**/api/pet', route => route.fulfill({ json: { ...localPet, running: out } }));
  await p.route('**/api/pet/open', async route => {
    opens.push([route.request().postDataJSON(), route.request().headers()['x-build-f-action']]);
    out = true;
    await route.fulfill({ json: { ok: true } });
  });
  await p.route('**/api/pet/close', route => { closes++; out = false; return route.fulfill({ json: { ok: true, had_session: true } }); });
  await p.locator('#petDockBtn').waitFor({ state: 'visible' });
  const dock = await p.evaluate(() => [...document.querySelectorAll('.u-dock > button')].filter(b => !b.hidden && getComputedStyle(b).display !== 'none').map(b => b.id));
  assert.deepEqual(dock, ['powerBtn', 'micBtn', 'camBtn', 'screenBtn', 'petDockBtn', 'stopBtn']);
  assert.deepEqual(await p.evaluate(() => [petDockBtn.title, petDockBtn.textContent.trim(), petDockBtn.querySelector('use').getAttribute('href')]),
    ['Desktop pet — she moves onto your desktop', 'Desktop pet', '#i-pet']);
  assert.equal(await p.locator('symbol#i-pet').count(), 1, 'its icon is drawn');
  await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  await p.locator('#sayInput').fill('Keep my draft');
  await p.locator('#petDockBtn').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.deepEqual(opens, [[{ power: true, mic: false, voice_output: true, audio: { mic: '', speaker: '' }, camera: '' }, 'open-pet']]);
  await pressed(p, 'camBtn', true); await pressed(p, 'screenBtn', true);      // both go on while she is out
  assert.equal(await p.locator('#petDockBtn').isVisible(), false, 'not offered while she is out');
  assert.equal(await p.locator('#petAwayTitle').evaluate(e => e === document.activeElement), true);
  await p.locator('#petBackBtn').click();
  await p.locator('#petAway').waitFor({ state: 'hidden' });
  assert.equal(closes, 1);
  await pressed(p, 'powerBtn', true);
  assert.equal(await p.locator('#sayInput').inputValue(), 'Keep my draft');
  assert.equal(await p.locator('#petDockBtn').evaluate(e => e === document.activeElement), true, 'the focus is back on the button that sent her');
  // the expand menu's entry is still there and makes the same move
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.deepEqual(opens[1], opens[0]);
  await p.locator('#petBackBtn').click();
  await p.locator('#petAway').waitFor({ state: 'hidden' });
  assert.equal(await p.locator('#fsBtn').evaluate(e => e === document.activeElement), true);
});

test('asked from the dock, the questions of Desktop pet open above it and give the focus back to its button', async t => {
  for (const width of [1440, 560]) {
    const p = await open(t, { width, height: 915 }, 1, true, { petInfo: { ...localPet, installed: false } });
    let calls = 0;
    await p.route('**/api/pet/open', route => { calls++; return route.fulfill({ json: { ok: true } }); });
    const place = async () => {
      const [box, dock, stage] = await Promise.all(['#petSetup', '.u-dock', '#stageArea'].map(s => p.locator(s).boundingBox()));
      return { fits: box.x >= stage.x && box.x + box.width <= stage.x + stage.width, above: box.y + box.height <= dock.y,
        centred: Math.abs(box.x + box.width / 2 - (dock.x + dock.width / 2)) < 2, top: box.y - stage.y };
    };
    await p.locator('#petDockBtn').click();
    await p.locator('#petSetup').waitFor({ state: 'visible' });
    assert.deepEqual({ ...(await place()), top: 0 }, { fits: true, above: true, centred: true, top: 0 }, 'the install note at ' + width);
    assert.equal(await p.locator('#petInstallBtn').evaluate(el => el === document.activeElement), true);
    await p.locator('#petDockBtn').click();                       // a second click closes the note again
    await p.locator('#petSetup').waitFor({ state: 'hidden' });
    await p.locator('#petDockBtn').click();
    await p.locator('#petSetup').waitFor({ state: 'visible' });
    await p.keyboard.press('Escape');
    await p.locator('#petSetup').waitFor({ state: 'hidden' });
    assert.equal(await p.locator('#petDockBtn').evaluate(el => el === document.activeElement), true);
    await p.locator('#petDockBtn').click();
    await p.locator('#petInstallNo').click();
    await p.locator('#petSetup').waitFor({ state: 'hidden' });
    assert.equal(await p.locator('#petDockBtn').evaluate(el => el === document.activeElement), true, 'Not now, at ' + width);
    // asked from the expand menu, the note opens under the stage tools as before
    await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
    await p.locator('#petSetup').waitFor({ state: 'visible' });
    assert.equal((await place()).top < 100, true, 'under the stage tools at ' + width);
    await p.locator('#petInstallNo').click();
    await p.locator('#petSetup').waitFor({ state: 'hidden' });
    assert.equal(await p.locator('#fsBtn').evaluate(el => el === document.activeElement), true);
    assert.equal(calls, 0);
  }
});

test('asked from the dock with spoken replies off, Desktop pet asks above the dock and Cancel returns to its button', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await p.locator('#t-set').click(); await p.locator('#voiceOutToggle').uncheck();
  let calls = 0, payload;
  await p.route('**/api/pet/open', route => { calls++; payload = route.request().postDataJSON(); return route.fulfill({ json: { ok: true } }); });
  await p.locator('#petDockBtn').click();
  await p.locator('#petVoice').waitFor({ state: 'visible' });
  const [box, dock] = await Promise.all(['#petVoice', '.u-dock'].map(s => p.locator(s).boundingBox()));
  assert.ok(box.y + box.height <= dock.y, 'the question is above the dock');
  assert.equal(calls, 0);
  await p.locator('#petVoiceNo').click();
  await p.locator('#petVoice').waitFor({ state: 'hidden' });
  assert.equal(await p.locator('#petDockBtn').evaluate(el => el === document.activeElement), true);
  await p.locator('#petDockBtn').click();
  await p.locator('#petVoice').waitFor({ state: 'visible' });
  await p.locator('#petDockBtn').click();                         // a second click closes the question again
  await p.locator('#petVoice').waitFor({ state: 'hidden' });
  await p.waitForTimeout(300);
  assert.equal(await p.locator('#petVoice').isHidden(), true, 'and it stays closed');
  assert.equal(calls, 0);
  await p.locator('#petDockBtn').click();
  await p.locator('#petVoiceYes').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.equal(calls, 1);
  assert.equal(payload.voice_output, true);
});

test('the dock offers Desktop pet only where her desktop window can open', async t => {
  // another device (a phone, another computer), a system without her window, and her desktop window itself
  for (const [options, where] of [[{}, 'another device'], [{ petInfo: { supported: false, local: true } }, 'a system without her window'],
    [{ pet: true, host: true }, 'her desktop window']]) {
    const p = await open(t, undefined, 1, true, options);
    const info = await p.evaluate(() => fetch('/api/pet').then(r => r.json()));
    assert.equal(!!options.pet || !(info.supported && info.local), true, 'the gateway says so: ' + where);
    await p.waitForTimeout(500);
    assert.deepEqual(await p.evaluate(() => [petDockBtn.hidden, petBtn.hidden]), [true, true], where);
  }
});

test('pressed with the keyboard, the dock\'s Desktop pet button keeps the focus while it works and when the move fails', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  let finish, asked = 0;
  await p.route('**/api/pet/open', async route => {
    asked++;
    await new Promise(resolve => { finish = resolve; });
    await route.fulfill({ json: { ok: false, reason: 'Window failed' } });
  });
  await p.locator('#petDockBtn').focus();
  await p.keyboard.press('Enter');
  await p.waitForFunction(() => petDockBtn.getAttribute('aria-disabled') === 'true');
  assert.deepEqual(await p.evaluate(() => [petDockBtn.disabled, petDockBtn === document.activeElement, petBtn.disabled]), [false, true, true],
    'dimmed, not switched off: the focus stays on it');
  await p.keyboard.press('Enter');                                 // a second press meanwhile asks for nothing
  while (!finish) await p.waitForTimeout(20);                      // her window is being asked for
  await p.keyboard.press('Enter');
  await p.waitForTimeout(150);
  assert.equal(asked, 1, 'no second request while the first is open');
  finish();
  await toastSays(p, 'Window failed');
  await p.waitForFunction(() => !petDockBtn.hasAttribute('aria-disabled') && !petBtn.disabled);
  assert.equal(await p.locator('#petDockBtn').evaluate(el => el === document.activeElement), true);
  assert.equal(await p.locator('#petAway').isHidden(), true);
});

test('a narrow dock leaves Desktop pet to the expand menu and keeps its two rows', async t => {
  const p = await open(t, { width: 400, height: 860 }, 1, true, { petInfo: localPet });
  await p.waitForFunction(() => !petBtn.hidden);
  assert.equal(await p.evaluate(() => getComputedStyle(petDockBtn).display), 'none');
  const rows = await p.evaluate(() => [powerBtn, screenBtn, stopBtn].map(b => Math.round(b.getBoundingClientRect().top)));
  assert.equal(new Set(rows).size, 1, 'the buttons share one row: ' + rows);
  await p.locator('#fsBtn').click();
  assert.equal(await p.locator('#petBtn').isVisible(), true);
});

test('big, a notice that comes while a question of Desktop pet is open above the dock goes above the question', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: { ...localPet, installed: false } });
  await p.route('**/api/pet/install', route => route.fulfill({ json: { ok: false, reason: 'The install failed in this test.' } }));
  await p.keyboard.press('w');
  await p.waitForFunction(() => stageArea.classList.contains('u-big'));
  await p.locator('#petDockBtn').click();
  await p.locator('#petSetup').waitFor({ state: 'visible' });
  await p.locator('#petInstallBtn').click();
  await toastSays(p, 'The install failed in this test.');
  await p.waitForTimeout(500);
  const [note, notice, dock] = await Promise.all(['#petSetup', '.oa-toast', '.u-dock'].map(s => p.locator(s).last().boundingBox()));
  assert.equal(await p.locator('#petSetup').isVisible(), true);
  assert.ok(notice.y + notice.height <= note.y, `the notice (${Math.round(notice.y + notice.height)}) ends above the note (${Math.round(note.y)})`);
  assert.ok(note.y + note.height <= dock.y, 'the note is above the dock');
  await p.keyboard.press('Escape');
  await p.locator('#petSetup').waitFor({ state: 'hidden' });
  assert.equal(await p.evaluate(() => document.documentElement.style.getPropertyValue('--u-ask-top')), '', 'closed, notices are back above the dock');
});

test('returning from the pet retries failures and notices when its native window closes', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: { ...localPet, running: true } });
  await p.locator('#petAway').waitFor({ state: 'visible' });
  let attempts = 0;
  await p.route('**/api/pet/close', route => route.fulfill({ json: ++attempts === 1
    ? { ok: false, reason: 'Window could not close' } : { ok: true, had_session: false } }));
  await p.locator('#petBackBtn').click();
  await p.waitForFunction(() => !petBackBtn.disabled);
  assert.equal(await p.locator('#petAway').isVisible(), true);
  assert.equal(await p.evaluate(() => fixture.paused), true);
  await p.locator('#petBackBtn').click();
  await p.locator('#petAway').waitFor({ state: 'hidden' });
  assert.equal(attempts, 2);
  assert.equal(await p.evaluate(() => fixture.paused), false);
  await pressed(p, 'powerBtn', false);

  const external = await open(t, undefined, 1, true, { petInfo: { ...localPet, running: true } });
  await external.locator('#petAway').waitFor({ state: 'visible' });
  await external.route('**/api/pet', route => route.fulfill({ json: localPet }));
  await external.locator('#petAway').waitFor({ state: 'hidden' });
  assert.equal(await external.evaluate(() => fixture.paused), false);
  assert.equal(await external.locator('#fsBtn').evaluate(e => !e.closest('[inert]')), true);
  await external.locator('#powerBtn').click(); await pressed(external, 'powerBtn', true);
});

test('desktop pet setup dismisses and retries; remote pages do not expose host controls', async t => {
  const remote = await open(t, { width: 412, height: 915 }, 1, true);
  await remote.locator('#fsBtn').click();
  assert.equal(await remote.locator('#petBtn').isHidden(), true);
  const p = await open(t, { width: 412, height: 915 }, 1, true, { petInfo: { ...localPet, installed: false } });
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petSetup').waitFor({ state: 'visible' });
  assert.equal(await p.locator('#petInstallBtn').evaluate(e => e === document.activeElement), true);
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#petSetup').isHidden(), true);
  assert.equal(await p.locator('#fsBtn').evaluate(e => e === document.activeElement), true);
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.route('**/api/pet/install', route => route.fulfill({ json: { ok: false, reason: 'Install failed' } }));
  await p.locator('#petInstallBtn').click();
  await p.waitForFunction(() => !petInstallBtn.disabled && petInstallBtn.textContent === 'Install and open');
  assert.equal(await p.locator('#petSetup').isVisible(), true);
  await p.locator('#petInstallNo').click();
  assert.equal(await p.locator('#petSetup').isHidden(), true);
});

test('native pet handover takes over power and microphone once with a pet-owned socket', async t => {
  const p = await open(t, { width: 320, height: 560 }, 1, true,
    { pet: true, host: true, handover: { power: true, mic: true } });
  await pressed(p, 'powerBtn', true); await pressed(p, 'micBtn', true);
  assert.equal(await p.evaluate(() => fixture.sockets.find(s => s.url.includes('/ws/dialog')).url.endsWith('?pet=1')), true);
  assert.equal(await p.evaluate(() => fixture.hostCalls.filter(c => c[0] === 'handover').length), 1);
  await p.locator('#powerBtn').click(); await noTracks(p);
});

const petAudioDevices = [
  { kind: 'audioinput', deviceId: 'native-mic', label: 'USB microphone' },
  { kind: 'audiooutput', deviceId: 'native-speaker', label: 'Headphones' },
];

test('web handoff sends device names rather than browser-specific IDs', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet,
    mediaDevices: petAudioDevices.map(d => ({ ...d, deviceId: d.deviceId.replace('native-', 'web-') })),
    savedDevices: { mic: 'web-mic', speaker: 'web-speaker' } });
  let received;
  await p.route('**/api/pet/open', route => { received = route.request().postDataJSON(); return route.fulfill({ json: { ok: true } }); });
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  assert.deepEqual(received, { power: false, mic: false, voice_output: true, audio: { mic: 'USB microphone', speaker: 'Headphones' }, camera: '' });
});

test('a pick the page cannot name moves as the system default, with a notice, and stays saved', async t => {
  const webDevices = petAudioDevices.map(d => ({ ...d, deviceId: d.deviceId.replace('native-', 'web-') }));
  for (const [savedDevices, mediaDevices, audio, notice] of [
    [{ mic: 'gone-mic' }, undefined, { mic: '', speaker: '' }, /microphone you picked was not found/],
    [{ mic: 'gone-mic', speaker: 'web-speaker' }, webDevices, { mic: '', speaker: 'Headphones' }, /microphone you picked was not found/],
    [{ mic: 'web-mic', speaker: 'web-speaker' }, webDevices.map(d => ({ ...d, label: '' })), { mic: '', speaker: '' },
      /microphone and speaker you picked were not found/],
  ]) {
    const p = await open(t, undefined, 1, true, { petInfo: localPet, mediaDevices, savedDevices });
    let received;
    await p.route('**/api/pet/open', route => { received = route.request().postDataJSON(); return route.fulfill({ json: { ok: true } }); });
    await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
    await p.locator('#petAway').waitFor({ state: 'visible' });
    assert.deepEqual(received, { power: false, mic: false, voice_output: true, audio, camera: '' });
    assert.match(await p.locator('.oa-toast').textContent(), notice);
    assert.equal(await p.evaluate(() => localStorage.getItem('openamika-micDevice')), savedDevices.mic);
  }
});

test('native handoff resolves different device IDs before microphone capture and output', async t => {
  const p = await open(t, undefined, 1, true, { pet: true, host: true, mediaDevices: petAudioDevices,
    savedDevices: { mic: 'old-native-mic', speaker: 'old-native-speaker' },
    handover: { power: true, mic: true, audio: { mic: 'USB microphone', speaker: 'Headphones' } } });
  await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
  assert.deepEqual(await p.evaluate(() => [OA.devices.get('mic'), OA.devices.get('speaker')]), ['native-mic', 'native-speaker']);
  assert.equal(await p.evaluate(() => fixture.requests[0].audio.deviceId.exact), 'native-mic');
  assert.equal(await p.evaluate(() => fixture.sinks.at(-1)), 'native-speaker');
  assert.deepEqual(await p.evaluate(() => fixture.hostCalls.find(c => c[0] === 'handover_done')), ['handover_done', null]);
  assert.match(await p.locator('#powerBtn').getAttribute('title'), /Headphones/);
  await p.locator('#powerBtn').click(); await noTracks(p);
});

test('audio selection with the microphone off never opens a capture stream', async t => {
  const p = await open(t, undefined, 1, true, { pet: true, host: true, mediaDevices: petAudioDevices,
    handover: { power: false, mic: false, audio: { mic: 'USB microphone', speaker: 'Headphones' } } });
  await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
  assert.equal(await p.evaluate(() => fixture.requests.length), 0);
  assert.equal(await p.evaluate(() => fixture.sinks.at(-1)), 'native-speaker');
  await pressed(p, 'micBtn', false); await pressed(p, 'powerBtn', false);
});

test('system-default handoff clears stale pet selections', async t => {
  const p = await open(t, undefined, 1, true, { pet: true, host: true, mediaDevices: petAudioDevices,
    savedDevices: { mic: 'old-mic', speaker: 'old-speaker' },
    handover: { power: false, mic: false, audio: { mic: '', speaker: '' } } });
  await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
  assert.deepEqual(await p.evaluate(() => [OA.devices.get('mic'), OA.devices.get('speaker')]), ['', '']);
  assert.equal(await p.evaluate(() => fixture.sinks.at(-1)), '');
  assert.equal(await p.evaluate(() => fixture.requests.length), 0);
});

test('missing or ambiguous devices and output failures reject the native handoff', async t => {
  for (const scenario of ['missing', 'ambiguous', 'output', 'input']) {
    const p = await open(t, undefined, 1, true, { pet: true, host: true,
      mediaDevices: scenario === 'missing' ? [] : scenario === 'ambiguous'
        ? [...petAudioDevices, { ...petAudioDevices[0], deviceId: 'second-mic' }] : petAudioDevices,
      outputFailure: scenario === 'output', inputFailure: scenario === 'input', savedDevices: { mic: 'previous-mic', speaker: 'previous-speaker' },
      handover: { power: true, mic: true, audio: { mic: 'USB microphone', speaker: 'Headphones' } } });
    await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover_done'));
    assert.ok(await p.evaluate(() => fixture.hostCalls.find(c => c[0] === 'handover_done')[1]), scenario);
    assert.equal(await p.evaluate(() => fixture.requests.length), scenario === 'input' ? 1 : 0, scenario + ': no fallback input capture');
    await noTracks(p);
    assert.deepEqual(await p.evaluate(() => [OA.devices.get('mic'), OA.devices.get('speaker')]), ['previous-mic', 'previous-speaker']);
    await pressed(p, 'powerBtn', false);
  }
});

test('the webcam stays on through a failed move, a successful one, and her way back', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  let success = false;
  await p.route('**/api/pet/open', route => route.fulfill({ json: { ok: success, reason: 'Audio device unavailable' } }));
  await p.route('**/api/pet/close', route => route.fulfill({ json: { ok: true, had_session: false } }));
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.waitForFunction(() => !petBtn.disabled);
  await pressed(p, 'camBtn', true);
  assert.equal(await p.evaluate(() => fixture.streams[0].getVideoTracks()[0].readyState), 'live');
  success = true;
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();
  await p.locator('#petAway').waitFor({ state: 'visible' });
  await pressed(p, 'camBtn', true);
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
  await pressed(p, 'camBtn', true);
  assert.equal(await p.evaluate(() => fixture.streams[0].getVideoTracks()[0].readyState), 'live');
  assert.equal(await p.evaluate(() => fixture.requests.length), 1, 'one camera all the way: it was never opened again');
});

test('scene, expand menu, and transcript dismiss with focus restored; draft text survives', async t => {
  const p = await open(t);
  await p.locator('#sceneBtn').click();
  await p.locator('#bgBlur').focus();
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#scenePanel').isHidden(), true);
  assert.equal(await p.locator('#sceneBtn').evaluate(e => e === document.activeElement), true);
  await p.locator('#fsBtn').click();
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#expandMenu').isHidden(), true);
  await p.locator('#fsBtn').click();
  await p.locator('[data-mode="window"]').click();
  await p.locator('#sayInput').fill('Keep this draft');
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#stageArea').evaluate(e => e.classList.contains('u-big')), false);
  assert.equal(await p.locator('#sayInput').inputValue(), 'Keep this draft');
  await p.locator('#fsBtn').click();
  await p.locator('[data-mode="window"]').click();
  await p.locator('#drawerBtn').click();
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#drawer').isHidden(), true);
  assert.equal(await p.locator('#drawerBtn').evaluate(e => e === document.activeElement), true);
});

test('Escape on the donation dialog closes only the dialog; Fill window needs its own Escape', async t => {
  const p = await open(t);
  await p.locator('#fsBtn').click();
  await p.locator('[data-mode="window"]').click();
  // Kiosk mode never opens the dialog by itself: show it as its timer would.
  await p.evaluate(() => { document.getElementById('donate-modal').hidden = false; });
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#donate-modal').isHidden(), true);
  assert.equal(await p.locator('#stageArea').evaluate(e => e.classList.contains('u-big')), true);
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('#stageArea').evaluate(e => e.classList.contains('u-big')), false);
});

test('rapid reconnect ignores stale socket callbacks and sends text once', async t => {
  const p = await open(t);
  await p.locator('#powerBtn').click();
  await pressed(p, 'powerBtn', true);
  await p.waitForFunction(() => fixture.sockets[0].readyState === 1);
  await p.evaluate(() => { powerBtn.click(); powerBtn.click(); });
  await p.waitForFunction(() => fixture.sockets[1]?.readyState === 1);
  await p.evaluate(() => fixture.sockets[0].onclose({}));
  await p.locator('#sayInput').fill('Hello');
  assert.equal(await p.locator('#sayBtn').isEnabled(), true);
  await p.locator('#sayBtn').click();
  assert.equal(await p.evaluate(() => fixture.sockets[1].sent.filter(s => typeof s === 'string' && JSON.parse(s).type === 'text').length), 1);
  assert.equal(await p.locator('#sayInput').inputValue(), '');
  await p.locator('#sayInput').fill('Retain on reconnect');
  await p.evaluate(() => { fixture.sockets[1].readyState = 3; fixture.sockets[1].onclose({}); });
  assert.equal(await p.locator('#sayBtn').isDisabled(), true);
  await p.waitForFunction(() => fixture.sockets[2]?.readyState === 1);
  assert.equal(await p.locator('#sayInput').inputValue(), 'Retain on reconnect');
});

test('disconnect clears thinking immediately and cancels its timer without affecting a new socket', async t => {
  const p = await open(t, undefined, 1, true);
  await p.clock.install();
  await p.locator('#powerBtn').click();
  await p.waitForFunction(() => fixture.sockets[0]?.readyState === 1);
  const think = socket => p.evaluate(index => fixture.sockets[index].onmessage({
    data: JSON.stringify({ type: 'ai_surface_done', mode: 'think', surface_tts_done: true }),
  }), socket);
  await think(0);
  assert.equal(await p.evaluate(() => fixture.busy), true, 'waiting for the deep reply shows thinking');
  await p.locator('#powerBtn').click();
  assert.equal(await p.evaluate(() => fixture.busy), false, 'Power off clears thinking immediately');
  assert.equal(await p.locator('#powerState').textContent(), 'Offline');
  const historyLength = await p.evaluate(() => fixture.busyHistory.length);
  await p.clock.fastForward(120001);
  assert.equal(await p.evaluate(() => fixture.busyHistory.length), historyLength, 'the canceled safety timer never fires');
  assert.equal(await p.evaluate(() => fixture.sockets.length), 1, 'explicit disconnect does not reconnect');
  await p.locator('#powerBtn').click();
  await p.waitForFunction(() => fixture.sockets[1]?.readyState === 1);
  await think(1);
  await p.evaluate(() => fixture.sockets[0].onclose({}));
  assert.equal(await p.evaluate(() => fixture.busy), true, 'old close cannot clear thinking on the new connection');
  await p.evaluate(() => fixture.sockets[1].onmessage({ data: JSON.stringify({ type: 'ai_deep_done' }) }));
  assert.equal(await p.evaluate(() => fixture.busy), false, 'the new reply clears its own thinking state');
});

test('camera off cancels a pending permission request and stops its late stream', async t => {
  const p = await open(t);
  await p.evaluate(() => { fixture.holdMedia = true; });
  await p.locator('#camBtn').click();
  await p.waitForFunction(() => fixture.pending.length === 1);
  await p.locator('#camBtn').click();
  await p.evaluate(() => fixture.pending.shift()());
  await p.waitForFunction(() => fixture.streams.length === 1);
  await noTracks(p);
  await pressed(p, 'camBtn', false);
  assert.equal(await p.locator('#camPip').isHidden(), true);
});

test('camera restart ignores an old socket closing; preview hiding keeps camera on', async t => {
  const p = await open(t);
  await p.locator('#camBtn').click();
  await pressed(p, 'camBtn', true);
  await p.locator('#t-set').click();
  await p.locator('#camSelect').selectOption({ index: 1 });
  await p.waitForFunction(() => fixture.streams.length === 2 && fixture.sockets.length === 2);
  await p.evaluate(() => fixture.sockets[0].onclose({}));
  await pressed(p, 'camBtn', true);
  await p.locator('#camPip').focus();
  await p.keyboard.press('ArrowRight');
  await p.keyboard.press('Enter');
  await p.locator('#pipHideBtn').click();
  assert.equal(await p.locator('#camPip').evaluate(e => e.classList.contains('collapsed')), true);
  assert.equal(await p.evaluate(() => fixture.streams[1].getTracks()[0].readyState), 'live');
  assert.ok(await p.evaluate(() => localStorage.getItem('openamika-camPipPos')));
  await p.locator('#camBtn').click();
  await noTracks(p);
  await p.reload();
  assert.equal(await p.locator('#camPip').evaluate(e => e.classList.contains('collapsed')), true);
});

test('disconnect cancels pending microphone capture; permission denial can be retried', async t => {
  const p = await open(t);
  await p.evaluate(() => { fixture.holdMedia = true; });
  await p.locator('#micBtn').click();
  await p.waitForFunction(() => fixture.pending.length === 1);
  await p.locator('#powerBtn').click();
  await p.evaluate(() => fixture.pending.shift()());
  await p.waitForFunction(() => fixture.streams.length === 1);
  await noTracks(p);
  await pressed(p, 'micBtn', false);
  await p.evaluate(() => { fixture.holdMedia = false; fixture.denyMedia = true; });
  await p.locator('#micBtn').click();
  await p.waitForFunction(() => document.querySelector('.oa-toast')?.textContent.includes('refused'));
  await p.evaluate(() => { fixture.denyMedia = false; });
  await p.locator('#micBtn').click();
  await pressed(p, 'micBtn', true);
  await p.locator('#micBtn').click();
  await noTracks(p);
});

test('a refused microphone switch turns the microphone off and the status says so', async t => {
  const p = await open(t);
  await p.locator('#powerBtn').click(); await pressed(p, 'powerBtn', true);
  await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
  assert.equal(await p.locator('#powerState').textContent(), 'Listening');
  await p.locator('#t-set').click();
  await p.evaluate(() => { fixture.denyMedia = true; });
  await p.locator('#micSelect').selectOption({ index: 1 });
  await p.waitForFunction(() => document.querySelector('.oa-toast')?.textContent.includes('refused'));
  await pressed(p, 'micBtn', false);
  assert.equal(await p.locator('#powerState').textContent(), 'Online');
  assert.equal(await p.locator('#powerDetail').textContent(), 'mic off');
  await noTracks(p);
  await p.evaluate(() => { fixture.denyMedia = false; });
  await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
  assert.equal(await p.locator('#powerState').textContent(), 'Listening');
  await p.locator('#micBtn').click(); await noTracks(p);
});

test('a microphone that cannot be wired up is closed again and can be retried', async t => {
  const p = await open(t);
  await p.evaluate(() => {
    const create = AudioContext.prototype.createMediaStreamSource;
    AudioContext.prototype.createMediaStreamSource = function() {
      AudioContext.prototype.createMediaStreamSource = create;
      throw new DOMException('Test source failure', 'InvalidStateError');
    };
  });
  await p.locator('#micBtn').click();
  await p.waitForFunction(() => document.querySelector('.oa-toast')?.textContent.includes('could not start'));
  await pressed(p, 'micBtn', false);
  await noTracks(p);
  assert.equal(await p.evaluate(() => fixture.streams.length), 1);
  assert.equal(await p.locator('#powerState').textContent(), 'Online');
  await p.locator('#micBtn').click(); await pressed(p, 'micBtn', true);
  await p.locator('#micBtn').click(); await noTracks(p);
});

test('an unplugged saved camera falls back to the default without losing its preference', async t => {
  const p = await open(t);
  await p.evaluate(() => localStorage.setItem('openamika-camDevice', 'missing-camera'));
  await p.reload();
  await p.locator('#camBtn').click();
  await pressed(p, 'camBtn', true);
  assert.equal(await p.evaluate(() => fixture.requests.length), 2);
  assert.equal(await p.evaluate(() => localStorage.getItem('openamika-camDevice')), 'missing-camera');
  await p.locator('#camBtn').click();
  await noTracks(p);
});

test('lock persists; shortcuts do not run while typing or repeating', async t => {
  const p = await open(t);
  await p.locator('#lockBtn').click();
  await p.reload();
  await pressed(p, 'lockBtn', true);
  await p.locator('#sayInput').fill('lwmcf');
  await pressed(p, 'lockBtn', true);
  await p.locator('#lockBtn').focus();
  await p.evaluate(() => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: 'l', repeat: true, bubbles: true })));
  await pressed(p, 'lockBtn', true);
});

test('full screen enter/exit restores navigation and a blocked request fills the window', async t => {
  const p = await open(t);
  await p.locator('#fsBtn').click();
  await p.locator('[data-mode="fullscreen"]').click();
  await p.waitForFunction(() => document.fullscreenElement?.id === 'stageArea');
  assert.equal(await p.locator('.oa-nav').evaluate(e => e.inert), true);
  await p.locator('#fsBtn').click();
  await p.waitForFunction(() => !document.fullscreenElement && !document.querySelector('.oa-nav').inert);
  await p.evaluate(() => { stageArea.requestFullscreen = () => Promise.reject(new Error('blocked')); });
  await p.locator('#fsBtn').click();
  await p.locator('[data-mode="fullscreen"]').click();
  await p.waitForFunction(() => stageArea.classList.contains('u-big'));
  await p.locator('#sayInput').focus();
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('.oa-nav').evaluate(e => e.inert), false);
});

test('navigation fits through the compact breakpoint without widening the page', async t => {
  const p = await open(t);
  for (const width of [560, 561, 600, 650, 700, 701, 760, 761]) {
    await p.setViewportSize({ width, height: 900 });
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `no overflow at ${width}px`);
    const stage = await p.locator('#stageArea').boundingBox();
    assert.ok(Math.abs(stage.x - (width - stage.x - stage.width)) < 1, `equal stage margins at ${width}px`);
    await p.locator('.oa-mode button[data-mode="simple"]').click();
    if (width <= 760) {
      assert.equal(await p.evaluate(() => document.documentElement.classList.contains('mode-pro')), true);
      await p.locator('.oa-mode button[data-mode="pro"]').click();
      assert.equal(await p.evaluate(() => document.documentElement.classList.contains('mode-simple')), true);
    }
  }
});

test('compact health indicator is circular and centered, and still opens status details', async t => {
  const p = await open(t);
  for (const width of [390, 561, 700, 760, 761, 1100]) {
    await p.setViewportSize({ width, height: 900 });
    // Read both in one frame: wrapping may move the entire control between two awaited reads.
    const { button, dot } = await p.evaluate(() => ({
      button: navHealth.getBoundingClientRect().toJSON(), dot: navHealthLight.getBoundingClientRect().toJSON(),
    }));
    assert.ok(Math.abs(button.width - button.height) < 1, `circle at ${width}px`);
    assert.ok(Math.abs(button.x + button.width / 2 - dot.x - dot.width / 2) < 1, `centered horizontally at ${width}px`);
    assert.ok(Math.abs(button.y + button.height / 2 - dot.y - dot.height / 2) < 1, `centered vertically at ${width}px`);
    await p.locator('#navHealth').click();
    assert.equal(await p.locator('.oa-health-pop').isVisible(), true);
    await p.keyboard.press('Escape');
    assert.equal(await p.locator('.oa-health-pop').count(), 0);
  }
  await p.setViewportSize({ width: 1101, height: 900 });
  assert.equal(await p.locator('#navHealthLabel').isVisible(), true);
});

test('links wrap only when the active mode needs the space, and wrapped links are centered', async t => {
  const p = await open(t);
  const firstSingleRow = {};
  for (const mode of ['simple', 'pro']) {
    await p.setViewportSize({ width: 760, height: 900 });
    if (!(await p.evaluate(mode => document.documentElement.classList.contains('mode-' + mode), mode))) {
      await p.locator('.oa-mode button.active').click();
    }
    for (let width = 320; width <= 760; width += 10) {
      await p.setViewportSize({ width, height: 900 });
      await p.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await p.evaluate(() => {
        const links = [...document.querySelectorAll('.oa-nav-links a')].filter(e => e.getBoundingClientRect().width);
        const boxes = links.map(e => e.getBoundingClientRect());
        const brand = document.querySelector('.oa-wordmark').getBoundingClientRect();
        return { wrapped: boxes[0].top >= brand.bottom, center: (boxes[0].left + boxes.at(-1).right) / 2,
          overflow: document.documentElement.scrollWidth > innerWidth };
      });
      assert.equal(layout.overflow, false, `${mode} at ${width}px`);
      if (layout.wrapped) assert.ok(Math.abs(layout.center - width / 2) < 1, `centered links: ${mode} at ${width}px`);
      else firstSingleRow[mode] ??= width;
    }
    assert.ok(firstSingleRow[mode] < 760, `${mode} stays on one row before 760px`);
  }
  assert.ok(firstSingleRow.simple < firstSingleRow.pro, 'shorter Simple label leaves room for links sooner');
  // Resize is not required: changing the mode itself must recompute the layout.
  await p.setViewportSize({ width: firstSingleRow.simple, height: 900 });
  await p.locator('.oa-mode button.active').click();
  assert.equal(await p.locator('.oa-nav').evaluate(e => e.classList.contains('oa-nav-wrapped')), false);
  await p.locator('.oa-mode button.active').click();
  assert.equal(await p.locator('.oa-nav').evaluate(e => e.classList.contains('oa-nav-wrapped')), true);
});

test('painted health dot and ring share a center at different display scales', async t => {
  for (const scale of [1, 1.25, 1.5, 2]) {
    const p = await open(t, { width: 650, height: 900 }, scale);
    await p.waitForFunction(() => navHealthLabel.textContent !== 'Checking…');
    await p.addStyleTag({ content: '.oa-health .light { transition: none; }' });
    await p.locator('#navHealthLight').evaluate(e => { e.className = 'light ok'; });
    const b = await p.locator('#navHealth').boundingBox();
    const shot = await p.screenshot({ clip: { x: Math.floor(b.x) - 4, y: Math.floor(b.y) - 4, width: Math.ceil(b.width) + 8, height: Math.ceil(b.height) + 8 } });
    // Decode the actual screenshot in canvas: DOM rectangles alone miss paint-time snapping.
    const centers = await p.evaluate(async base64 => {
      const image = new Image(); image.src = 'data:image/png;base64,' + base64; await image.decode();
      const canvas = document.createElement('canvas'); canvas.width = image.width; canvas.height = image.height;
      const ctx = canvas.getContext('2d'); ctx.drawImage(image, 0, 0);
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const dot = [], ring = [];
      for (let y = 0; y < canvas.height; y++) for (let x = 0; x < canvas.width; x++) {
        const i = (y * canvas.width + x) * 4, r = data[i], g = data[i + 1], b = data[i + 2];
        if (g > 130 && g > r * 1.5 && g > b * 1.1) dot.push([x, y]);
        if (r > 30 && b > r && r > g && g < 65) ring.push([x, y]);
      }
      const center = pixels => [0, 1].map(axis => (Math.min(...pixels.map(p => p[axis])) + Math.max(...pixels.map(p => p[axis]))) / 2);
      return { dot: center(dot), ring: center(ring), counts: [dot.length, ring.length] };
    }, shot.toString('base64'));
    assert.ok(centers.counts.every(n => n > 0), 'both circles present in screenshot');
    // Fractional scaling can round opposite edges differently by one physical pixel.
    const tolerance = Number.isInteger(scale) ? 0 : 0.5;
    for (const axis of [0, 1]) assert.ok(Math.abs(centers.dot[axis] - centers.ring[axis]) <= tolerance, `painted center at ${scale}x, axis ${axis}: ${JSON.stringify(centers)}`);
    await p.close();
  }
});

for (const [width, height] of [[320, 740], [390, 844], [844, 390], [1024, 768], [1440, 900]]) {
  test(`layout and navigation at ${width}x${height}`, async t => {
    const p = await open(t, { width, height });
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await p.locator('#t-set').click();
    assert.equal(await p.locator('#tp-set').isVisible(), true);
    await p.keyboard.press('ArrowLeft');
    assert.equal(await p.locator('#tp-chat').isVisible(), true);
    await p.locator('.oa-mode button[data-mode="simple"]').click();
    if (width <= 760) assert.equal(await p.evaluate(() => document.documentElement.classList.contains('mode-pro')), true);
    await p.locator('#fsBtn').click();
    await p.locator('[data-mode="window"]').click();
    const box = await p.locator('#sayInput').boundingBox();
    assert.ok(box.x >= 0 && box.x + box.width <= width && box.y + box.height <= height);
    await p.keyboard.press('Escape');
  });
}

test('pet stage fills its window transparently and keeps only pet controls', async t => {
  const p = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true });
  assert.equal(await p.evaluate(() => fixture.avatarOptions.fixed), true);
  assert.equal(await p.locator('.oa-nav').count(), 0);
  assert.equal(await p.locator('.u-main').isHidden(), true);
  assert.equal(await p.locator('#stageArea').evaluate(e => e.parentElement === document.body), true);
  assert.equal(await p.locator('#stageCanvas').evaluate(e => e.classList.contains('pywebview-drag-region')), true);
  for (const [width, height] of [[320, 560], [301, 527], [300, 525], [229, 401], [222, 389], [160, 240], [480, 800]]) {
    await p.setViewportSize({ width, height });
    const box = await p.locator('#stageArea').boundingBox();
    assert.deepEqual(box, { x: 0, y: 0, width, height });
    for (const selector of ['html', 'body', '#stageArea']) {
      assert.equal(await p.locator(selector).evaluate(e => getComputedStyle(e).backgroundColor), 'rgba(0, 0, 0, 0)');
    }
    for (const selector of ['.u-vignette', '.u-top', '.u-dock', '.u-stage-cam', '.stage-hud']) {
      assert.equal(await p.locator(selector).isHidden(), true, selector + ' hidden in pet');
    }
    await p.locator('#powerBtn').focus();
    const bar = await p.locator('.pet-bar').boundingBox();
    assert.ok(bar.x >= 0 && bar.x + bar.width <= width, 'all controls fit at ' + width);
    assert.ok(bar.y >= 0 && bar.y + bar.height <= height, 'and above her feet at ' + height);
    const shown = [];
    for (const button of await p.locator('.pet-bar > button').all()) {
      await p.waitForFunction(e => getComputedStyle(e).opacity === '1', await button.elementHandle());
      const own = await button.boundingBox();
      assert.ok(own.x >= bar.x && own.x + own.width <= bar.x + bar.width, 'inside the bar at ' + width);
      shown.push(await button.evaluate(e => e.id || e.title.split(' (')[0]));
    }
    assert.deepEqual(shown, ['powerBtn', 'micBtn', 'camBtn', 'screenBtn', 'Open the full page', 'Close her window']);
  }
  // Page-only shortcuts change nothing in the pet, not the browser's model lock either.
  const lock = await p.evaluate(() => localStorage.getItem('openamika-stageLocked'));
  for (const key of ['w', 'f', 'l']) await p.keyboard.press(key);
  assert.equal(await p.locator('#stageArea').evaluate(e => e.classList.contains('u-big')), false);
  assert.equal(await p.evaluate(() => localStorage.getItem('openamika-stageLocked')), lock);
  await p.clock.install();
  await p.clock.fastForward(31 * 60 * 1000);
  assert.equal(await p.locator('#donate-modal').isHidden(), true, 'no donation overlay in the pet');
});

test('on Linux the desktop moves her window when she is dragged, and pywebview drags it where the desktop cannot', async t => {
  // a listener on the body, as pywebview's own drag has: at each press it looks for the drag region
  const pressOn = async page => {
    await page.locator('#stageCanvas').hover({ position: { x: 100, y: 100 } });
    await page.mouse.down(); await page.mouse.up();
  };
  const watchBody = page => page.evaluate(() => document.body.addEventListener('mousedown', () => {
    fixture.dragRegion = !!document.querySelector('.pywebview-drag-region');
  }));
  const moves = page => page.evaluate(() => fixture.hostCalls.filter(c => c[0] === 'start_move').length);
  // Windows (WebView2): pywebview's drag region, as before; nothing asks the desktop
  const windows = await open(t, { width: 320, height: 560 }, 1, true,
    { pet: true, host: true, platform: 'edgechromium', startMove: true });
  await watchBody(windows); await pressOn(windows);
  assert.equal(await windows.evaluate(() => fixture.dragRegion), true);
  assert.equal(await moves(windows), 0);
  // Linux (Qt WebEngine): the desktop moves her, and pywebview's drag leaves that press alone
  const p = await open(t, { width: 320, height: 560 }, 1, true,
    { pet: true, host: true, platform: 'qtwebengine', startMove: true });
  await watchBody(p); await pressOn(p);
  await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'start_move'));
  assert.equal(await p.evaluate(() => fixture.dragRegion), false);
  await p.locator('#stageCanvas').click({ button: 'right', position: { x: 100, y: 100 } });
  assert.equal(await moves(p), 1, 'only the left button drags her');
  // a desktop that says no (no window manager that moves windows): pywebview's drag from the next press on
  await p.evaluate(() => { fixture.startMove = false; });
  await pressOn(p);
  await p.waitForFunction(() => document.getElementById('stageCanvas').classList.contains('pywebview-drag-region'));
  await pressOn(p);
  assert.equal(await p.evaluate(() => fixture.dragRegion), true);
  assert.equal(await moves(p), 2);
});

test('pet window controls call the native bridge and mic capture remains visible until stopped', async t => {
  const p = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true });
  await p.locator('#powerBtn').click();
  await p.waitForFunction(() => fixture.sockets[0]?.readyState === 1);
  await p.locator('#stageCanvas').hover({ position: { x: 100, y: 100 } });
  await p.mouse.wheel(0, -100);
  await p.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'zoom' && c[1] > 1));
  await p.getByRole('button', { name: 'Open the full page (closes this window)', exact: true }).click();
  await p.getByRole('button', { name: 'Close her window (she keeps running)', exact: true }).click();
  assert.equal(await p.evaluate(() => fixture.hostCalls.filter(c => c[0] === 'full_page').length), 1);
  assert.equal(await p.evaluate(() => fixture.hostCalls.filter(c => c[0] === 'close').length), 1);
  await p.keyboard.press('m');
  await pressed(p, 'micBtn', true);
  // Remove hover/focus visibility to verify that an active mic is still shown.
  await p.evaluate(() => document.activeElement.blur());
  await p.mouse.move(-10, -10);
  await p.waitForFunction(() => getComputedStyle(micBtn).opacity === '1');
  await p.keyboard.press('m');
  await pressed(p, 'micBtn', false);
  await noTracks(p);
});

for (const pet of [false, true]) {
  test(`playback acknowledgements and forced-stop recovery in ${pet ? 'pet' : 'browser'}`, async t => {
    const p = await open(t, undefined, 1, true, { pet });
    await p.locator('#powerBtn').click();
    await p.waitForFunction(() => fixture.sockets[0]?.readyState === 1);
    await p.evaluate(() => {
      const meta = { ack: true, turn_id: 'merged-turn', idx: 0, kind: 'deep', text: 'Hello' };
      fixture.avatarOptions.onChunkStart(meta, null);
      fixture.avatarOptions.onChunkEnd(meta);
    });
    const sent = await p.evaluate(() => fixture.sockets[0].sent.filter(x => typeof x === 'string').map(JSON.parse));
    for (const type of ['tts_playing', 'tts_finished']) assert.equal(sent.filter(x => x.type === type && x.turn_id === 'merged-turn').length, 1);
    await p.evaluate(() => fixture.sockets[0].onmessage({ data: JSON.stringify({ type: 'ai_surface_done', mode: 'think', surface_tts_done: true }) }));
    const before = await p.evaluate(() => fixture.flushCount);
    await p.evaluate(() => fixture.sockets[0].onmessage({ data: JSON.stringify({ type: 'stop_audio' }) }));
    assert.equal(await p.evaluate(() => fixture.flushCount), before + 1);
    assert.equal(await p.evaluate(() => fixture.busy), false);
    assert.equal(await p.locator('#hudSay').textContent(), '');
    await p.evaluate(() => fixture.sockets[0].onmessage({ data: JSON.stringify({ type: 'ai_error', provider: 'OpenRouter', message: 'Provider refused this reply' }) }));
    assert.ok((await p.locator('#chatLog').textContent()).includes('Provider refused this reply'));
    await p.locator('#powerBtn').click();
    await pressed(p, 'powerBtn', false);
  });
}

test('shared controls retain saved devices and forward the upstream model-unlock header', async t => {
  const p = await open(t);
  let received;
  await p.route('**/api/build_f/preset', async route => {
    received = { headers: route.request().headers(), body: route.request().postDataJSON() };
    await route.fulfill({ json: { ok: true } });
  });
  await p.evaluate(async () => {
    OA.devices.set('mic', 'chosen-microphone');
    await OA.postAction('/api/build_f/preset', 'apply-preset', { force: true }, { 'X-Build-F-Force': '1' });
  });
  assert.equal(received.headers['x-build-f-force'], '1');
  assert.equal(received.headers['x-build-f-action'], 'apply-preset');
  assert.deepEqual(received.body, { force: true });
  assert.equal(await p.evaluate(() => OA.devices.get('mic')), 'chosen-microphone');
  assert.equal(await p.evaluate(() => OA.keyBalance({ credits: { ok: true, empty: true } }).level), 'err');
});

test('the small-model warning spares Gemma 4 26B under any of its names, and still warns for small models', async t => {
  const p = await open(t);
  const warn = name => p.evaluate(name => OA.smallModelWarning({ name }), name);
  for (const name of ['gemma4:26b', 'gemma4:26b-a4b-it-qat', 'Gemma-4-26B', 'gemma-4-26b-nvfp4',
    'nvidia/Gemma-4-26B-A4B-NVFP4', 'hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M']) {
    assert.equal(await warn(name), '', name);
  }
  for (const name of ['gemma4:e4b', 'gemma3:12b', 'qwen3:8b', 'llama3.1:8b']) {
    assert.match(await warn(name), /^She will not sound like herself\./, name);
  }
});

test('Share screen sits next to the camera and sends her the screen apart from the camera', async t => {
  const p = await open(t);
  const dock = await p.evaluate(() => [...document.querySelectorAll('.u-dock > button')].filter(b => !b.hidden && getComputedStyle(b).display !== 'none').map(b => b.id));
  assert.deepEqual(dock, ['powerBtn', 'micBtn', 'camBtn', 'screenBtn', 'stopBtn']);
  const look = () => p.evaluate(() => ({ pressed: screenBtn.getAttribute('aria-pressed'), icon: screenBtn.querySelector('use').getAttribute('href'),
    title: screenBtn.title, name: screenBtn.textContent.trim(), badge: !screenBadge.hidden }));
  assert.deepEqual(await look(), { pressed: 'false', icon: '#i-screen-off', title: 'Share your screen — let her see it (S)', name: 'Share screen', badge: false });
  for (const id of ['i-screen', 'i-screen-off']) assert.equal(await p.locator('symbol#' + id).count(), 1, id + ' is drawn');
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  assert.deepEqual(await p.evaluate(() => fixture.screenRequests), [{ video: { frameRate: { ideal: 4, max: 8 } }, audio: false, selfBrowserSurface: 'exclude' }]);
  assert.equal(await p.evaluate(() => fixture.requests.length), 0, 'no camera or microphone was asked for');
  assert.deepEqual(await look(), { pressed: 'true', icon: '#i-screen', title: "Sharing your screen — she's looking… (S)", name: 'Share screen', badge: true });
  assert.match(await p.locator('#screenBadge').textContent(), /Sharing your screen · she sees this/);
  await toastSays(p, 'Screen shared');
  // her frames: JPEG pictures on a socket of their own, the 1920x1080 screen shrunk to 1280 wide
  await p.waitForFunction(() => fixture.sockets.at(-1).sent.length >= 1);
  assert.match(await p.evaluate(() => fixture.sockets.at(-1).url), /^ws:\/\/localhost:53999\/ws\/camera\?source=screen&by=[a-z0-9]{1,32}&surface=$/);
  const frame = await p.evaluate(async () => {
    const data = fixture.sockets.at(-1).sent[0];
    const picture = await createImageBitmap(new Blob([data], { type: 'image/jpeg' }));
    return { binary: data instanceof ArrayBuffer, jpeg: [...new Uint8Array(data.slice(0, 2))], size: [picture.width, picture.height] };
  });
  assert.deepEqual(frame, { binary: true, jpeg: [0xff, 0xd8], size: [1280, 720] });
  // the camera goes on beside it, on its own socket, and the screen can stop without it
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  const windows = await p.evaluate(() => fixture.sockets.map(s => s.url.split('/ws/')[1]));
  const by = windows[1].split('by=')[1];
  assert.deepEqual(windows, ['camera?source=screen&by=' + by + '&surface=', 'camera?by=' + by], 'both name the window they come from');
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', false);
  await noScreens(p);
  await toastSays(p, "Screen sharing off — she can't see your screen anymore.");
  assert.deepEqual(await look(), { pressed: 'false', icon: '#i-screen-off', title: 'Share your screen — let her see it (S)', name: 'Share screen', badge: false });
  assert.equal(await p.evaluate(() => fixture.sockets[0].readyState), 3, 'the screen socket is closed');
  await pressed(p, 'camBtn', true);
  assert.equal(await p.evaluate(() => fixture.streams[0].getVideoTracks()[0].readyState), 'live');
  assert.equal(await p.evaluate(() => fixture.sockets[1].readyState), 1, 'the camera socket stays open');
});

test('a tall window is shared upright, and a small one is never enlarged', async t => {
  const p = await open(t);
  for (const [shared, sent] of [[[1080, 1920], [720, 1280]], [[800, 600], [800, 600]], [[3840, 2160], [1280, 720]]]) {
    await p.evaluate(size => { fixture.screenSize = size; }, shared);
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
    await p.waitForFunction(() => fixture.sockets.at(-1).sent.length >= 1);
    const size = await p.evaluate(async () => {
      const picture = await createImageBitmap(new Blob([fixture.sockets.at(-1).sent[0]], { type: 'image/jpeg' }));
      return [picture.width, picture.height];
    });
    assert.deepEqual(size, sent, shared.join('x'));
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', false);
  }
});

test('the browser ending the share turns the button off; a closed picker shares nothing and can be retried', async t => {
  const p = await open(t);
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  // the browser's own "Stop sharing" bar, or the shared window was closed: the track ends by itself
  await p.evaluate(() => { const track = fixture.screens[0].getVideoTracks()[0]; track.stop(); track.dispatchEvent(new Event('ended')); });
  await pressed(p, 'screenBtn', false);
  assert.equal(await p.locator('#screenBadge').isHidden(), true);
  await toastSays(p, "Screen sharing off — she can't see your screen anymore.");
  assert.equal(await p.evaluate(() => fixture.sockets[0].readyState), 3);
  // the picker is closed without a choice
  await p.evaluate(() => { fixture.refuseScreen = 'NotAllowedError'; });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'No screen was shared.');
  await pressed(p, 'screenBtn', false);
  assert.equal(await screenSockets(p), 1, 'no socket for a share that never started');
  // a browser that cannot share at all says so as an error
  await p.evaluate(() => { fixture.refuseScreen = 'NotFoundError'; });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'Screen sharing is not available here.');
  await pressed(p, 'screenBtn', false);
  await p.evaluate(() => { fixture.refuseScreen = ''; });
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  assert.equal(await screenSockets(p), 2);
});

test('the screen socket closing ends the share and says so; an old socket closing later changes nothing', async t => {
  const p = await open(t);
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  await toastSays(p, 'Screen shared');                              // said when the socket opened, not before
  await p.evaluate(() => fixture.sockets[0].onclose({}));          // the gateway went away
  await pressed(p, 'screenBtn', false);
  await noScreens(p);
  await toastSays(p, 'Screen sharing stopped — the connection to her was lost.');
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  await p.evaluate(() => fixture.sockets[0].onclose?.({}));         // the first socket once more: not this share's
  await pressed(p, 'screenBtn', true);
  assert.equal(await p.evaluate(() => fixture.screens[1].getVideoTracks()[0].readyState), 'live');
});

test('a gateway that does not answer ends the share before it is called shared', async t => {
  const p = await open(t);
  await p.evaluate(() => { fixture.refuseSockets = true; });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'Screen sharing could not start — she did not answer.');
  await pressed(p, 'screenBtn', false);
  await noScreens(p);
  assert.equal(await p.locator('#screenBadge').isHidden(), true);
  assert.equal(await p.evaluate(() => fixture.sockets.at(-1).sent.length), 0);
});

test('the first picture leaves as soon as the socket is open', async t => {
  const p = await open(t);
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  await p.waitForFunction(() => fixture.sockets.at(-1).sent.length >= 1, null, { timeout: 600 });    // not a second later
});

test('a second click while the picker is open shares nothing; a move to the desktop does not stop the choice', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await p.route('**/api/pet/open', route => route.fulfill({ json: { ok: true } }));
  await p.route('**/api/pet/close', route => route.fulfill({ json: { ok: true, had_session: false } }));
  await p.evaluate(() => { fixture.holdScreen = true; });
  await p.locator('#screenBtn').click();
  await p.waitForFunction(() => fixture.pendingScreen.length === 1);
  await p.locator('#screenBtn').click();                             // changed their mind: the picker is still open
  await p.evaluate(() => fixture.pendingScreen.shift()());           // ... and then a screen is picked after all
  await p.waitForFunction(() => fixture.screens.length === 1);
  await noScreens(p);
  await pressed(p, 'screenBtn', false);
  assert.equal(await screenSockets(p), 0);
  await p.locator('#screenBtn').click();
  await p.waitForFunction(() => fixture.pendingScreen.length === 1);
  await p.locator('#fsBtn').click(); await p.locator('#petBtn').click();   // she moves to the desktop meanwhile
  await p.locator('#petAway').waitFor({ state: 'visible' });
  await p.evaluate(() => fixture.pendingScreen.shift()());
  await pressed(p, 'screenBtn', true);                               // the screen picked at last: she sees it out there
  assert.equal(await screenSockets(p), 1);
  assert.equal(await p.locator('#screenBadge').isVisible(), true);
});

test('a system that forbids screen recording is named as the reason', async t => {
  const p = await open(t);
  await p.evaluate(() => { fixture.refuseScreen = 'NotAllowedError'; fixture.refuseWords = 'Permission denied by system'; });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'Your system did not let the browser share the screen');
  await pressed(p, 'screenBtn', false);
});

test('a share that ends while it is still starting is not left switched on', async t => {
  const p = await open(t);
  let answer;
  await p.route('**/api/vision', async route => {                  // her status is slow to arrive
    await new Promise(resolve => { answer = resolve; });
    await route.fulfill({ json: { enabled: true } });
  });
  await p.locator('#screenBtn').click();
  await p.waitForFunction(() => fixture.screens.length === 1);
  await p.evaluate(() => { const track = fixture.screens[0].getVideoTracks()[0]; track.stop(); track.dispatchEvent(new Event('ended')); });
  answer();
  await p.waitForTimeout(300);
  await pressed(p, 'screenBtn', false);
  assert.equal(await screenSockets(p), 0, 'no socket for a share that ended before it began');
  assert.equal(await p.locator('#screenBadge').isHidden(), true);
  await p.unroute('**/api/vision');
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);   // and it can be shared again
});

test('with her eyes off the share is refused, and once the page knows it no picker opens', async t => {
  // her status was not known at the click (the first request failed): the picker opens, then the share is refused
  const p = await open(t, undefined, 1, false, { visionReplies: [null], vision: { enabled: false } });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'Vision is disabled');
  assert.equal(await p.evaluate(() => fixture.screenRequests.length), 1);
  await noScreens(p);
  await pressed(p, 'screenBtn', false);
  assert.equal(await screenSockets(p), 0);
  assert.equal(await p.locator('#screenBadge').isHidden(), true);
  // now the page knows that her eyes are off: the next click opens no picker
  await p.evaluate(() => { document.querySelector('.oa-toast').textContent = ''; });
  await p.locator('#screenBtn').click();
  await toastSays(p, 'Vision is disabled');
  assert.equal(await p.evaluate(() => fixture.screenRequests.length), 1, 'the picker did not open again');
  await pressed(p, 'screenBtn', false);
});

test('a phone has no Share screen button; the S key shares only where the button is and never while typing', async t => {
  const phone = await open(t, { width: 390, height: 844 }, 1, false, { noScreenShare: true });
  assert.equal(await phone.locator('#screenBtn').isHidden(), true);
  await phone.keyboard.press('s');
  assert.equal(await phone.evaluate(() => fixture.screenRequests.length), 0);
  const p = await open(t);
  await p.locator('#sayInput').fill('s');
  await p.locator('#sayInput').press('s');
  assert.equal(await p.evaluate(() => fixture.screenRequests.length), 0, 'typing an s shares nothing');
  await p.locator('#lockBtn').focus();
  await p.keyboard.press('s'); await pressed(p, 'screenBtn', true);
  await p.keyboard.press('S'); await pressed(p, 'screenBtn', false);
  await p.evaluate(() => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: 's', repeat: true, bubbles: true })));
  await p.evaluate(() => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, bubbles: true })));
  assert.equal(await p.evaluate(() => fixture.screenRequests.length), 1, 'a held key and Ctrl+S share nothing');
});

test('the hover text says what she sees on the screen, apart from what the camera shows', async t => {
  const p = await open(t, undefined, 1, false, { vision: { enabled: true, description: 'a man at a desk', screen_description: 'a code editor with a Python file' } });
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.waitForFunction(() => screenBtn.title === 'She sees on your screen: a code editor with a Python file', null, { timeout: 9000 });
  await p.waitForFunction(() => camBtn.title === 'She sees: a man at a desk', null, { timeout: 9000 });
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', false);
  assert.equal(await p.locator('#screenBtn').getAttribute('title'), 'Share your screen — let her see it (S)');
});

// ── the camera, a shared screen and her desktop window, all together ──
const petRoutes = async p => {
  const her = { out: false };              // the page asks every 2.5 seconds whether her window is still open
  await p.route('**/api/pet', route => route.fulfill({ json: { ...localPet, running: her.out } }));
  await p.route('**/api/pet/open', route => { her.out = true; return route.fulfill({ json: { ok: true } }); });
  await p.route('**/api/pet/close', route => { her.out = false; return route.fulfill({ json: { ok: true, had_session: false } }); });
  return her;
};
const lookAway = (p, hidden) => p.evaluate(hidden => {            // her tab goes to the background, or is looked at again
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
  document.dispatchEvent(new Event('visibilitychange'));
}, hidden);
const outToTheDesktop = async p => { await p.locator('#petDockBtn').click(); await p.locator('#petAway').waitFor({ state: 'visible' }); };
const sentBy = (p, source) => p.evaluate(source => fixture.sockets.filter(s => s.url.includes('/ws/camera?' + (source === 'screen' ? 'source=screen' : 'by=')))
  .map(s => [s.readyState, s.sent.length]), source);

test('the camera and a shared screen go on while she is on the desktop, with their buttons, and when she is back', async t => {
  for (const [width, height] of [[1440, 900], [560, 915], [480, 800]]) {
    const p = await open(t, { width, height }, 1, true, { petInfo: localPet });
    await petRoutes(p);
    await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
    await p.waitForFunction(() => fixture.sockets.length === 2 && fixture.sockets.every(s => s.sent.length));
    await outToTheDesktop(p);
    // her pictures go on, on the same two sockets
    const before = [...await sentBy(p, 'camera'), ...await sentBy(p, 'screen')];
    await p.waitForFunction(counts => fixture.sockets.every(s => s.readyState === 1 && s.sent.length > Math.max(...counts)), before.map(x => x[1]));
    assert.equal(await p.evaluate(() => fixture.sockets.length), 2);
    // of the dock only the two buttons are left, above the note, with your preview and the badge; nothing else reacts
    const dock = await p.evaluate(() => [...document.querySelectorAll('.u-dock > *')].filter(e => e.offsetParent).map(e => e.id));
    assert.deepEqual(dock, ['camBtn', 'screenBtn']);
    for (const id of ['camBtn', 'screenBtn', 'camPip', 'screenBadge', 'petBackBtn']) {
      const top = await p.evaluate(id => { const r = document.getElementById(id).getBoundingClientRect();
        const e = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2); return !!e && document.getElementById(id).contains(e); }, id);
      assert.equal(top || id === 'screenBadge', true, id + ' is on top and can be pressed at ' + width);
      assert.equal(await p.locator('#' + id).isVisible(), true, id + ' at ' + width);
    }
    assert.deepEqual(await p.evaluate(() => [...stageArea.children].filter(e => !e.inert && !e.hidden).map(e => e.id || e.className.split(' ')[0])),
      ['petAway', 'camPip', 'u-dock']);
    const [back, bar] = await Promise.all(['#petBackBtn', '.u-dock'].map(s => p.locator(s).boundingBox()));
    assert.ok(back.y + back.height <= bar.y, 'the dock does not cover the way back');
    const covered = await p.evaluate(() => {
      const pip = camPip.getBoundingClientRect();
      return [...petAway.children].flatMap(e => { const r = document.createRange(); r.selectNodeContents(e); return [...r.getClientRects()]; })
        .filter(r => r.right > pip.left && r.left < pip.right && r.bottom > pip.top && r.top < pip.bottom).length;
    });
    assert.equal(covered, 0, 'your preview covers no word of the note at ' + width);
    // off and on from here while she is out, by click and by key
    await p.locator('#camBtn').click(); await pressed(p, 'camBtn', false); await noTracks(p);
    await toastSays(p, "Camera off — she can't see you anymore.");
    await p.keyboard.press('s'); await pressed(p, 'screenBtn', false); await noScreens(p);
    await p.keyboard.press('c'); await pressed(p, 'camBtn', true);
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
    // back in the browser: both are on as before, and the whole dock is there again
    await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
    await pressed(p, 'camBtn', true); await pressed(p, 'screenBtn', true);
    assert.equal(await p.locator('#sayInput').isVisible() && await p.locator('#powerBtn').isVisible(), true);
    assert.equal(await p.evaluate(() => fixture.streams.at(-1).getVideoTracks()[0].readyState), 'live');
  }
});

test('while she is out, your preview is not started over by every question about her other window', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet, fast: true });
  await petRoutes(p);
  const other = await otherWindow(p, { camera: null, screen: null });
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await outToTheDesktop(p);
  await p.waitForFunction(() => camPipVideo.currentTime > 0.2);
  await p.evaluate(() => { window.startedOver = 0; for (const e of ['emptied', 'loadstart']) camPipVideo.addEventListener(e, () => window.startedOver++); });
  const asked = other.asked;
  while (other.asked < asked + 3) await p.waitForTimeout(50);          // it asks every 2.5 seconds
  assert.equal(await p.evaluate(() => startedOver), 0);
  await pressed(p, 'camBtn', true);
});

test('your preview stays in your hand while you drag it, also while she is out', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet, fast: true });
  await petRoutes(p);
  const other = await otherWindow(p, { camera: null, screen: null });
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true); await outToTheDesktop(p);
  const answers = async count => { const from = other.asked; while (other.asked < from + count) await p.waitForTimeout(50);
    await p.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))); };
  await answers(2);
  const from = await p.locator('#camPip').boundingBox();
  await p.mouse.move(from.x + 30, from.y + 30); await p.mouse.down(); await p.mouse.move(from.x + 330, from.y + 230, { steps: 5 });
  for (const where of ['held still', 'let go']) {
    await answers(3);
    const now = await p.locator('#camPip').boundingBox();
    assert.ok(Math.abs(now.x - from.x - 300) <= 1 && Math.abs(now.y - from.y - 200) <= 1, `${where}: ${JSON.stringify([from, now])}`);
    await p.mouse.up();
  }
});

test('the gateway hears whether a whole screen, a window or a tab was shared: only on a whole screen can she stand herself', async t => {
  const p = await open(t);
  for (const surface of ['monitor', 'window', 'browser', '']) {                       // '': Firefox does not say it
    await p.evaluate(surface => { fixture.surface = surface; }, surface);
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
    assert.equal(await p.evaluate(() => new URL(fixture.sockets.at(-1).url).searchParams.get('surface')), surface);
    await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', false);
  }
});

test('what her desktop window shows her is lit on the page and is switched off there', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await petRoutes(p);
  const other = await otherWindow(p, { camera: 'a man at a desk', screen: 'a code editor' });
  await p.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await p.waitForTimeout(200);
  assert.deepEqual(await lit(p, 'camBtn'), ['false', '#i-cam-off'], 'while she is here, only what this page shows her counts');
  await outToTheDesktop(p);
  await pressed(p, 'camBtn', true); await pressed(p, 'screenBtn', true);
  assert.equal(await p.locator('#camBtn').getAttribute('title'), 'She sees: a man at a desk — Camera on in her other window — press to switch it off (C)');
  assert.equal(await p.locator('#screenBtn').getAttribute('title'), 'She sees on your screen: a code editor — Your screen is shared from her other window — press to stop it (S)');
  assert.deepEqual(await p.evaluate(() => [camPip.hidden, screenBadge.hidden]), [true, true], 'the preview and the badge are for what this page shows her');
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', false);
  await toastSays(p, "Screen sharing off — she can't see your screen anymore.");
  await pressed(p, 'camBtn', true);
  await p.keyboard.press('c'); await pressed(p, 'camBtn', false);
  while (other.stops.length < 2) await p.waitForTimeout(20);
  assert.deepEqual(other.stops, [['screen', 'stop-sharing'], ['camera', 'stop-sharing']]);
  assert.deepEqual(await p.evaluate(() => [fixture.requests.length, fixture.screenRequests.length, fixture.sockets.length]), [0, 0, 0], 'nothing was opened here');
  // off there, on here: now it is this page's
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  assert.equal(await screenSockets(p), 1);
  other.camera = 'a man at a desk';
  await p.waitForFunction(() => camBtn.getAttribute('aria-pressed') === 'true');       // switched on over there again
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
  await pressed(p, 'camBtn', false); await pressed(p, 'screenBtn', true);
});

test('a camera or a share of her desktop window that ended with it is named on her way back', async t => {
  for (const [shows, words] of [[{ camera: null, screen: 'x' }, 'She no longer sees your screen: it was shared from her window.'],
    [{ camera: 'x', screen: null }, 'She no longer sees you: the camera was on in her window.'],
    [{ camera: 'x', screen: 'x' }, 'She no longer sees you or your screen: both were on in her window.'], [{ camera: 'x', screen: null, stays: true }, '']]) {
    const p = await open(t, undefined, 1, true, { petInfo: localPet });
    const other = await otherWindow(p, shows);
    await petRoutes(p);
    await p.route('**/api/pet/close', route => {           // her window is gone, and what it showed her with it
      if (!shows.stays) other.camera = other.screen = null;                               // (or it was another tab's)
      return route.fallback();
    });
    await outToTheDesktop(p);
    await pressed(p, shows.camera ? 'camBtn' : 'screenBtn', true);
    await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
    if (words) await toastSays(p, words);
    else { await p.waitForTimeout(300); assert.doesNotMatch(await p.locator('.oa-toast').textContent(), /no longer sees/); }
    await pressed(p, 'camBtn', false); await pressed(p, 'screenBtn', false);
  }
});

test('and so it is when her window is closed out there, whichever the page hears of first', async t => {
  for (const eyesFirst of [true, false]) {
    const p = await open(t, undefined, 1, true, { petInfo: localPet, fast: true });
    const other = await otherWindow(p, { camera: null, screen: 'x' }), her = await petRoutes(p);
    await outToTheDesktop(p); await pressed(p, 'screenBtn', true);
    other.screen = null;
    if (eyesFirst) await pressed(p, 'screenBtn', false);
    her.out = false; await p.locator('#petAway').waitFor({ state: 'hidden' });
    await toastSays(p, 'She no longer sees your screen');
  }
  const silent = async p => { await p.waitForTimeout(300); assert.doesNotMatch((await p.locator('.oa-toast').allTextContents()).join(), /no longer sees/); };
  // the tab was in the background all the while: said when you look at it again
  const back = await open(t, undefined, 1, true, { petInfo: localPet, fast: true });
  const there = await otherWindow(back, { camera: null, screen: 'x' }), window = await petRoutes(back);
  await outToTheDesktop(back); await pressed(back, 'screenBtn', true); await lookAway(back, true); await back.waitForTimeout(1200);
  there.screen = null; window.out = false; await back.locator('#petAway').waitFor({ state: 'hidden' }); await silent(back);
  await lookAway(back, false); await toastSays(back, 'She no longer sees your screen');
  // stopped out there long before her window was closed: no news
  const old = await open(t, undefined, 1, true, { petInfo: localPet, fast: true });
  const it = await otherWindow(old, { camera: null, screen: 'x' }), her = await petRoutes(old);
  await outToTheDesktop(old); await pressed(old, 'screenBtn', true); it.screen = null;
  const asked = it.asked; while (it.asked < asked + 6) await old.waitForTimeout(50);
  her.out = false; await old.locator('#petAway').waitFor({ state: 'hidden' }); await silent(old);
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await otherWindow(p, { camera: null, screen: 'x' }); await petRoutes(p); await outToTheDesktop(p);
  await pressed(p, 'screenBtn', true); await p.locator('#screenBtn').click(); await toastSays(p, 'Screen sharing off');   // from here
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' }); await silent(p);
});

test('the gateway says why a camera or a share ended: another window took it over, or switched it off', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await petRoutes(p); await outToTheDesktop(p);
  for (const [button, code, words] of [['camBtn', 4001, 'Camera off here — another window shows her one now.'],
    ['camBtn', 4002, 'Camera off — switched off in her other window.'], ['screenBtn', 4001, 'Screen sharing off here — another window shows her one now.'],
    ['screenBtn', 4002, 'Screen sharing off — stopped in her other window.'], ['screenBtn', 1006, 'Screen sharing stopped — the connection to her was lost.']]) {
    await p.locator('#' + button).click(); await pressed(p, button, true);
    await p.waitForFunction(() => fixture.sockets.at(-1).readyState === 1 && fixture.sockets.at(-1).sent.length);
    await p.evaluate(code => { const s = fixture.sockets.at(-1); s.readyState = 3; s.onclose({ code }); }, code);
    await pressed(p, button, false); await toastSays(p, words);
    await noTracks(p); await noScreens(p);
  }
});

test('her desktop window has the camera and Share screen: they work there and stay in sight while they are on', async t => {
  const p = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true });
  assert.deepEqual([await lit(p, 'camBtn'), await lit(p, 'screenBtn')], [['false', '#i-cam-off'], ['false', '#i-screen-off']]);
  await p.locator('#stageCanvas').hover({ position: { x: 100, y: 100 } });
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.keyboard.press('s'); await pressed(p, 'screenBtn', true);
  await p.waitForFunction(() => fixture.sockets.length === 2 && fixture.sockets.every(s => s.sent.length >= 1));
  assert.deepEqual(await p.evaluate(() => fixture.sockets.map(s => s.url.split('/ws/')[1].split('by=')[0])), ['camera?', 'camera?source=screen&']);
  assert.deepEqual(await p.evaluate(() => fixture.screenRequests), [{ video: { frameRate: { ideal: 4, max: 8 } }, audio: false, selfBrowserSurface: 'exclude' }]);
  assert.equal(await p.evaluate(() => camPipVideo.srcObject), null, 'no preview is played behind her');
  await p.evaluate(() => document.activeElement.blur());
  await p.mouse.move(-10, -10);
  await p.waitForFunction(() => getComputedStyle(powerBtn).opacity === '0');
  for (const id of ['camBtn', 'screenBtn']) await p.waitForFunction(id => getComputedStyle(document.getElementById(id)).opacity === '1', id);
  await p.keyboard.press('c'); await pressed(p, 'camBtn', false); await noTracks(p);
  await p.keyboard.press('s'); await pressed(p, 'screenBtn', false); await noScreens(p);
  await p.waitForFunction(() => ['camBtn', 'screenBtn'].every(id => getComputedStyle(document.getElementById(id)).opacity === '0'));
});

test('what the page in the browser shows her is lit in her desktop window and is switched off there', async t => {
  const p = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true,
    vision: { enabled: true, camera_by: 'page1', description: 'a man at a desk', screen_by: 'page1', screen_description: 'a code editor' } });
  await pressed(p, 'camBtn', true); await pressed(p, 'screenBtn', true);          // known from the start, without a hover
  for (const id of ['camBtn', 'screenBtn']) await p.waitForFunction(id => getComputedStyle(document.getElementById(id)).opacity === '1', id);
  assert.match(await p.locator('#screenBtn').getAttribute('title'), /^She sees on your screen: a code editor — .*other window — press to stop it \(S\)$/);
  const other = await otherWindow(p, { camera: 'a man at a desk', screen: 'a code editor' });
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', false);
  while (!other.stops.length) await p.waitForTimeout(20);
  assert.deepEqual(other.stops, [['camera', 'stop-sharing']]);
  assert.equal(await p.evaluate(() => fixture.requests.length), 0, 'the camera is not opened twice');
  await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);           // and now from here
  assert.equal(await p.evaluate(() => fixture.requests.length), 1);
  other.screen = null;                                                           // stopped in the browser meanwhile
  await p.mouse.move(-10, -10); await p.mouse.move(150, 200);                     // the bar comes up: it is asked for at once
  await p.waitForFunction(() => screenBtn.getAttribute('aria-pressed') === 'false', null, { timeout: 4000 });
  other.camera = 'a man at a desk';                                              // another window takes the camera over:
  await p.evaluate(() => { const s = fixture.sockets.at(-1); s.readyState = 3; s.onclose({ code: 4001 }); });    // at once, too
  await p.waitForFunction(() => camBtn.title.includes('other window'), null, { timeout: 4000 });
});

test('each window knows its own camera and its own share from those of the other one', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await petRoutes(p);
  let by = () => null, asked = 0, stop = null;                                   // whose camera and whose screen she sees
  await p.route('**/api/vision*', async route => { asked++; const who = await by(); await route.fulfill({ json: { enabled: true, camera_by: who, description: '', screen_by: who, screen_description: '' } }); });
  await p.route('**/api/vision/stop', async route => { await new Promise(resolve => { stop = resolve; }); await route.fulfill({ json: { ok: true, stopped: true } }); });
  const look = async () => {                                                      // now, not at the next one in 2.5 seconds
    const from = asked; await p.evaluate(() => { document.dispatchEvent(new Event('visibilitychange')); });
    while (asked === from) await p.waitForTimeout(20);
    await p.waitForTimeout(80);
  };
  await outToTheDesktop(p);
  // her other window starts one while the browser here still asks for the camera: the newest one wins, this one
  await p.evaluate(() => { fixture.holdMedia = true; fixture.holdScreen = true; });
  await p.locator('#camBtn').click(); await p.locator('#screenBtn').click();
  await p.waitForFunction(() => fixture.pending.length === 1 && fixture.pendingScreen.length === 1);
  by = () => 'other1'; await look(); await pressed(p, 'camBtn', true); await pressed(p, 'screenBtn', true);
  await p.evaluate(() => { fixture.pending.shift()(); fixture.pendingScreen.shift()(); fixture.holdMedia = fixture.holdScreen = false; });
  await p.waitForFunction(() => fixture.sockets.length === 2 && fixture.sockets.every(s => s.sent.length));
  const own = await p.evaluate(() => new URL(fixture.sockets[0].url).searchParams.get('by'));
  assert.match(own, /^[a-z0-9]{1,32}$/); assert.equal(await p.evaluate(() => new URL(fixture.sockets[1].url).searchParams.get('by')), own);
  await look();                                                                   // an answer from before this page took over
  for (const id of ['camBtn', 'screenBtn']) {
    await p.locator('#' + id).click(); assert.equal((await lit(p, id))[0], 'false', 'off is off at once');
  }
  by = () => own; await look();                                                 // the gateway still names this page
  for (const id of ['camBtn', 'screenBtn']) assert.equal((await lit(p, id))[0], 'false', 'its own is not the other one\'s');
  // the other window's: off at once here, before the gateway has answered
  by = () => 'other1'; await look(); await pressed(p, 'camBtn', true); await p.locator('#camBtn').click();
  assert.equal((await lit(p, 'camBtn'))[0], 'false'); while (!stop) await p.waitForTimeout(20); by = () => null; stop();
  await look(); assert.equal((await lit(p, 'camBtn'))[0], 'false');
  // an answer that was on its way when it was ended from here is an old one
  const waiting = []; stop = null;
  by = () => 'other1'; await look(); await pressed(p, 'screenBtn', true);
  by = () => new Promise(resolve => { waiting.push(resolve); }); await look();
  await p.locator('#screenBtn').click(); while (!stop) await p.waitForTimeout(20);
  waiting.splice(0).forEach(answer => answer('other1')); await p.waitForTimeout(200);
  assert.equal((await lit(p, 'screenBtn'))[0], 'false', 'not lit again by what was true before');
  by = () => null; stop(); await look();
  // an answer that comes when she is back already counts for nothing
  by = () => new Promise(resolve => { waiting.push(resolve); });
  await look(); const late = waiting.splice(0);
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' });
  late.forEach(answer => answer('other1')); await p.waitForTimeout(300); assert.equal((await lit(p, 'camBtn'))[0], 'false');
});

test('a stop that did not work is said, and both windows go on asking by themselves', async t => {
  for (const [viewport, options] of [[undefined, { petInfo: localPet, fast: true }], [{ width: 320, height: 560 }, { pet: true, host: true, fast: true, vision: { enabled: true, camera_by: null, screen_by: null } }]]) {
    const p = await open(t, viewport, 1, true, options); if (!options.pet) await petRoutes(p);
    const other = await otherWindow(p, { camera: null, screen: 'a code editor' });
    await p.route('**/api/vision/stop', route => route.fulfill({ status: 403, json: { error: 'Not from here.' } }));
    if (!options.pet) await outToTheDesktop(p);
    await pressed(p, 'screenBtn', true);                                           // no hover, no click
    await p.locator('#screenBtn').click(); await toastSays(p, 'Not from here.'); await pressed(p, 'screenBtn', true);  // it is still on
    other.screen = null; await pressed(p, 'screenBtn', false);
  }
});

test('a hidden tab asks nothing about her other window, and at once when you look at it again', async t => {
  const p = await open(t, undefined, 1, true, { petInfo: localPet });
  await petRoutes(p); const other = await otherWindow(p, { camera: null, screen: null });
  await outToTheDesktop(p);
  await lookAway(p, true); await p.waitForTimeout(200); const asked = other.asked; other.screen = 'a code editor';
  await p.waitForTimeout(3200); assert.equal(other.asked, asked);
  await lookAway(p, false); await p.waitForFunction(() => screenBtn.getAttribute('aria-pressed') === 'true', null, { timeout: 1500 });
});

test('your preview keeps clear of the dock when she moves out and when she comes back', async t => {
  const p = await open(t, { width: 560, height: 915 }, 1, true, { petInfo: localPet });
  await petRoutes(p); await p.locator('#camBtn').click(); await pressed(p, 'camBtn', true);
  await p.locator('#camPip').focus(); for (let i = 0; i < 60; i++) await p.keyboard.press('ArrowDown');       // as low as it goes
  const gap = () => p.evaluate(() => document.querySelector('.u-dock').getBoundingClientRect().top - camPip.getBoundingClientRect().bottom);
  const near = () => p.waitForFunction(() => { const g = document.querySelector('.u-dock').getBoundingClientRect().top - camPip.getBoundingClientRect().bottom; return g >= 0 && g < 14; });
  await near(); const [before] = [await p.locator('.u-dock').boundingBox()];
  await outToTheDesktop(p); await near();
  const out = await p.locator('.u-dock').boundingBox(); assert.ok(out.y > before.y, `the dock is lower while she is out: ${before.y} ${out.y}`);
  await p.locator('#petBackBtn').click(); await p.locator('#petAway').waitFor({ state: 'hidden' }); await near();
  assert.ok(await gap() >= 0);
});

test('her desktop window makes room for the share picker, she keeps her place and size, and it goes back', async t => {
  for (const [place, chosen, x, y] of [[{ right: 0, bottom: 0 }, true, 340, 20], [{ left: 0, top: 0 }, true, 0, 0], [{ right: 0, bottom: 0 }, false, 340, 20],
    [{ left: 0, bottom: 460.5 }, true, 0, -440.5]]) {                             // the last: only her feet are on the screen
    const p = await open(t, { width: 320, height: 540 }, 1, true, { pet: true, host: true, room: { place } });
    await p.evaluate(() => { fixture.holdScreen = true; });
    await p.locator('#screenBtn').click();
    await p.waitForFunction(() => fixture.pendingScreen.length === 1);
    assert.deepEqual(await p.evaluate(() => fixture.hostCalls), [['room', 660, 560], ['make_room', 660, 560]], 'room first, then the picker');
    assert.deepEqual(await p.evaluate(() => [innerWidth, innerHeight]), [660, 560]);
    const at = await p.locator('#stageArea').boundingBox();
    assert.deepEqual(at, { x, y, width: 320, height: 540 });
    await p.evaluate(chosen => { if (!chosen) fixture.refuseScreen = 'NotAllowedError'; fixture.pendingScreen.shift()(); }, chosen);
    await p.waitForFunction(() => innerWidth === 320 && !stageArea.classList.contains('pet-room'));
    assert.deepEqual(await p.evaluate(() => fixture.hostCalls.map(c => c[0])), ['room', 'make_room', 'end_room']);
    assert.deepEqual(await p.locator('#stageArea').boundingBox(), { x: 0, y: 0, width: 320, height: 540 });
    assert.equal(await p.locator('#stageArea').getAttribute('style') || '', '');
    await pressed(p, 'screenBtn', chosen);
    if (!chosen) await toastSays(p, 'No screen was shared.');
  }
});

test('a large window that reaches above the screen only gets lower for the picker', async t => {
  const p = await open(t, { width: 900, height: 1200 }, 1, true, { pet: true, host: true, room: { place: { right: 0, bottom: 0 }, size: { width: 900, height: 850 }, late: 250 } });
  await p.evaluate(() => {                                                        // no way out by waiting: it has to see the change
    const later = window.setTimeout; window.setTimeout = (run, ms, ...rest) => ms === 700 ? 0 : later(run, ms, ...rest);
    fixture.holdScreen = true;
  });
  await p.locator('#screenBtn').click(); await p.waitForFunction(() => fixture.pendingScreen.length === 1);
  assert.equal(await p.evaluate(() => innerHeight), 850, 'the picker opens in the window as it is then');
  assert.deepEqual(await p.locator('#stageArea').boundingBox(), { x: 0, y: -350, width: 900, height: 1200 });
  await p.evaluate(() => fixture.pendingScreen.shift()()); await p.waitForFunction(() => fixture.hostCalls.length === 3);
  assert.deepEqual(await p.evaluate(() => [innerHeight, stageArea.classList.contains('pet-room')]), [850, true], 'she keeps her place until the window is hers again');
  await pressed(p, 'screenBtn', true);
  await p.waitForFunction(() => innerHeight === 1200 && !stageArea.classList.contains('pet-room'));
  assert.deepEqual(await p.locator('#stageArea').boundingBox(), { x: 0, y: 0, width: 900, height: 1200 });
});

test('a large window of hers needs no room, and one that cannot make any still shares', async t => {
  const p = await open(t, { width: 700, height: 620 }, 1, true, { pet: true, host: true, room: { place: null } });
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  assert.deepEqual(await p.evaluate(() => fixture.hostCalls.map(c => c[0])), ['room']);
  const q = await open(t, { width: 320, height: 540 }, 1, true, { pet: true, host: true, room: { place: { right: 0, bottom: 0 } } });
  await q.evaluate(() => { for (const name of ['make_room', 'end_room']) window.pywebview.api[name] = async () => { throw new Error('no window'); }; });
  await q.locator('#screenBtn').click(); await pressed(q, 'screenBtn', true);
  await q.waitForFunction(() => !stageArea.classList.contains('pet-room'));
  assert.equal(await q.locator('#stageArea').getAttribute('style') || '', '');
});

test('her window on Linux has no share picker: the button is there only to stop what the page shares', async t => {
  const userAgent = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) QtWebEngine/6.10.1 Chrome/134.0.6998.208 Safari/537.36';
  const p = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true, platform: 'qtwebengine', userAgent });
  const other = await otherWindow(p, { camera: null, screen: null });
  assert.equal(await p.locator('#screenBtn').isHidden(), true);
  await p.keyboard.press('s');
  assert.equal(await p.evaluate(() => fixture.screenRequests.length), 0);
  await p.keyboard.press('c'); await pressed(p, 'camBtn', true);                  // the camera is hers there too
  other.screen = 'a code editor';                                                // shared from the page
  await p.mouse.move(-10, -10); await p.mouse.move(150, 200);
  await pressed(p, 'screenBtn', true);
  assert.equal(await p.locator('#screenBtn').isVisible(), true);
  await p.locator('#screenBtn').click();
  while (!other.stops.length) await p.waitForTimeout(20);
  assert.deepEqual(other.stops, [['screen', 'stop-sharing']]);
  await p.waitForFunction(() => screenBtn.hidden);
});

const twoCameras = [{ kind: 'videoinput', deviceId: 'virtual', label: 'OBS Virtual Camera' }, { kind: 'videoinput', deviceId: 'desk', label: 'USB Camera' }];
test('the camera picked on the page is the one her desktop window opens, found again by its name', async t => {
  const page = await open(t, undefined, 1, true, { petInfo: localPet, mediaDevices: twoCameras, savedDevices: { cam: 'desk' } });
  let received;
  await page.route('**/api/pet/open', route => { received = route.request().postDataJSON(); return route.fulfill({ json: { ok: true } }); });
  await outToTheDesktop(page);
  assert.equal(received.camera, 'USB Camera');
  // in her window the ids are others, and the names are told only after the first permission: the default camera opens,
  // and the picked one takes its place
  for (const known of [false, true]) {
    const pet = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true, handover: { power: false, mic: false, camera: 'USB Camera' },
      mediaDevices: twoCameras.map(d => ({ ...d, deviceId: 'pet-' + d.deviceId })) });
    await pet.waitForFunction(() => localStorage.getItem('openamika-petCamera') === 'USB Camera');
    await pet.evaluate(known => {
      const all = navigator.mediaDevices.enumerateDevices, get = navigator.mediaDevices.getUserMedia;
      navigator.mediaDevices.enumerateDevices = async () => (await all()).map(d => ({ kind: d.kind, deviceId: d.deviceId, label: known || fixture.requests.length ? d.label : '' }));
      navigator.mediaDevices.getUserMedia = c => get({ ...c, video: { width: 320 } }).then(s => { fixture.opened = [...(fixture.opened || []), c.video.deviceId?.exact || 'default']; return s; });
    }, known);
    await pet.locator('#camBtn').click(); await pressed(pet, 'camBtn', true);
    assert.deepEqual(await pet.evaluate(() => fixture.opened), known ? ['pet-desk'] : ['default', 'pet-desk']);
    assert.equal(await pet.evaluate(() => fixture.streams.filter(s => s.getTracks()[0].readyState === 'live').length), 1);
  }
  // it is not connected any more, or two have its name: the default camera, and a word about it (none where this window
  // is told no names)
  for (const [labels, words] of [[['OBS Virtual Camera'], 'The camera you picked is not connected — using the system default.'],
    [['USB Camera', 'USB Camera'], 'Two cameras have the name of the one you picked — using the system default.'], [['', ''], 'Camera on — she can see you now.']]) {
    const pet = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true, handover: { power: false, mic: false, camera: 'USB Camera' },
      mediaDevices: labels.map((label, i) => ({ kind: 'videoinput', deviceId: 'pet-' + i, label })) });
    await pet.waitForFunction(() => localStorage.getItem('openamika-petCamera') === 'USB Camera');
    await pet.locator('#camBtn').click(); await pressed(pet, 'camBtn', true); await toastSays(pet, words);
    if (labels[0]) assert.doesNotMatch((await pet.locator('.oa-toast').allTextContents()).join(), /she can see you now/);
    assert.deepEqual(await pet.evaluate(() => fixture.requests.map(c => c.video.deviceId?.exact || 'default')), ['default']);
  }
  // "System default" picked on the page later: the name from before is forgotten
  const again = await open(t, { width: 320, height: 560 }, 1, true, { pet: true, host: true, handover: { power: false, mic: false, camera: '' }, mediaDevices: twoCameras, savedDevices: { cam: 'virtual' } });
  await again.waitForFunction(() => fixture.hostCalls.some(c => c[0] === 'handover'));
  await again.locator('#camBtn').click(); await pressed(again, 'camBtn', true);
  assert.equal(await again.evaluate(() => OA.devices.get('cam')), '');
});

test('the dock holds the Share screen button at every width without widening the page', async t => {
  const p = await open(t);
  await p.locator('#screenBtn').click(); await pressed(p, 'screenBtn', true);
  for (const [width, height] of [[1440, 900], [1039, 800], [768, 1024], [601, 800], [600, 800], [390, 844], [360, 640]]) {
    await p.setViewportSize({ width, height });
    const fit = await p.evaluate(() => {
      const box = e => e.getBoundingClientRect();
      const dock = box(document.querySelector('.u-dock'));
      const parts = [...document.querySelectorAll('.u-dock > *')].filter(e => !e.hidden && getComputedStyle(e).display !== 'none' && box(e).width > 0);
      const inside = parts.every(e => box(e).left >= dock.left - 0.5 && box(e).right <= dock.right + 0.5 && box(e).top >= dock.top - 0.5 && box(e).bottom <= dock.bottom + 0.5);
      const apart = parts.every((a, i) => parts.every((b, j) => i >= j || box(a).right <= box(b).left + 0.5 || box(b).right <= box(a).left + 0.5
        || box(a).bottom <= box(b).top + 0.5 || box(b).bottom <= box(a).top + 0.5));
      const badge = box(screenBadge), stage = box(stageArea);
      return { inside, apart, wide: document.documentElement.scrollWidth <= innerWidth, shown: parts.some(e => e.id === 'screenBtn'),
        badge: badge.left >= stage.left && badge.right <= stage.right + 0.5 };
    });
    assert.deepEqual(fit, { inside: true, apart: true, wide: true, shown: true, badge: true }, width + 'x' + height);
  }
});

test('her fonts come with her pages: every face the styles name loads, and no other site is asked', async t => {
  const p = await open(t);
  // FontFaceSet.load rejects when a matching face fails to load and returns no face when no rule matches.
  const loaded = await p.evaluate(async () => {
    const out = {};
    for (const [font, text] of [['300 16px Rajdhani', 'Setup'], ['400 16px Rajdhani', 'Setup'], ['500 16px Rajdhani', 'Setup'],
      ['600 16px Rajdhani', 'Setup'], ['700 16px Rajdhani', 'Setup'], ['500 16px Fraunces', 'Her'], ['italic 500 16px Fraunces', 'OpenAmika'],
      ['400 16px "Plus Jakarta Sans"', 'Hi'], ['500 16px "Plus Jakarta Sans"', 'Hi'], ['600 16px "Plus Jakarta Sans"', 'Hi'],
      ['700 16px "Plus Jakarta Sans"', 'Hi'], ['400 16px "Noto Serif JP"', 'オープン・アミカ'], ['600 16px "Noto Serif JP"', '清晨']]) {
      out[font] = (await document.fonts.load(font, text)).map(f => f.status);
    }
    return out;
  });
  for (const [font, statuses] of Object.entries(loaded)) {
    assert.ok(statuses.length && statuses.every(s => s === 'loaded'), `${font}: ${JSON.stringify(statuses)}`);
  }
  const resources = await p.evaluate(() => performance.getEntriesByType('resource').map(e => e.name));
  assert.deepEqual(resources.filter(u => new URL(u).hostname !== 'localhost'), []);
  assert.ok(resources.some(u => new URL(u).pathname.startsWith('/ui/fonts/') && u.endsWith('.woff2')), 'fonts from /ui/fonts/');
});
