// Runs static/insights-ui.js under node, in a small fake DOM, and checks that
// each shared piece does what docs/UX_PRINCIPLES.md promises. Called by
// `python scripts/check_ux.py behavior`, which reads the JSON this prints.
//
//   node scripts/ux_behavior.js <path to insights-ui.js>
'use strict';
const fs = require('fs');
const vm = require('vm');

const SOURCE = fs.readFileSync(process.argv[2], 'utf8');

// ---------------------------------------------------------------- fake DOM
class Node_ {
  constructor(doc) { this.ownerDocument = doc; this.parentNode = null; this.childNodes = []; this.listeners = {}; }
  appendChild(child) { return this.insertBefore(child, null); }
  insertBefore(child, ref) {
    if (child.parentNode) child.parentNode.removeChild(child);
    const at = ref ? this.childNodes.indexOf(ref) : -1;
    if (at === -1) this.childNodes.push(child); else this.childNodes.splice(at, 0, child);
    child.parentNode = this;
    return child;
  }
  removeChild(child) {
    const at = this.childNodes.indexOf(child);
    if (at !== -1) this.childNodes.splice(at, 1);
    child.parentNode = null;
    return child;
  }
  get nextSibling() {
    if (!this.parentNode) return null;
    const list = this.parentNode.childNodes;
    return list[list.indexOf(this) + 1] || null;
  }
  contains(other) {
    for (let n = other; n; n = n.parentNode) if (n === this) return true;
    return false;
  }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn); }
  dispatchEvent(event) { this.dispatch(event.type); }
  dispatch(type, more) {
    const event = Object.assign({ type, target: this, preventDefault() {}, stopPropagation() {} }, more);
    (this.listeners[type] || []).slice().forEach(fn => fn.call(this, event));
  }
  get textContent() { return this.childNodes.map(c => c.textContent).join(''); }
  set textContent(value) { this.childNodes = []; if (value !== '') this.appendChild(new Text_(this.ownerDocument, value)); }
}
class Text_ extends Node_ {
  constructor(doc, text) { super(doc); this.data = String(text); this.nodeType = 3; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  get html() { return this.data.replace(/&/g, '&amp;').replace(/</g, '&lt;'); }
}
class Raw_ extends Text_ { get html() { return this.data; } get textContent() { return this.data.replace(/<[^>]*>/g, ''); } }
class Element_ extends Node_ {
  constructor(doc, tag) { super(doc); this.tagName = tag.toUpperCase(); this.attrs = {}; this.nodeType = 1; this.disabled = false; this.hidden = false; this.value = ''; }
  get id() { return this.attrs.id || ''; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ''; }
  set className(v) { this.attrs.class = String(v); }
  get classList() {
    const self = this;
    const list = () => self.className.split(/\s+/).filter(Boolean);
    return {
      add(...names) { const l = list(); names.forEach(n => { if (!l.includes(n)) l.push(n); }); self.className = l.join(' '); },
      remove(...names) { self.className = list().filter(n => !names.includes(n)).join(' '); },
      contains(name) { return list().includes(name); },
    };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  removeAttribute(k) { delete this.attrs[k]; }
  focus() { this.ownerDocument.activeElement = this; }
  click() {
    if (this.disabled) return;
    if (this.ownerDocument.fire) this.ownerDocument.fire('click', this, () => { if (this.onDefault) this.onDefault(); });
    else this.dispatch('click');
  }
  get innerHTML() { return this.childNodes.map(c => c.html).join(''); }
  set innerHTML(v) { this.childNodes = []; if (v !== '') this.appendChild(new Raw_(this.ownerDocument, v)); }
  get html() { return `<${this.tagName.toLowerCase()}>${this.innerHTML}</${this.tagName.toLowerCase()}>`; }
  walk(fn) { this.childNodes.forEach(c => { if (c.nodeType === 1) { fn(c); c.walk(fn); } }); }
  querySelectorAll(sel) {
    const m = /^\.([\w-]+)$/.exec(sel); if (!m) throw new Error('fake DOM: unsupported selector ' + sel);
    const out = []; this.walk(n => { if (n.classList.contains(m[1])) out.push(n); }); return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  matches(sel) {
    return sel.split(',').some(part => {
      const m = /^\s*([a-z]*)(?:\[([\w-]+)\])?\s*$/.exec(part);
      if (!m) throw new Error('fake DOM: unsupported selector ' + part);
      return (!m[1] || this.tagName === m[1].toUpperCase()) && (!m[2] || this.hasAttribute(m[2]));
    });
  }
  closest(sel) { for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (n.matches(sel)) return n; return null; }
}
function makeDocument() {
  const doc = { activeElement: null };
  doc.createElement = tag => new Element_(doc, tag);
  doc.createTextNode = text => new Text_(doc, text);
  doc.documentElement = new Element_(doc, 'html');
  doc.body = new Element_(doc, 'body');
  doc.documentElement.appendChild(doc.body);
  doc.getElementById = id => { let hit = null; doc.documentElement.walk(n => { if (!hit && n.id === id) hit = n; }); return hit; };
  doc.activeElement = doc.body;
  doc.listeners = {};
  doc.addEventListener = (type, fn, capture) => { (doc.listeners[type] = doc.listeners[type] || []).push(fn); };
  doc.querySelector = sel => { const m = /^label\[for="([\w-]+)"\]$/.exec(sel); let hit = null; if (m) doc.documentElement.walk(n => { if (!hit && n.tagName === 'LABEL' && n.getAttribute('for') === m[1]) hit = n; }); return hit; };
  // A user event: document capture listeners first, then the target's own, then the default action.
  doc.fire = (type, target, defaultAction) => {
    const event = { type, target, defaultPrevented: false, stopped: false,
                    preventDefault() { this.defaultPrevented = true; },
                    stopImmediatePropagation() { this.stopped = true; }, stopPropagation() {} };
    const pending = (doc.listeners[type] || []).map(fn => fn(event));
    if (!event.stopped) (target.listeners[type] || []).slice().forEach(fn => fn.call(target, event));
    if (!event.defaultPrevented && defaultAction) defaultAction();
    return Promise.all(pending.map(p => Promise.resolve(p)));
  };
  return doc;
}

// ------------------------------------------------------------ fake clock
function makeClock() {
  let now = 0, seq = 0; const timers = new Map();
  return {
    setTimeout(fn, ms) { const id = ++seq; timers.set(id, { at: now + (ms || 0), fn }); return id; },
    clearTimeout(id) { timers.delete(id); },
    async tick(ms) {
      const end = now + ms;
      for (;;) {
        await flush();
        let next = null;
        for (const [id, t] of timers) if (t.at <= end && (!next || t.at < next[1].at)) next = [id, t];
        if (!next) break;
        timers.delete(next[0]); now = next[1].at; next[1].fn();
      }
      now = end; await flush();
    },
  };
}
function flush() { return new Promise(r => setImmediate(r)); }

// --------------------------------------------------------------- world
function world(opts = {}) {
  const document = makeDocument();
  const clock = makeClock();
  const region = document.createElement('div');
  region.id = 'insightsToasts'; region.setAttribute('aria-live', 'polite');
  if (!opts.noRegion) document.body.appendChild(region);
  const nativeConfirms = [];
  const sent = [];
  const win = {
    FormData: class { constructor(form) { this.form = form; } },
    localStorage: { kept: {}, getItem(k) { return k in this.kept ? this.kept[k] : null; }, setItem(k, v) { this.kept[k] = String(v); } },
    fetch: (url, init) => { sent.push({ url, init: init || {} }); if (opts.reply) return Promise.resolve({ ok: true, json: () => Promise.resolve(opts.reply()) }); return Promise.resolve({ ok: opts.fetchOk !== false, status: opts.fetchOk === false ? 500 : 200 }); },
    location: { reloads: 0, href: '', reload() { this.reloads++; } },
    document, console, Promise, WeakMap, setImmediate,
    navigator: { onLine: true },
    setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout,
    confirm: m => { nativeConfirms.push(m); return opts.nativeAnswer !== false; },
    listeners: {},
    addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
    dispatch(type) { (this.listeners[type] || []).forEach(fn => fn({ type })); },
  };
  if (opts.showToast) win.showToast = opts.showToast;
  if (!opts.noBootstrap) {
    win.bootstrap = { Modal: { getOrCreateInstance(el) {
      el.__modal = el.__modal || {
        shown: false,
        show() { this.shown = true; Promise.resolve().then(() => el.dispatch('shown.bs.modal')); },
        hide() { if (!this.shown) return; this.shown = false; el.dispatch('hidden.bs.modal'); },
      };
      return el.__modal;
    } } };
  }
  win.window = win;
  vm.createContext(win);
  vm.runInContext(SOURCE, win, { filename: 'insights-ui.js' });
  return { win, document, clock, region, nativeConfirms, sent, I: win.Insights };
}

const results = {};
async function test(name, fn) {
  try { await fn(); results[name] = true; }
  catch (e) { results[name] = String(e && e.message || e); }
}
function ok(cond, msg) { if (!cond) throw new Error(msg); }
const toasts = w => w.region.querySelectorAll('.insights-toast');
const buttonByText = (root, text) => { let hit = null; root.walk(n => { if (!hit && n.tagName === 'BUTTON' && n.textContent === text) hit = n; }); return hit; };

(async () => {
  await test('toast_success_auto_dismisses', async () => {
    const w = world();
    w.I.toast('<b>Saved</b> the post', 'success');
    const [t] = toasts(w);
    ok(t, 'no toast in #insightsToasts');
    ok(t.getAttribute('role') === 'status', 'a success toast is not role=status');
    ok(t.textContent.includes('<b>Saved</b>'), 'the message was not kept as text (HTML would be injected)');
    await w.clock.tick(4900); ok(toasts(w).length === 1, 'gone before 5 s');
    await w.clock.tick(200); ok(toasts(w).length === 0, 'a success toast is still up after 5 s');
  });

  await test('toast_error_stays_until_dismissed', async () => {
    const w = world();
    w.I.toast('Could not save. Try again.', { type: 'error' });
    await w.clock.tick(120000);
    const [t] = toasts(w);
    ok(t, 'an error toast vanished on its own');
    ok(t.getAttribute('role') === 'alert', 'an error toast is not role=alert');
    const close = t.querySelector('.insights-toast-close');
    ok(close && close.getAttribute('aria-label') === 'Dismiss' && close.getAttribute('type') === 'button', 'no labelled Dismiss button');
    close.click();
    ok(toasts(w).length === 0, 'Dismiss did not remove it');
  });

  await test('toast_undo_and_action_fire_once', async () => {
    const w = world(); let undos = 0, retries = 0;
    w.I.toast('Deleted.', { type: 'success', undo: () => undos++ });
    buttonByText(w.region, 'Undo').click();
    ok(undos === 1 && toasts(w).length === 0, 'Undo did not run once and close the toast');
    w.I.toast('Failed.', { type: 'error', action: { label: 'Retry', run: () => retries++ } });
    buttonByText(w.region, 'Retry').click();
    ok(retries === 1 && toasts(w).length === 0, 'Retry did not run once and close the toast');
  });

  await test('toast_pauses_while_hovered', async () => {
    const w = world();
    w.I.toast('Queued.', 'success');
    const [t] = toasts(w);
    t.dispatch('mouseenter'); await w.clock.tick(30000);
    ok(toasts(w).length === 1, 'it vanished while the pointer was on it');
    t.dispatch('mouseleave'); await w.clock.tick(5100);
    ok(toasts(w).length === 0, 'it did not go after the pointer left');
  });

  await test('toast_stack_is_short_and_keeps_errors', async () => {
    const w = world();
    w.I.toast('First failure', 'error');
    for (let i = 0; i < 6; i++) w.I.toast('note ' + i, 'info');
    const shown = toasts(w);
    ok(shown.length <= 4, `${shown.length} toasts stacked`);
    ok(shown.some(t => t.getAttribute('role') === 'alert'), 'an error was pushed out by notes');
  });

  await test('toast_region_created_when_missing', async () => {
    const w = world({ noRegion: true });
    w.I.toast('hello');
    const region = w.document.getElementById('insightsToasts');
    ok(region && region.getAttribute('aria-live') === 'polite' && region.querySelectorAll('.insights-toast').length === 1, 'no live region was made');
  });

  await test('confirm_resolves_and_focuses_safely', async () => {
    const w = world();
    const opener = w.document.createElement('button'); w.document.body.appendChild(opener); opener.focus();
    const danger = w.I.confirm({ title: 'Delete 3 posts?', body: 'They leave every queue.', confirmLabel: 'Delete 3 posts', danger: true });
    await flush();
    const modal = w.document.getElementById('insightsConfirm');
    ok(modal, 'no dialog was built');
    const okBtn = buttonByText(modal, 'Delete 3 posts'), cancel = buttonByText(modal, 'Cancel');
    ok(okBtn && cancel, 'the dialog does not show the labels it was given');
    ok(w.document.activeElement === cancel, 'a risky confirm does not start on Cancel');
    ok(okBtn.classList.contains('btn-danger'), 'a risky confirm is not styled as danger');
    ok(modal.textContent.includes('They leave every queue.'), 'the body is missing');
    cancel.click();
    ok((await danger) === false, 'Cancel did not resolve false');
    ok(w.document.activeElement === opener, 'focus did not go back to what opened it');

    const plain = w.I.confirm('Queue this post?');
    await flush();
    const okPlain = buttonByText(modal, 'Confirm');
    ok(w.document.activeElement === okPlain, 'a safe confirm does not start on its action');
    ok(okPlain.classList.contains('btn-primary') && !okPlain.classList.contains('btn-danger'), 'a safe confirm kept the danger style');
    okPlain.click();
    ok((await plain) === true, 'Confirm did not resolve true');
  });

  await test('confirm_waits_its_turn', async () => {
    const w = world();
    const first = w.I.confirm({ title: 'First?' });
    const second = w.I.confirm({ title: 'Second?' });
    await flush();
    const title = w.document.getElementById('insightsConfirmTitle');
    ok(title.textContent === 'First?', 'the second confirm replaced the first while it was open');
    buttonByText(w.document.getElementById('insightsConfirm'), 'Confirm').click();
    ok((await first) === true, 'first did not resolve');
    await flush(); await flush();
    ok(title.textContent === 'Second?', 'the second confirm never opened');
    buttonByText(w.document.getElementById('insightsConfirm'), 'Cancel').click();
    ok((await second) === false, 'second did not resolve false');
  });

  await test('confirm_without_bootstrap_uses_native', async () => {
    const w = world({ noBootstrap: true, nativeAnswer: false });
    const answer = await w.I.confirm({ title: 'Delete it?', body: 'This cannot be undone.' });
    ok(answer === false && w.nativeConfirms.length === 1 && w.nativeConfirms[0].includes('cannot be undone'), 'no native fallback');
  });

  await test('busy_disables_at_once_and_restores', async () => {
    const w = world();
    const btn = w.document.createElement('button'); btn.innerHTML = '<b>Save</b>';
    let release, starts = 0;
    const work = () => { starts++; return new Promise(r => { release = r; }); };
    const p = w.I.busy(btn, work, { label: 'Saving...' });
    ok(btn.disabled && btn.getAttribute('aria-busy') === 'true', 'the button was not disabled at once');
    ok(btn.textContent.includes('Saving...'), 'the button does not say what it is doing');
    const again = w.I.busy(btn, work);
    await flush();
    ok(again === p && starts === 1, 'a second click started the work again');
    release(42);
    ok((await p) === 42, 'the result was not passed through');
    ok(btn.innerHTML === '<b>Save</b>' && !btn.disabled && !btn.hasAttribute('aria-busy'), 'the button did not come back as it was');

    const failing = w.I.busy(btn, () => Promise.reject(new Error('boom')));
    let caught = null; try { await failing; } catch (e) { caught = e; }
    ok(caught && caught.message === 'boom', 'a failure was swallowed');
    ok(btn.innerHTML === '<b>Save</b>' && !btn.disabled, 'a failure left a dead button');
    const sync = w.I.busy(btn, () => { throw new Error('sync'); });
    caught = null; try { await sync; } catch (e) { caught = e; }
    ok(caught && !btn.disabled, 'a synchronous throw left a dead button');
  });

  await test('explain_says_it_plainly', async () => {
    const w = world(); const x = w.I.explain;
    ok(/connection/.test(x(Object.assign(new Error('Failed to fetch'), { name: 'TypeError' }))), 'a network failure is not explained as one');
    ok(/on its side/.test(x({ status: 502 })), 'a 5xx is not explained');
    ok(/no longer exists/.test(x({ status: 404 })), 'a 404 is not explained');
    ok(!/Unexpected token/.test(x(new Error("Unexpected token '<', \"<!doctype \"... is not valid JSON"))), 'a raw parser error reached the user');
    ok(x(new Error('Connect LinkedIn to post there.')) === 'Connect LinkedIn to post there.', 'a plain message was not passed through');
    ok(x({ error: 'Pick at least one platform.', status: 400 }) === 'Pick at least one platform.', "the server's own message was dropped");
    ok(x({ status: 500 }, 'Could not save the post.').startsWith('Could not save the post. '), 'the context was not put first');
    ok(x(Object.assign(new Error('x is not a function'), { userMessage: 'Reload the page.' })) === 'Reload the page.', 'userMessage was not honored');
    ok(!/undefined|null/.test(x(undefined)) && !/undefined/.test(x('Cannot read properties of undefined')), 'an empty or technical error reached the user');
  });

  await test('field_error_keeps_input_and_clears', async () => {
    const w = world();
    const holder = w.document.createElement('div'); w.document.body.appendChild(holder);
    const input = w.document.createElement('input'); input.id = 'postTime'; input.value = '25:99'; holder.appendChild(input);
    const after = w.document.createElement('span'); holder.appendChild(after);
    w.I.fieldError(input, 'Enter a time like 09:30.', { focus: true });
    const note = w.document.getElementById('postTime-error');
    ok(note && note.textContent === 'Enter a time like 09:30.' && input.nextSibling === note, 'the message is not next to the field');
    ok(input.getAttribute('aria-invalid') === 'true' && input.classList.contains('is-invalid'), 'the field is not marked invalid');
    ok((input.getAttribute('aria-describedby') || '').split(' ').includes('postTime-error'), 'the message is not tied to the field');
    ok(input.value === '25:99', "the user's input was changed");
    ok(w.document.activeElement === input, 'focus did not go to the field');
    w.I.fieldError(input, 'Still wrong.');
    ok(holder.querySelectorAll('.invalid-feedback').length === 1, 'a second error stacked a second note');
    input.dispatch('input');
    ok(!w.document.getElementById('postTime-error') && !input.hasAttribute('aria-invalid') && !input.classList.contains('is-invalid'), 'editing did not clear it');
  });

  await test('deferred_undo_sends_nothing', async () => {
    const w = world(); const log = [];
    const p = w.I.deferred(() => { log.push('run'); return Promise.resolve({ ok: true }); }, {
      message: 'Deleted 3 posts.', hide: () => log.push('hide'), restore: () => log.push('restore') });
    ok(log.join() === 'hide', 'the item was not hidden at once');
    const [t] = toasts(w);
    ok(t && t.textContent.includes('Deleted 3 posts.'), 'no toast says what happened');
    buttonByText(w.region, 'Undo').click();
    ok((await p).undone === true, 'Undo did not report undone');
    await w.clock.tick(60000);
    ok(log.join() === 'hide,restore', `Undo still sent the request (${log.join()})`);
  });

  await test('deferred_commits_after_the_window', async () => {
    const w = world(); const seen = [];
    const p = w.I.deferred(o => { seen.push(o.keepalive); return Promise.resolve({ ok: true, status: 200 }); }, { message: 'Deleted.' });
    await w.clock.tick(5900);
    ok(seen.length === 0, 'it was sent before the Undo window closed');
    await w.clock.tick(200);
    const r = await p;
    ok(seen.length === 1 && seen[0] === false && r.committed, 'it was not sent once after the window');
    ok(toasts(w).length === 0, 'the Undo toast outlived the request');
  });

  await test('deferred_failure_restores_and_offers_retry', async () => {
    const w = world(); const log = []; let calls = 0;
    const p = w.I.deferred(() => { calls++; return Promise.resolve(calls === 1 ? { ok: false, status: 500 } : { ok: true }); }, {
      message: 'Deleted.', hide: () => log.push('hide'), restore: () => log.push('restore') });
    await w.clock.tick(6000);
    const r = await p;
    ok(r.failed && log.join() === 'hide,restore', 'a failed request did not put the item back');
    const [t] = toasts(w);
    ok(t && t.getAttribute('role') === 'alert' && /on its side/.test(t.textContent), 'the failure was not explained in an error toast');
    buttonByText(w.region, 'Retry').click();
    await flush(); await flush();
    ok(calls === 2 && log.join() === 'hide,restore,hide', 'Retry did not hide and send again');
  });

  await test('deferred_flushes_on_pagehide', async () => {
    const w = world(); const seen = [];
    const p = w.I.deferred(o => { seen.push(o.keepalive); return Promise.resolve({ ok: true }); }, { message: 'Deleted.' });
    w.win.dispatch('pagehide');
    const r = await p;
    ok(seen.length === 1 && seen[0] === true && r.committed, 'leaving the page did not send it with keepalive');
    await w.clock.tick(10000);
    ok(seen.length === 1, 'it was sent twice');
  });

  await test('loaded_once_and_show_toast_kept', async () => {
    const w = world();
    const first = w.win.Insights;
    vm.runInContext(SOURCE, w.win);
    ok(w.win.Insights === first, 'loading it twice replaced the first copy');
    w.win.showToast('legacy call', 'success');
    ok(toasts(w).length === 1 && toasts(w)[0].classList.contains('insights-toast-success'), 'showToast(message, type) does not reach Insights.toast');
    let own = 0;
    const w2 = world({ showToast: () => own++ });
    w2.win.showToast('x');
    ok(own === 1, "a page's own showToast was overwritten");
  });

  await test('done_names_it_and_offers_the_next_step', async () => {
    const w = world();
    w.I.done('Queued on LinkedIn for Tue 9:00.', { label: 'Open Schedule', href: '/schedule' });
    const [t] = toasts(w);
    ok(t && t.classList.contains('insights-toast-success') && /Queued on LinkedIn/.test(t.textContent), 'done() did not show a success toast with the message');
    await w.clock.tick(5500);
    ok(toasts(w).length === 1, 'done() vanished before there was time to take the next step');
    buttonByText(w.region, 'Open Schedule').click();
    ok(w.win.location.href === '/schedule', 'the next-step button did not go to its page');
  });

  // ------------------------------------------------ declarative markup
  const confirmButton = w => buttonByText(w.document.body, 'Delete feed');
  const cancelButton = w => buttonByText(w.document.body, 'Cancel');
  function feedRow(w, attrs) {
    const tr = w.document.createElement('tr');
    const form = w.document.createElement('form');
    form.action = '/feed/3/delete'; form.setAttribute('method', 'post');
    Object.entries(attrs).forEach(([k, v]) => form.setAttribute(k, v));
    form.submits = 0;
    form.requestSubmit = () => { form.submits++; };
    tr.appendChild(form); w.document.body.appendChild(tr);
    return { tr, form };
  }

  await test('markup_confirm_form_waits_for_the_answer', async () => {
    let w = world();
    let { form } = feedRow(w, { 'data-confirm': 'Its 12 episodes go too.', 'data-confirm-title': 'Delete feed?', 'data-confirm-label': 'Delete feed', 'data-confirm-danger': '' });
    let fired = w.document.fire('submit', form, () => form.submits++);
    await flush();
    ok(form.submits === 0, 'the form submitted before the question was answered');
    ok(w.document.activeElement === cancelButton(w), 'a danger confirm from markup did not start on Cancel');
    cancelButton(w).click(); await fired; await flush();
    ok(form.submits === 0, 'Cancel still submitted the form');
    fired = w.document.fire('submit', form, () => form.submits++);
    await flush();
    confirmButton(w).click(); await fired; await flush();
    ok(form.submits === 1, `Confirm did not submit exactly once (${form.submits})`);
  });

  await test('markup_undo_form_hides_then_sends_after_the_window', async () => {
    const w = world();
    const { tr, form } = feedRow(w, { 'data-undo': 'Deleted the feed.', 'data-undo-row': 'tr', 'data-undo-then': 'reload' });
    const done = w.document.fire('submit', form, () => form.submits++);
    await flush();
    ok(tr.hidden === true && w.sent.length === 0 && form.submits === 0, 'the row did not hide at once, or it was sent without waiting');
    ok(/Deleted the feed/.test(toasts(w)[0].textContent) && buttonByText(w.region, 'Undo'), 'no Undo toast naming what was deleted');
    await w.clock.tick(6100); await done; await flush();
    ok(w.sent.length === 1 && w.sent[0].url === '/feed/3/delete' && w.sent[0].init.method === 'POST', 'it was not sent once, as a POST, after the window');
    ok(w.win.location.reloads === 1, 'data-undo-then="reload" did not reload after it went through');
  });

  await test('markup_undo_form_undo_sends_nothing', async () => {
    const w = world();
    const { tr, form } = feedRow(w, { 'data-undo': 'Deleted the feed.', 'data-undo-row': 'tr' });
    w.document.fire('submit', form);
    await flush();
    buttonByText(w.region, 'Undo').click();
    await w.clock.tick(60000);
    ok(tr.hidden === false && w.sent.length === 0, 'Undo did not bring the row back, or it was still sent');
  });

  await test('markup_confirm_button_runs_its_handler_only_on_yes', async () => {
    const w = world(); let ran = 0;
    const b = w.document.createElement('button');
    b.setAttribute('data-confirm', 'Disconnect LinkedIn?'); b.setAttribute('data-confirm-label', 'Delete feed');
    b.addEventListener('click', () => ran++);
    w.document.body.appendChild(b);
    let fired = w.document.fire('click', b); await flush();
    ok(ran === 0, 'the button handler ran before the question was answered');
    cancelButton(w).click(); await fired; await flush();
    ok(ran === 0, 'Cancel still ran the handler');
    fired = w.document.fire('click', b); await flush();
    confirmButton(w).click(); await fired; await flush();
    ok(ran === 1, `Confirm did not run the handler exactly once (${ran})`);
  });

  const field = (w, attrs, value) => {
    const holder = w.document.createElement('div'), input = w.document.createElement('input');
    Object.keys(attrs).forEach(k => input.setAttribute(k, attrs[k]));
    input.value = value; holder.appendChild(input); w.document.body.appendChild(holder);
    return input;
  };
  const noteOf = input => input.parentNode.childNodes.slice(1).map(n => n.textContent).join('|');

  await test('saving_says_so_at_once_and_when_done', async () => {
    const w = world(), input = field(w, {}, 'x'); let finish;
    w.I.saving(input, new Promise(r => { finish = r; }));
    ok(noteOf(input) === 'Saving...', `no note at once: ${noteOf(input)}`);
    finish(true); await flush();
    ok(noteOf(input) === 'Saved', 'it never said Saved');
    await w.clock.tick(2000); ok(noteOf(input) === '', 'the note stayed');
    w.I.saving(input, Promise.resolve(false)); await flush();
    ok(noteOf(input) === '', 'it said Saved, or stayed, for something that was not saved');
    w.I.saving(input, Promise.reject(new Error('x'))); await flush();
    ok(noteOf(input) === '', 'the note stayed after a failure');
    ok(w.I.saving(input, undefined) === undefined && noteOf(input) === '', 'nothing to save still drew a note');
  });

  await test('progress_counts_stops_and_guards_the_page', async () => {
    const w = world(), p = w.I.progress({ title: 'Posting', total: 3 });
    const panel = () => w.region.querySelector('.insights-progress');
    const leave = () => { const e = { type: 'beforeunload', asked: false, preventDefault() { this.asked = true; } }; w.win.listeners.beforeunload.forEach(fn => fn(e)); return e.asked; };
    const fill = () => w.region.querySelector('.progress-bar').getAttribute('style');
    p.step('LinkedIn'); ok(/Posting 1 of 3, LinkedIn/.test(panel().textContent) && fill() === 'width: 0%', 'the first one counted as finished');
    p.step('X'); ok(/2 of 3, X/.test(panel().textContent) && fill() === 'width: 33%', `the bar is not what is finished: ${fill()}`);
    for (let i = 0; i < 6; i++) w.I.toast('note ' + i, 'info');
    ok(panel(), 'other messages pushed the progress away');
    ok(leave(), 'the page can be left mid-run without a word');
    ok(p.stopped === false, 'stopped before Stop'); buttonByText(panel(), 'Stop').click(); ok(p.stopped === true, 'Stop did not stop it');
    p.close(); ok(!panel() && !leave(), 'it stayed, or still held the page, after close');
    w.I.progress({ title: 'Posting', total: 1 }).step(); ok(!panel(), 'one item drew a counter');
  });

  await test('follow_shows_only_what_the_server_said', async () => {
    let steps = []; const w = world({ reply: () => ({ steps }) });
    const box = w.document.createElement('div'), form = { append(k, v) { this[k] = v; } };
    w.document.body.appendChild(box);
    w.win.localStorage.setItem('insights-took:a:40', '42');
    const job = w.I.follow(box, { form, kind: 'a:40', first: 'Sending' });
    ok(/^[a-z0-9-]{8,64}$/.test(form.progress_id), `the server would refuse this id: ${form.progress_id}`);
    ok(/Sending/.test(box.textContent) && /last one like this took 42 seconds/.test(box.textContent), box.textContent);
    steps = ['Opening the page', 'Writing 40 posts']; await w.clock.tick(500);
    ok(w.sent[0].url === '/generating/' + form.progress_id, 'it asked somewhere else');
    const rows = []; box.walk(n => { if (n.tagName === 'LI') rows.push(n.className + ':' + n.textContent); });
    ok(rows.join('|') === 'is-done:\u2713Opening the page|is-now:Writing 40 posts', rows.join('|'));
    job.end(true); const asked = w.sent.length; await w.clock.tick(5000);
    ok(w.sent.length === asked, 'it kept asking after the end');
    ok(w.win.localStorage.getItem('insights-took:a:40') === '1', 'the time it took was not kept');
    ok(!/%/.test(box.textContent), 'a percentage nobody knows');
  });

  await test('check_explains_a_field_when_it_is_left', async () => {
    const w = world(), leave = async (attrs, value) => { const i = field(w, attrs, value); w.document.fire('change', i); await w.clock.tick(1000); return [i.value, noteOf(i)]; };
    const same = async (attrs, value) => { const [v, n] = await leave(attrs, value); ok(v === value && n === '', `${value} was refused or changed: ${v} ${n}`); };
    const refused = async (attrs, value, why) => { const [v, n] = await leave(attrs, value); ok(v === value && why.test(n), `${value}: kept ${v}, said ${n}`); };
    ok((await leave({ 'data-check': 'url' }, ' acme.com/a?b=1 '))[0] === 'https://acme.com/a?b=1', 'a plain address was not completed');
    for (const good of ['https://acme.com', 'http://localhost:5001/x.png', 'http://192.168.1.4:5001/a', '/static/uploads/a.png', 'https://a.co/x(1)#y', '']) await same({ 'data-check': 'url' }, good);
    for (const bad of ['acme', 'two words.com', 'ftp://acme.com', 'javascript://acme.com']) await refused({ 'data-check': 'url' }, bad, /not a web address/);
    await refused({ 'data-check': 'future' }, '2020-01-01T09:00', /already passed/); await same({ 'data-check': 'future' }, '2099-01-01T09:00');
    await same({ 'data-check': 'handles', 'data-most': '3' }, '@a.b, c_d'); await refused({ 'data-check': 'handles' }, 'jane doe', /"jane doe" is not a username/);
    await refused({ 'data-check': 'handles', 'data-most': '1' }, 'a, b', /At most 1/);
    await refused({ type: 'number', min: '1', max: '10' }, '11', /from 1 to 10/); await refused({ type: 'number', min: '0' }, '-1', /0 or more/);
    await same({ type: 'number', min: '1', max: '10' }, '10'); await same({ type: 'text' }, 'anything');
    const i = field(w, { type: 'number', min: '1', max: '10' }, '11'); w.document.fire('change', i); ok(noteOf(i), 'nothing said');
    i.value = '5'; i.dispatch('input'); ok(!noteOf(i) && w.I.check(i) === true, 'the message outlived the mistake');
  });

  await test('skeleton_takes_the_shape_and_leaves_when_replaced', async () => {
    const w = world(), box = w.document.createElement('div'); w.document.body.appendChild(box);
    box.innerHTML = 'old';
    w.I.skeleton(box, 'tiles', { label: 'Loading images', count: 3 });
    const status = box.childNodes[0], hidden = [];
    ok(box.childNodes.length === 1 && status.getAttribute('role') === 'status' && box.textContent === 'Loading images', `what is read aloud: ${box.textContent}`);
    ok(box.querySelectorAll('.is-tile').length === 3, 'not the number of tiles asked for');
    status.childNodes.slice(1).forEach(n => hidden.push(n.getAttribute('aria-hidden'))); ok(hidden.join() === 'true,true,true', 'the grey shapes are read aloud');
    box.innerHTML = 'the pictures'; ok(!box.querySelector('.insights-skeleton'), 'it outlived the content');
    const more = w.I.skeleton(box, 'cards', { append: true });
    ok(/the pictures/.test(box.textContent) && box.querySelector('.insights-skeleton'), 'append lost what was there');
    more.remove(); more.remove(); ok(box.textContent === 'the pictures', 'remove left something');
    const list = w.document.createElement('ul'), word = w.document.createElement('span');
    w.I.skeleton(list, 'rows'); ok(list.childNodes[0].tagName === 'LI', 'a list may only hold items');
    w.I.skeleton(word, 'word'); ok(word.childNodes[0].tagName === 'SPAN' && word.childNodes[0].childNodes[1].tagName === 'SPAN', 'a block inside a line of text');
    w.I.skeleton(null, 'tiles').remove(); w.I.skeleton(box, 'nonsense'); ok(box.querySelector('.insights-skeleton-lines'), 'an unknown shape drew nothing');
  });

  await test('picker_searches_a_dropdown_and_keeps_its_value', async () => {
    const w = world(); w.win.Event = class { constructor(type) { this.type = type; } };
    const holder = w.document.createElement('div'), select = w.document.createElement('select'), label = w.document.createElement('label');
    select.id = 'src'; label.setAttribute('for', 'src'); label.textContent = 'Saved source';
    w.document.body.appendChild(holder); holder.appendChild(label); holder.appendChild(select);
    const names = ['', 'Passkeys for teams', 'Café <b>reviews</b>', 'Teams and passwords'].concat(Array.from({ length: 60 }, (_x, i) => 'Note ' + i));
    names.forEach((name, i) => { const o = w.document.createElement('option'); o.value = name ? String(i) : ''; o.textContent = name; o.site = 'site' + i + '.example'; select.appendChild(o); });
    Object.defineProperty(select, 'options', { get: () => select.childNodes });
    let changes = 0, offered = ''; select.value = ''; select.addEventListener('change', () => changes++);
    w.I.picker(select, { about: o => o.site, search: o => o.site, none: q => ({ label: 'Add ' + q, run: () => { offered = q; } }) });
    const input = holder.querySelector('.form-control'), list = holder.querySelector('.insights-picker-list');
    const rows = () => list.querySelectorAll('.insights-picker-name').map(n => n.textContent);
    const type = v => { input.value = v; input.dispatch('input'); }, press = key => input.dispatch('keydown', { key });
    ok(label.getAttribute('for') === input.id && input.getAttribute('role') === 'combobox' && list.getAttribute('aria-label') === 'Saved source', 'it lost its label or its role');
    ok(list.hidden && select.classList.contains('d-none'), 'both the list and the box show');
    type('CAFE rev'); ok(rows().join() === 'Café <b>reviews</b>' && !list.hidden && input.getAttribute('aria-expanded') === 'true', `accents, case or HTML: ${rows()}`);
    type('teams'); ok(rows().join() === 'Passkeys for teams,Teams and passwords', `order: ${rows()}`);
    type('teams site3'); ok(rows().join() === 'Teams and passwords', 'the second line is not searched, or every word is not needed');
    type('teams'); press('ArrowDown'); ok(input.getAttribute('aria-activedescendant') === list.childNodes[1].id && list.childNodes[1].getAttribute('aria-selected') === 'true', 'the arrow did not move');
    press('ArrowDown'); press('ArrowUp'); press('Enter');
    ok(select.value === '3' && changes === 1 && list.hidden && input.value === 'Teams and passwords', `Enter chose ${select.value}, told the page ${changes} times`);
    type('note'); ok(rows().length === 50 && /10 more. Type to narrow/.test(list.textContent), 'a long list is drawn whole, or its rest goes unsaid');
    press('Escape'); ok(list.hidden && select.value === '3' && input.value === 'Teams and passwords', 'Escape lost the choice');
    type('half typ'); input.dispatch('blur'); ok(select.value === '3' && input.value === 'Teams and passwords' && list.hidden, 'leaving lost the choice');
    type('acme.com'); ok(/Nothing matches "acme.com"/.test(list.textContent) && rows().join() === 'Add acme.com', 'a dead end'); press('Enter'); ok(offered === 'acme.com' && select.value === '3', 'the offer did not run');
    w.I.fieldError(select, 'Pick one.', { focus: true }); ok(input.classList.contains('is-invalid') && w.document.activeElement === input, 'the problem is on the hidden dropdown');
    type('pass'); list.querySelectorAll('.insights-picker-row')[0].dispatch('click'); ok(select.value === '1' && !input.classList.contains('is-invalid'), 'a click did not choose, or the problem stayed');
    type(''); input.dispatch('blur'); ok(select.value === '' && input.value === '', 'emptying it did not clear the choice');
    const before = holder.childNodes.length; w.I.picker(select, {}); w.I.picker(null); ok(holder.childNodes.length === before, 'made twice');
  });

  await test('field_error_opens_what_it_is_folded_in', async () => {
    const w = world(), fold = w.document.createElement('details'), input = field(w, {}, 'x');
    w.document.body.appendChild(fold); fold.appendChild(input.parentNode); fold.open = false;
    w.I.fieldError(input, ''); ok(fold.open === false, 'clearing opened it');
    w.I.fieldError(input, 'No.'); ok(fold.open === true, 'the problem is out of sight');
  });

  await test('limit_counts_what_would_be_cut', async () => {
    const w = world(), i = field(w, { 'data-limit': '5', 'data-limit-name': 'X' }, 'abc');
    w.document.fire('input', i); ok(noteOf(i) === '3 of 5 characters (X)', noteOf(i));
    i.value = 'abcde\u{1F600}\u{1F600}'; w.document.fire('input', i);
    ok(/^7 of 5 characters. The last 2 will be cut on X/.test(noteOf(i)), `an emoji is one character: ${noteOf(i)}`);
    w.I.limit(i, 9, 'Threads'); ok(noteOf(i) === '7 of 9 characters (Threads)', noteOf(i));
    w.I.limit(i, undefined, undefined); ok(noteOf(i) === '', 'a count without a limit');
  });

  process.stdout.write(JSON.stringify(results) + '\n');
})();
