/*
 * window.Insights: the shared feedback pieces every page uses.
 *
 * Loaded once, from <head> in templates/base.html, before any page script, so a
 * page can call these while it is still parsing. Never load it again from a
 * page, and never copy one of these into a page: a second toast helper is how
 * compose.html and article.html ended up with two that disagree.
 *
 * The rules they carry out are docs/UX_PRINCIPLES.md:
 *   toast      say what happened at once; errors stay until dismissed; Undo/Retry (laws 6, 10, 15)
 *   confirm    a real dialog that names what will happen; Cancel first when it is risky (laws 14, 18)
 *   busy       a click shows a response at once and cannot fire twice (law 6)
 *   explain    plain words for a failure, never a raw error (law 15)
 *   fieldError the problem next to the field, with the input kept (laws 8, 15)
 *   deferred   Undo for a delete that stays inside Insights, without a soft delete (laws 15, 18)
 *   done       the end of a flow: what happened, and the next step as a button (law 10)
 *   saving     a field that saves itself says so, beside it (law 6)
 *   progress   many things one after another: which one, how many are left, and Stop (laws 6, 20)
 *   follow     one long job: the steps it is really on, and how long the last one took (law 6)
 *   picker     a long dropdown that can be searched (laws 1, 5)
 *   skeleton   the shape of what is coming, while it loads (laws 6, 12)
 *   check      a wrong value is explained when the field is left, not after Save (laws 14, 15)
 *
 * scripts/check_ux.py runs this file under node (mode "behavior") and fails if
 * any of the above stops being true.
 */
(function (global) {
    'use strict';
    if (global.Insights && global.Insights.__ui) return;   // loaded twice: keep the first

    var doc = global.document;
    var TYPES = { success: 1, info: 1, warning: 1, error: 1 };
    var LIFETIME = { success: 5000, info: 5000, warning: 8000, error: 0 };   // 0 = until dismissed
    var MAX_TOASTS = 4;

    function make(tag, className, text) {
        var node = doc.createElement(tag);
        if (className) node.className = className;
        if (text != null) node.textContent = String(text);
        return node;
    }

    function button(label, className, onClick) {
        var b = make('button', className, label);
        b.setAttribute('type', 'button');
        b.addEventListener('click', onClick);
        return b;
    }

    /* ------------------------------------------------------------- toast */

    function stack() {
        var region = doc.getElementById('insightsToasts');
        if (!region) {
            region = make('div', 'insights-toasts');
            region.id = 'insightsToasts';
            region.setAttribute('aria-live', 'polite');
            doc.body.appendChild(region);
        }
        return region;
    }

    /**
     * Insights.toast(message, typeOrOptions)
     *   type      'success' | 'info' | 'warning' | 'error'   (default 'info')
     *   undo      function: adds an Undo button; clicking it runs the function
     *   action    {label, run}: one extra button, e.g. {label: 'Retry', run: save}
     *   duration  ms before it goes; 0 keeps it. Errors default to 0.
     * The message is text, never HTML. Returns {element, dismiss()}.
     */
    function toast(message, opts) {
        if (typeof opts === 'string') opts = { type: opts };
        opts = opts || {};
        var type = opts.type === 'danger' ? 'error' : (TYPES[opts.type] ? opts.type : 'info');   // Bootstrap's name too
        var duration = opts.duration != null ? opts.duration
            : (opts.undo ? 6000 : (opts.sticky ? 0 : LIFETIME[type]));

        var region = stack();
        var item = make('div', 'insights-toast insights-toast-' + type);
        // Errors interrupt (role=alert); the rest are announced politely by the region.
        item.setAttribute('role', type === 'error' ? 'alert' : 'status');
        var body = make('div', 'insights-toast-body', message);
        item.appendChild(body);

        var timer = null, gone = false;
        function dismiss() {
            if (gone) return;
            gone = true;
            if (timer) global.clearTimeout(timer);
            if (item.parentNode) item.parentNode.removeChild(item);
        }
        function arm() {
            if (duration > 0 && !gone) timer = global.setTimeout(dismiss, duration);
        }
        function pause() { if (timer) { global.clearTimeout(timer); timer = null; } }

        var actions = make('div', 'insights-toast-actions');
        if (typeof opts.undo === 'function') {
            actions.appendChild(button('Undo', 'btn btn-sm btn-outline-primary insights-toast-undo', function () {
                dismiss();
                opts.undo();
            }));
        }
        if (opts.action && typeof opts.action.run === 'function') {
            actions.appendChild(button(opts.action.label || 'Retry', 'btn btn-sm btn-outline-primary insights-toast-action', function () {
                dismiss();
                opts.action.run();
            }));
        }
        var close = button('', 'btn-close insights-toast-close', dismiss);
        close.setAttribute('aria-label', 'Dismiss');
        actions.appendChild(close);
        item.appendChild(actions);

        // Someone reading or about to click should not have it vanish under them.
        item.addEventListener('mouseenter', pause);
        item.addEventListener('focusin', pause);
        item.addEventListener('mouseleave', arm);
        item.addEventListener('focusout', arm);

        region.appendChild(item);
        // Keep the stack short: drop the oldest one that is not an error first.
        var shown = region.querySelectorAll('.insights-toast');
        if (shown.length > MAX_TOASTS) {
            var victim = null;
            for (var i = 0; i < shown.length && !victim; i++) {
                if (shown[i] !== item && shown[i].getAttribute('role') !== 'alert') victim = shown[i];
            }
            victim = victim || shown[0];
            if (victim.parentNode) victim.parentNode.removeChild(victim);
        }
        arm();
        return { element: item, dismiss: dismiss };
    }

    /* ----------------------------------------------------------- confirm */

    var confirmQueue = Promise.resolve();
    var dialog = null;

    function buildDialog() {
        var modal = make('div', 'modal fade insights-confirm');
        modal.id = 'insightsConfirm';
        modal.setAttribute('tabindex', '-1');
        modal.setAttribute('aria-hidden', 'true');
        modal.setAttribute('aria-labelledby', 'insightsConfirmTitle');
        modal.setAttribute('aria-describedby', 'insightsConfirmBody');
        var box = make('div', 'modal-dialog modal-dialog-centered');
        var content = make('div', 'modal-content');
        var header = make('div', 'modal-header');
        var title = make('h2', 'modal-title fs-5');
        title.id = 'insightsConfirmTitle';
        header.appendChild(title);
        var body = make('div', 'modal-body insights-confirm-body');
        body.id = 'insightsConfirmBody';
        var footer = make('div', 'modal-footer');
        var cancel = make('button', 'btn btn-outline-secondary');
        cancel.setAttribute('type', 'button');
        cancel.setAttribute('data-insights-confirm', 'cancel');
        var ok = make('button', 'btn btn-primary');
        ok.setAttribute('type', 'button');
        ok.setAttribute('data-insights-confirm', 'ok');
        footer.appendChild(cancel);
        footer.appendChild(ok);
        content.appendChild(header);
        content.appendChild(body);
        content.appendChild(footer);
        box.appendChild(content);
        modal.appendChild(box);
        doc.body.appendChild(modal);
        return { modal: modal, title: title, body: body, cancel: cancel, ok: ok };
    }

    function askOnce(opts) {
        return new Promise(function (resolve) {
            var Modal = global.bootstrap && global.bootstrap.Modal;
            if (!Modal) {
                // No Bootstrap (a bare page): the browser's own dialog, same answer shape.
                resolve(global.confirm([opts.title, opts.body].filter(Boolean).join('\n\n')));
                return;
            }
            if (!dialog) dialog = buildDialog();
            var d = dialog;
            var returnFocus = doc.activeElement;
            d.title.textContent = opts.title || 'Are you sure?';
            d.body.textContent = opts.body || '';
            d.body.hidden = !opts.body;
            d.ok.textContent = opts.confirmLabel || 'Confirm';
            d.cancel.textContent = opts.cancelLabel || 'Cancel';
            d.ok.className = 'btn ' + (opts.danger ? 'btn-danger' : 'btn-primary');

            var answer = false;
            var instance = Modal.getOrCreateInstance(d.modal, { backdrop: true, keyboard: true, focus: true });
            function onOk() { answer = true; instance.hide(); }
            function onCancel() { answer = false; instance.hide(); }
            function onShown() {
                // Risky: the safe choice is the one Enter hits. Otherwise the main action.
                (opts.danger ? d.cancel : d.ok).focus();
            }
            function onHidden() {
                d.ok.removeEventListener('click', onOk);
                d.cancel.removeEventListener('click', onCancel);
                d.modal.removeEventListener('shown.bs.modal', onShown);
                d.modal.removeEventListener('hidden.bs.modal', onHidden);
                if (returnFocus && typeof returnFocus.focus === 'function') returnFocus.focus();
                resolve(answer);
            }
            d.ok.addEventListener('click', onOk);
            d.cancel.addEventListener('click', onCancel);
            d.modal.addEventListener('shown.bs.modal', onShown);
            d.modal.addEventListener('hidden.bs.modal', onHidden);
            instance.show();
        });
    }

    /**
     * Insights.confirm({title, body, confirmLabel, cancelLabel, danger}) -> Promise<boolean>
     * Say what will happen and to how many things, in the title or body
     * ("Delete 3 posts?", "They are removed from every platform's queue.").
     * Prefer Insights.deferred (Undo) for anything that stays inside Insights.
     * A second call while one is open waits its turn.
     */
    function confirm(opts) {
        if (typeof opts === 'string') opts = { title: opts };
        opts = opts || {};
        var turn = confirmQueue.then(function () { return askOnce(opts); });
        confirmQueue = turn.then(function () {}, function () {});
        return turn;
    }

    /* -------------------------------------------------------------- busy */

    var inFlight = typeof WeakMap === 'function' ? new WeakMap() : null;

    /**
     * Insights.busy(button, promiseOrFunction, {label}) -> the same promise
     * The button is disabled and says "Working..." (or label) at once, and comes
     * back as it was when the work settles, success or failure. A second click
     * while it is busy starts nothing and gets the promise already running.
     */
    function busy(btn, work, opts) {
        opts = opts || {};
        if (!btn) return Promise.resolve().then(function () { return typeof work === 'function' ? work() : work; });
        var running = inFlight && inFlight.get(btn);
        if (running) return running;

        var before = { html: btn.innerHTML, disabled: btn.disabled };
        btn.disabled = true;
        btn.setAttribute('aria-busy', 'true');
        btn.innerHTML = '';
        var words = opts.label == null ? 'Working...' : opts.label;   // '' for an icon button: the spinner alone
        var spin = make('span', 'spinner-border spinner-border-sm' + (words ? ' me-2' : ''));
        spin.setAttribute('aria-hidden', 'true');
        btn.appendChild(spin);
        btn.appendChild(doc.createTextNode(words));

        var promise = Promise.resolve().then(function () {
            return typeof work === 'function' ? work() : work;
        });
        function restore() {
            if (inFlight) inFlight.delete(btn);
            btn.innerHTML = before.html;
            btn.disabled = before.disabled;
            btn.removeAttribute('aria-busy');
        }
        var settled = promise.then(function (value) { restore(); return value; },
                                   function (error) { restore(); throw error; });
        if (inFlight) inFlight.set(btn, settled);
        return settled;
    }

    /* ----------------------------------------------------------- explain */

    var TECHNICAL = /unexpected token|json|undefined|null\b|is not a function|is not defined|cannot read|typeerror|referenceerror|syntaxerror|networkerror|failed to fetch|load failed|traceback|exception|errno|\bat \S+:\d+/i;

    var BY_STATUS = {
        400: 'Insights could not accept that. Check what you entered and try again.',
        401: 'Your session ended. Sign in again, then retry.',
        403: 'You do not have permission to do that.',
        404: 'That item no longer exists. Reload the page to see the current list.',
        409: 'That changed somewhere else. Reload the page, then try again.',
        413: 'That file is too large to upload.',
        422: 'Insights could not accept that. Check what you entered and try again.',
        429: 'Too many requests at once. Wait a moment, then try again.'
    };
    var SERVER = 'Insights hit a problem on its side. Nothing you entered was lost; try again in a moment.';
    var OFFLINE = 'Could not reach Insights. Check your connection, then try again.';
    var UNKNOWN = 'Something went wrong. Nothing you entered was lost; try again.';

    /**
     * Insights.explain(errorOrResponse, context) -> a sentence or two for a person.
     * context says what failed ("Could not save the post."); the rest says why and
     * what to do. Accepts an Error, a fetch Response or {status}, a server's JSON
     * {error: "..."} or a plain string. A message that reads like code is replaced.
     * Set error.userMessage to pass your own wording through untouched.
     */
    function explain(err, context) {
        var why = reason(err);
        return context ? (String(context).replace(/\s*$/, '') + ' ' + why) : why;
    }

    function reason(err) {
        if (err == null) return UNKNOWN;
        if (typeof err === 'string') return TECHNICAL.test(err) ? UNKNOWN : err;
        if (err.userMessage) return String(err.userMessage);
        if (err.name === 'AbortError') return 'That was cancelled before it finished.';
        if (err.name === 'TypeError' && /fetch|network|load failed/i.test(err.message || '')) return OFFLINE;
        if (global.navigator && global.navigator.onLine === false) return OFFLINE;
        var status = typeof err.status === 'number' ? err.status : null;
        if (typeof err.error === 'string' && err.error && !TECHNICAL.test(err.error)) return err.error;
        if (status) return BY_STATUS[status] || (status >= 500 ? SERVER : UNKNOWN);
        if (err.message && !TECHNICAL.test(err.message) && err.message.length <= 300) return err.message;
        return UNKNOWN;
    }

    /* -------------------------------------------------------- fieldError */

    var fieldSeq = 0;

    /**
     * Insights.fieldError(input, message, {focus})
     * Shows the message under the field and marks it invalid; the value is left
     * alone. The next edit clears it. A blank message clears it now.
     */
    function fieldError(input, message, opts) {
        if (!input) return input;
        input = input.__insightsPicker || input;   // a dropdown that became a search box
        opts = opts || {};
        // A problem inside something folded away has to be seen.
        for (var up = message && input.parentNode; up; up = up.parentNode) if (up.tagName === 'DETAILS') up.open = true;
        var holder = input.parentNode;
        var note = input.__insightsNote || null;
        if (!message) {
            input.classList.remove('is-invalid');
            input.removeAttribute('aria-invalid');
            if (note && note.parentNode) note.parentNode.removeChild(note);
            input.__insightsNote = null;
            return input;
        }
        if (!note) {
            note = make('div', 'invalid-feedback d-block');
            note.id = (input.id || 'insights-field-' + (++fieldSeq)) + '-error';
            // Under the whole group when the field has buttons joined to it, not between them.
            var after = holder && holder.parentNode && holder.classList && holder.classList.contains('input-group') ? holder : input;
            if (after.parentNode) after.parentNode.insertBefore(note, after.nextSibling);
            input.__insightsNote = note;
            var described = (input.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean);
            if (described.indexOf(note.id) === -1) described.push(note.id);
            input.setAttribute('aria-describedby', described.join(' '));
            input.addEventListener('input', function clear() {
                input.removeEventListener('input', clear);
                fieldError(input, '');
            });
        }
        note.textContent = message;
        input.classList.add('is-invalid');
        input.setAttribute('aria-invalid', 'true');
        if (opts.focus && typeof input.focus === 'function') input.focus();
        return input;
    }

    /* ---------------------------------------------------------- deferred */

    var pending = [];

    /**
     * Insights.deferred(run, {message, hide, restore, undoMs, failMessage})
     *   -> Promise<{undone} | {committed, value} | {failed, error}>
     *
     * Undo for an action that stays inside Insights (delete, clear, remove from
     * the queue). hide() runs at once, so the page answers the click; the toast
     * offers Undo for undoMs (6 s); only then does run({keepalive}) send the
     * request. Undo calls restore() and nothing is sent. If the page is left
     * first, the request goes out with keepalive, so pass it to fetch:
     *     run: function (o) { return fetch(url, {method: 'POST', keepalive: o.keepalive}) }
     * If run fails (rejects, or resolves a Response that is not ok), restore()
     * puts the item back and an error toast offers Retry.
     * Not for actions that leave Insights (publish, send, disconnect): confirm those.
     */
    function deferred(run, opts) {
        opts = opts || {};
        var undoMs = opts.undoMs != null ? opts.undoMs : 6000;
        var hide = opts.hide || function () {};
        var restore = opts.restore || function () {};

        return new Promise(function (resolve) {
            var state = 'waiting', timer = null, note = null;
            var entry = { flush: function () { commit(true); } };

            function settle(result) {
                var at = pending.indexOf(entry);
                if (at !== -1) pending.splice(at, 1);
                resolve(result);
            }
            function attempt(keepalive) {
                var result;
                try { result = Promise.resolve(run({ keepalive: !!keepalive })); }
                catch (error) { result = Promise.reject(error); }
                return result.then(function (value) {
                    if (value && typeof value.ok === 'boolean' && !value.ok) throw value;
                    return value;
                });
            }
            function fail(error) {
                restore();
                toast(explain(error, opts.failMessage || 'That did not go through, so it is back.'), {
                    type: 'error',
                    action: { label: 'Retry', run: function () {
                        hide();
                        attempt(false).then(function (value) {
                            settle({ committed: true, value: value });
                        }, function (again) { fail(again); });
                    } }
                });
                // A retry may still win; the first result is the one reported.
                settle({ failed: true, error: error });
            }
            function commit(keepalive) {
                if (state !== 'waiting') return;
                state = 'sent';
                if (timer) global.clearTimeout(timer);
                if (note) note.dismiss();
                attempt(keepalive).then(function (value) {
                    settle({ committed: true, value: value });
                }, fail);
            }
            function undo() {
                if (state !== 'waiting') return;
                state = 'undone';
                if (timer) global.clearTimeout(timer);
                restore();
                settle({ undone: true });
            }

            hide();
            pending.push(entry);
            note = toast(opts.message || 'Done.', { type: 'success', undo: undo, duration: 0 });
            timer = global.setTimeout(function () { commit(false); }, undoMs);
        });
    }

    function flushPending() {
        pending.slice().forEach(function (entry) { entry.flush(); });
    }
    if (global.addEventListener) global.addEventListener('pagehide', flushPending);

    /* -------------------------------------------------------------- done */

    /**
     * Insights.done(message, next) -> the toast
     * The end of a flow (law 10): say what happened and offer the one next step
     * as the toast's button, e.g.
     *     Insights.done('Queued on LinkedIn for Tue, Nov 26 at 09:00.', {label: 'Open Schedule', href: '/schedule'})
     * It stays 10 s (hover or focus holds it) so there is time to take the step.
     */
    function done(message, next) {
        var opts = { type: 'success', duration: 10000 };
        if (next && next.label && (next.href || next.run)) {
            opts.action = { label: next.label, run: next.run || function () { global.location.href = next.href; } };
        }
        return toast(message, opts);
    }

    /* ------------------------------------------------ declarative markup */

    /*
     * For server-rendered forms and links, so a template needs no script:
     *
     *   <form action="/feed/3/delete" method="post"
     *         data-undo="Deleted the feed Lex Fridman." data-undo-row="tr">
     *     Submits only after the Undo window; the closest <tr> (or the element
     *     matching data-undo-row, default [data-undo-row]) hides at once and comes
     *     back on Undo or failure. data-undo-then="reload" or a URL runs after it
     *     went through. Works on <a href data-undo> too (sent as GET).
     *
     *   <form ... data-confirm="Your token is deleted; queued posts stop."
     *         data-confirm-title="Disconnect LinkedIn?" data-confirm-label="Disconnect"
     *         data-confirm-danger>
     *     Asks with Insights.confirm first; also on <a> and <button>.
     */
    function attr(el, name) { return el.getAttribute(name); }

    function confirmOptsFrom(el) {
        return {
            title: attr(el, 'data-confirm-title') || attr(el, 'data-confirm'),
            body: attr(el, 'data-confirm-title') ? attr(el, 'data-confirm') : '',
            confirmLabel: attr(el, 'data-confirm-label') || 'Confirm',
            danger: el.hasAttribute('data-confirm-danger')
        };
    }

    function undoRow(el) {
        var sel = attr(el, 'data-undo-row');
        if (sel && el.closest) return el.closest(sel) || doc.querySelector(sel) || el;
        return (el.closest && el.closest('[data-undo-row]')) || el;
    }

    function undoFrom(el, send) {
        var row = undoRow(el);
        var then = attr(el, 'data-undo-then');
        return deferred(send, {
            message: attr(el, 'data-undo') || 'Deleted.',
            hide: function () { row.hidden = true; },
            restore: function () { row.hidden = false; }
        }).then(function (result) {
            if (result.committed && then) {
                if (then === 'reload') global.location.reload();
                else global.location.href = then;
            }
            return result;
        });
    }

    function sendForm(form, keepalive) {
        return global.fetch(form.action, {
            method: (form.getAttribute('method') || 'POST').toUpperCase(),
            body: new global.FormData(form),
            credentials: 'same-origin',
            keepalive: !!keepalive
        });
    }

    function onSubmit(event) {
        var form = event.target;
        if (!form || !form.hasAttribute) return;
        if (form.__insightsPass) { form.__insightsPass = false; return; }
        var wantsConfirm = form.hasAttribute('data-confirm');
        var wantsUndo = form.hasAttribute('data-undo');
        if (!wantsConfirm && !wantsUndo) return;
        event.preventDefault();
        var asked = wantsConfirm ? confirm(confirmOptsFrom(form)) : Promise.resolve(true);
        return asked.then(function (yes) {
            if (!yes) return false;
            if (wantsUndo) return undoFrom(form, function (o) { return sendForm(form, o.keepalive); });
            form.__insightsPass = true;
            if (typeof form.requestSubmit === 'function') form.requestSubmit();
            else form.submit();
            return true;
        });
    }

    function onClick(event) {
        var el = event.target && event.target.closest && event.target.closest('a[data-confirm], button[data-confirm], a[data-undo]');
        if (!el) return;
        if (el.__insightsPass) { el.__insightsPass = false; return; }
        event.preventDefault();
        if (event.stopImmediatePropagation) event.stopImmediatePropagation();
        var asked = el.hasAttribute('data-confirm') ? confirm(confirmOptsFrom(el)) : Promise.resolve(true);
        return asked.then(function (yes) {
            if (!yes) return false;
            if (el.hasAttribute('data-undo')) {
                return undoFrom(el, function (o) {
                    return global.fetch(el.href, { credentials: 'same-origin', keepalive: !!o.keepalive });
                });
            }
            el.__insightsPass = true;
            el.click();   // runs the element's own handler, or follows the link / submits its form
            return true;
        });
    }

    if (doc && doc.addEventListener) {
        doc.addEventListener('submit', onSubmit, true);
        doc.addEventListener('click', onClick, true);
    }

    /* ------------------------------------------------------------ saving */

    /**
     * Insights.saving(field, promise) -> the same promise
     * For a field that saves on change: "Saving..." beside it at once, then
     * "Saved" for a moment. Resolve false when it was not saved; the note goes and
     * the caller says why. Anything that is not a promise (nothing to save) is
     * passed through. The note takes no room, so nothing moves under the pointer.
     */
    function saving(field, work) {
        if (!field || !field.parentNode || !work || typeof work.then !== 'function') return work;
        if (field.__insightsSaving) field.__insightsSaving();
        var line = make('span', 'insights-saving');
        var words = make('span', 'insights-saving-text', 'Saving...');
        line.setAttribute('role', 'status');
        line.appendChild(words);
        field.parentNode.insertBefore(line, field.nextSibling);
        function clear() {
            if (line.parentNode) line.parentNode.removeChild(line);
            if (field.__insightsSaving === clear) field.__insightsSaving = null;
        }
        field.__insightsSaving = clear;
        work.then(function (saved) {
            if (saved === false) { clear(); return; }
            words.textContent = 'Saved';
            global.setTimeout(clear, 1800);
        }, clear);
        return work;
    }

    /* ---------------------------------------------------------- progress */

    function bar(label) {
        var track = make('div', 'progress insights-progress-track');
        track.setAttribute('role', 'progressbar');
        track.setAttribute('aria-label', label);
        track.setAttribute('aria-valuemin', '0');
        track.setAttribute('aria-valuemax', '100');
        var fill = make('div', 'progress-bar');
        track.appendChild(fill);
        return {
            element: track,
            set: function (share) {
                var percent = Math.round(100 * Math.max(0, Math.min(1, share)));
                track.setAttribute('aria-valuenow', String(percent));
                fill.setAttribute('style', 'width: ' + percent + '%');
            }
        };
    }

    /**
     * var p = Insights.progress({title: 'Posting', total: 12});
     * for (...) { if (p.stopped) break; p.step('LinkedIn'); await send(); }
     * p.close();
     *
     * For a page that sends many requests one after another. Shows "Posting 3 of
     * 12, LinkedIn", a bar of what is finished, and Stop, which ends the run
     * before the next one starts. Leaving the page would end it too, so the
     * browser asks first. With one item there is nothing to count and nothing
     * is drawn. Always close it, also after a failure.
     */
    function progress(opts) {
        var total = opts.total, at = 0, open = true;
        var state = { stopped: false, step: function () {}, close: function () { open = false; } };
        if (!(total > 1)) return state;

        var item = make('div', 'insights-progress');
        item.setAttribute('aria-live', 'off');   // read on request; every step aloud is noise
        var words = make('div', 'insights-progress-text', opts.title + ' ' + total);
        var track = bar(opts.title);
        track.set(0);
        var foot = make('div', 'insights-progress-foot');
        foot.appendChild(make('span', 'small text-muted', 'Keep this page open.'));
        var stop = button('Stop', 'btn btn-sm btn-outline-secondary', function () {
            state.stopped = true;
            stop.disabled = true;
            stop.textContent = 'Stopping...';
        });
        foot.appendChild(stop);
        item.appendChild(words);
        item.appendChild(track.element);
        item.appendChild(foot);
        stack().appendChild(item);

        state.step = function (detail) {
            track.set(at / total);
            at += 1;
            words.textContent = opts.title + ' ' + at + ' of ' + total + (detail ? ', ' + detail : '');
        };
        state.close = function () {
            open = false;
            if (item.parentNode) item.parentNode.removeChild(item);
        };
        if (global.addEventListener) {
            global.addEventListener('beforeunload', function (event) {
                if (!open) return;
                event.preventDefault();
                event.returnValue = '';
            });
        }
        return state;
    }

    /* ------------------------------------------------------------ follow */

    var TOOK = 'insights-took:';

    function spell(seconds) {
        if (seconds < 90) return seconds + (seconds === 1 ? ' second' : ' seconds');
        return Math.round(seconds / 60) + ' minutes';
    }
    function lastTime(key) {
        try { return parseInt(global.localStorage.getItem(TOOK + key), 10) || 0; } catch (e) { return 0; }
    }

    /**
     * var job = Insights.follow(box, {form: formData, kind: 'openai:url:40', first: 'Sending'});
     * ... post formData ...
     * job.end(worked);
     *
     * For one long request. Adds a progress_id to the form and asks the server
     * what that request is doing; box lists the steps, finished ones ticked. The
     * time is counted, and compared with the last run of the same kind on this
     * browser. There is no percentage, because nobody knows it.
     */
    function follow(box, opts) {
        var id = new Date().getTime().toString(36) + '-' + Math.random().toString(36).slice(2, 12);
        var started = new Date().getTime(), before = lastTime(opts.kind), live = true;
        opts.form.append('progress_id', id);

        box.innerHTML = '';
        var list = make('ul', 'insights-steps');
        list.setAttribute('role', 'status');
        var clock = make('div', 'small text-muted insights-steps-clock');
        box.appendChild(list);
        box.appendChild(clock);

        function seconds() { return Math.round((new Date().getTime() - started) / 1000); }
        function draw(steps) {
            var shown = steps.map(function (text, i) { return (i < steps.length - 1 ? '+' : '-') + text; }).join('\n');
            if (list.__shown === shown) return;
            list.__shown = shown;
            list.innerHTML = '';
            steps.forEach(function (text, i) {
                var done = i < steps.length - 1;
                var row = make('li', done ? 'is-done' : 'is-now');
                var mark = make('span', done ? 'insights-steps-mark' : 'spinner-border spinner-border-sm', done ? '\u2713' : null);
                mark.setAttribute('aria-hidden', 'true');
                row.appendChild(mark);
                row.appendChild(make('span', null, text));
                list.appendChild(row);
            });
        }
        function tick() {
            if (!live) return;
            clock.textContent = spell(seconds()) + ' so far.' + (before ? ' The last one like this took ' + spell(before) + '.' : '');
            global.setTimeout(tick, 1000);
        }
        function ask() {
            if (!live) return;
            Promise.resolve(global.fetch('/generating/' + id, { credentials: 'same-origin' }))
                .then(function (res) { return res.ok ? res.json() : null; })
                .then(function (state) { if (live && state && state.steps && state.steps.length) draw(state.steps); })
                .catch(function () {})   // the request itself reports a lost connection
                .then(function () { global.setTimeout(ask, 1000); });
        }
        draw([opts.first || 'Sending']);
        tick();
        global.setTimeout(ask, 300);
        return {
            end: function (worked) {
                live = false;
                if (!worked) return;
                try { global.localStorage.setItem(TOOK + opts.kind, String(Math.max(1, seconds()))); } catch (e) { /* private window */ }
            }
        };
    }

    /* ---------------------------------------------------------- skeleton */

    // How many of each shape, and the parts one is drawn from.
    var SHAPES = {
        lines: { count: 4, parts: ['line'] },
        word: { count: 1, parts: ['line'] },
        tiles: { count: 8, parts: ['tile'] },
        rows: { count: 5, parts: ['dot', 'line', 'line short'] },
        chat: { count: 5, parts: ['bubble'] },
        cards: { count: 2, parts: ['line short', 'line', 'line', 'line half'] }
    };

    /**
     * Insights.skeleton(box, 'tiles', {label: 'Loading images'}) -> {remove()}
     *   shape   lines | word | tiles | rows | chat | cards: the one that looks most
     *           like what will replace it, so the page does not jump when it lands
     *   count   how many, when the usual number is wrong
     *   ratio   for tiles in a box that is a grid already: they take its columns, in
     *           this shape ('16 / 9')
     *   append  add it after what is there (more of a list) instead of replacing it
     * For an area that is empty until something loads. The room is taken at once
     * and the grey shapes fade in only after a moment, so a quick answer does not
     * flash. Writing the box's new content removes it; on a failure say what went
     * wrong in its place, or it will wait for ever.
     */
    function skeleton(box, shape, opts) {
        if (!box) return { remove: function () {} };
        opts = opts || {};
        var kind = SHAPES[shape] || SHAPES.lines, name = SHAPES[shape] ? shape : 'lines';
        var inline = name === 'word';
        var piece = inline ? 'span' : 'div';
        var item = make(box.tagName === 'UL' || box.tagName === 'OL' ? 'li' : piece, 'insights-skeleton insights-skeleton-' + name);
        if (opts.ratio) item.className += ' insights-skeleton-grid';
        item.setAttribute('role', 'status');
        item.appendChild(make('span', 'visually-hidden', opts.label || 'Loading'));
        for (var i = 0; i < (opts.count || kind.count); i++) {
            var one = make(piece, 'insights-skeleton-one');
            one.setAttribute('aria-hidden', 'true');
            kind.parts.forEach(function (part) {
                var bone = make('span', 'insights-bone ' + part.split(' ').map(function (p) { return 'is-' + p; }).join(' '));
                if (opts.ratio) bone.setAttribute('style', 'aspect-ratio: ' + opts.ratio);
                one.appendChild(bone);
            });
            item.appendChild(one);
        }
        if (!opts.append) box.innerHTML = '';
        box.appendChild(item);
        return { remove: function () { if (item.parentNode) item.parentNode.removeChild(item); } };
    }

    /* ------------------------------------------------------------ picker */

    function plain(text) {
        var s = String(text || '').toLowerCase();
        return s.normalize ? s.normalize('NFD').replace(/[\u0300-\u036f]/g, '') : s;
    }

    /**
     * Insights.matcher('acme pass') -> function (text) -> true when every word is in it
     * In any order, any case, with or without accents. No words match everything.
     */
    function matcher(query) {
        var words = plain(query).split(/\s+/).filter(Boolean);
        return function (text) {
            var full = plain(text);
            return words.every(function (w) { return full.indexOf(w) !== -1; });
        };
    }

    var pickerSeq = 0, PICKER_MOST = 50;

    /**
     * Insights.picker(select, {placeholder, about, search, none})
     *   about   option -> a second, quieter line that tells two alike apart
     *   search  option -> more words to look in than the ones shown
     *   none    words -> {label, run}: something to offer when nothing matches
     * Turns a long <select> into a search box over the same options. The select
     * stays, hidden, and keeps the value, so what reads it and its onchange work
     * as they did; the options are listed in their own order, titles that match
     * first. Leaving without choosing keeps what was chosen. fieldError(select)
     * shows on the box.
     */
    function picker(select, opts) {
        if (!select || select.__insightsPicker) return;
        opts = opts || {};
        var id = 'insights-picker-' + (++pickerSeq);
        var box = make('div', 'insights-picker'), input = make('input', 'form-control'), list = make('ul', 'insights-picker-list');
        [['type', 'text'], ['id', id], ['role', 'combobox'], ['autocomplete', 'off'], ['spellcheck', 'false'], ['aria-autocomplete', 'list'],
            ['aria-expanded', 'false'], ['aria-controls', id + '-list'], ['placeholder', opts.placeholder || 'Search']]
            .forEach(function (pair) { input.setAttribute(pair[0], pair[1]); });
        list.id = id + '-list';
        list.setAttribute('role', 'listbox');
        list.hidden = true;
        var label = select.id && doc.querySelector('label[for="' + select.id + '"]');
        if (label) {
            label.setAttribute('for', id);
            list.setAttribute('aria-label', label.textContent.trim());
        }
        select.parentNode.insertBefore(box, select);
        box.appendChild(input);
        box.appendChild(list);
        box.appendChild(select);
        select.classList.add('d-none');
        select.__insightsPicker = input;

        var shown = [], active = -1;

        function options() { return Array.prototype.filter.call(select.options, function (o) { return o.value; }); }
        function chosen() { return options().filter(function (o) { return o.value === select.value; })[0]; }
        function title(o) { return o.textContent.trim(); }

        function activate(at) {
            active = shown.length ? (at + shown.length) % shown.length : -1;
            shown.forEach(function (row, i) { row.element.setAttribute('aria-selected', String(i === active)); });
            if (active === -1) { input.removeAttribute('aria-activedescendant'); return; }
            input.setAttribute('aria-activedescendant', shown[active].element.id);
            if (shown[active].element.scrollIntoView) shown[active].element.scrollIntoView({ block: 'nearest' });
        }
        function row(name, about, run) {
            var element = make('li', 'insights-picker-row');
            element.id = id + '-' + shown.length;
            element.setAttribute('role', 'option');
            element.setAttribute('aria-selected', 'false');
            element.appendChild(make('span', 'insights-picker-name', name));
            if (about) element.appendChild(make('span', 'insights-picker-about', about));
            // Before the box loses focus, which would close the list under the pointer.
            element.addEventListener('mousedown', function (event) { event.preventDefault(); });
            element.addEventListener('click', run);
            list.appendChild(element);
            shown.push({ element: element, run: run });
        }
        function note(text) {
            var element = make('li', 'insights-picker-note', text);
            element.setAttribute('role', 'presentation');
            list.appendChild(element);
        }
        function draw(query) {
            list.innerHTML = '';
            shown = [];
            var fits = matcher(query), byTitle = [], byRest = [];
            options().forEach(function (o) {
                if (fits(title(o))) byTitle.push(o);
                else if (fits(title(o) + ' ' + (opts.search ? opts.search(o) : ''))) byRest.push(o);
            });
            var found = byTitle.concat(byRest);
            found.slice(0, PICKER_MOST).forEach(function (o) {
                row(title(o), opts.about && opts.about(o), function () { choose(o); });
            });
            if (found.length > PICKER_MOST) note(found.length - PICKER_MOST + ' more. Type to narrow it down.');
            if (!found.length) {
                note('Nothing matches "' + query.trim() + '".');
                var other = opts.none && opts.none(query.trim());
                if (other) row(other.label, '', function () { close(); other.run(); });
            }
            var now = query ? 0 : found.indexOf(chosen());
            activate(now === -1 ? 0 : now);
        }
        function open(query) {
            draw(query);
            list.hidden = false;
            input.setAttribute('aria-expanded', 'true');
        }
        function close() {
            list.hidden = true;
            input.setAttribute('aria-expanded', 'false');
            input.removeAttribute('aria-activedescendant');
        }
        function show() { input.value = chosen() ? title(chosen()) : ''; }
        function set(value) {
            if (select.value === value) return;
            select.value = value;
            if (typeof global.Event === 'function') select.dispatchEvent(new global.Event('change', { bubbles: true }));
        }
        function choose(o) {
            set(o.value);
            show();
            fieldError(select, '');
            close();
        }

        input.addEventListener('focus', function () { if (input.select) input.select(); });
        input.addEventListener('click', function () { if (list.hidden) open(''); });
        input.addEventListener('input', function () { open(input.value); });
        input.addEventListener('blur', function () {
            // Emptied on purpose: nothing chosen. Anything else unfinished goes back to the choice.
            if (!input.value.trim()) set('');
            show();
            close();
        });
        input.addEventListener('keydown', function (event) {
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                event.preventDefault();
                if (list.hidden) open(''); else activate(active + (event.key === 'ArrowDown' ? 1 : -1));
            } else if (event.key === 'Enter' && !list.hidden) {
                event.preventDefault();
                if (shown[active]) shown[active].run();
            } else if (event.key === 'Escape' && !list.hidden) {
                event.preventDefault();
                event.stopPropagation();
                show();
                close();
            }
        });
        show();
    }

    /* ------------------------------------------------------------- check */

    var CHECKS = {
        // "acme.com" becomes "https://acme.com". A path on this server is left alone.
        url: function (value) {
            if (value.charAt(0) === '/') return { value: value };
            var full = /^[a-z][a-z0-9+.-]*:\/\//i.test(value) ? value : 'https://' + value;
            var ok = /^https?:\/\/[^\s\/?#]+\.[^\s\/?#.]{2,}(:\d+)?([\/?#]\S*)?$/i.test(full)
                || /^https?:\/\/(localhost|\d{1,3}(\.\d{1,3}){3})(:\d+)?([\/?#]\S*)?$/i.test(full);
            return ok ? { value: full } : { error: 'That is not a web address. It should look like example.com/page.' };
        },
        // The picker has no seconds, so the current minute still counts as now.
        future: function (value) {
            return new Date(value).getTime() <= new Date().getTime() - 60000
                ? { error: 'That time has already passed. Pick a later one.' } : {};
        },
        handles: function (value, input) {
            var names = value.split(/[,\n]/).map(function (n) { return n.trim().replace(/^@/, ''); }).filter(Boolean);
            var most = parseInt(input.getAttribute('data-most'), 10);
            for (var i = 0; i < names.length; i++) {
                if (!/^[a-z0-9._]{1,30}$/i.test(names[i])) {
                    return { error: '"' + names[i] + '" is not a username. Use letters, numbers, dots and underscores, with a comma between people.' };
                }
            }
            if (most && names.length > most) return { error: 'At most ' + most + ' people. This has ' + names.length + '.' };
            return {};
        }
    };

    function numberProblem(input) {
        if (input.validity && input.validity.badInput) return 'Enter a number.';
        if (!input.value) return '';
        var n = Number(input.value), min = input.getAttribute('min'), max = input.getAttribute('max');
        var low = min !== null && min !== '' && n < Number(min), high = max !== null && max !== '' && n > Number(max);
        if (!low && !high) return '';
        if (min && max) return 'Enter a number from ' + min + ' to ' + max + '.';
        return low ? 'Enter ' + min + ' or more.' : 'Enter ' + max + ' or less.';
    }

    /**
     * Insights.check(input, {focus}) -> true when the value will do
     * Runs by itself when a field with data-check="url|future|handles", or a number
     * field with a min or max, is changed and left. Call it from Save too, so a
     * click that comes first gets the same answer. An empty field is not a mistake
     * yet; whether it may stay empty is for Save to say.
     */
    function check(input, opts) {
        if (!input || !input.getAttribute) return true;
        var kind = CHECKS[input.getAttribute('data-check')], problem = '';
        if (kind) {
            var value = String(input.value || '').trim();
            var found = value ? kind(value, input) : {};
            problem = found.error || '';
            if (found.value && found.value !== input.value) {
                input.value = found.value;
                if (typeof global.Event === 'function' && input.dispatchEvent) input.dispatchEvent(new global.Event('input', { bubbles: true }));
            }
        } else if (input.getAttribute('type') === 'number') {
            problem = numberProblem(input);
        } else {
            return true;
        }
        if (problem || input.__insightsNote) fieldError(input, problem, opts);
        return !problem;
    }

    /**
     * Insights.limit(field)   or   Insights.limit(field, 280, 'X') to set it first
     * Posts are cut at the limit when they go out, so what would be lost is counted
     * while it is typed. Runs by itself on focus and input for a field, or an
     * editable block, with data-limit="280" data-limit-name="X"; call it after
     * filling one from a script.
     */
    function limit(field, characters, platform) {
        if (arguments.length > 1) {
            field.setAttribute('data-limit', characters || '');
            field.setAttribute('data-limit-name', platform || '');
        }
        var most = parseInt(field.getAttribute('data-limit'), 10);
        var text = field.isContentEditable || field.value == null ? field.textContent : field.value;
        var length = Array.from(String(text).trim()).length, over = length - most;
        var note = field.__insightsLimit;
        if (!most) {
            if (note && note.parentNode) note.parentNode.removeChild(note);
            return;
        }
        if (!note || !note.parentNode) {
            note = field.__insightsLimit = make('div');
            field.parentNode.insertBefore(note, field.nextSibling);
        }
        var name = field.getAttribute('data-limit-name');
        note.className = 'insights-limit small ' + (over > 0 ? 'text-danger' : 'text-muted');
        note.textContent = over > 0
            ? length + ' of ' + most + ' characters. The last ' + over + ' will be cut on ' + name + '.'
            : length + ' of ' + most + ' characters (' + name + ')';
    }

    var waitingCheck = null;
    function onFieldChange(event) {
        var field = event.target;
        if (!field || !field.getAttribute) return;
        // A date is typed a part at a time, and each part is a change. Wait for the last.
        if (field.getAttribute('data-check') === 'future') {
            global.clearTimeout(waitingCheck);
            waitingCheck = global.setTimeout(function () { check(field); }, 900);
            return;
        }
        check(field);
    }
    function onFieldInput(event) {
        var field = event.target;
        if (field && field.getAttribute && field.getAttribute('data-limit')) limit(field);
    }

    if (doc && doc.addEventListener) {
        doc.addEventListener('change', onFieldChange, true);
        doc.addEventListener('input', onFieldInput, true);
        doc.addEventListener('focusin', onFieldInput, true);
    }

    /* ---------------------------------------------------------- nextHour */

    /**
     * Insights.nextHour() -> "2026-12-24T16:00", for a datetime-local input.
     * The input reads its value as local time. toISOString() is UTC, so slicing
     * that offers a time that is hours off.
     */
    function nextHour() {
        var at = new Date();
        at.setHours(at.getHours() + 1, 0, 0, 0);
        function two(n) { return (n < 10 ? '0' : '') + n; }
        return at.getFullYear() + '-' + two(at.getMonth() + 1) + '-' + two(at.getDate()) + 'T' + two(at.getHours()) + ':00';
    }

    /* ------------------------------------------------------------ export */

    global.Insights = {
        __ui: 1,
        toast: toast,
        confirm: confirm,
        busy: busy,
        explain: explain,
        fieldError: fieldError,
        deferred: deferred,
        done: done,
        nextHour: nextHour,
        saving: saving,
        progress: progress,
        follow: follow,
        skeleton: skeleton,
        picker: picker,
        matcher: matcher,
        check: check,
        limit: limit,
        _flushPending: flushPending
    };

    // The old name, kept because pages and gate scripts call it. A page that
    // still defines its own showToast replaces this one; that copy is debt the
    // ratchet in scripts/check_ux.py counts.
    if (typeof global.showToast !== 'function') {
        global.showToast = function (message, type) { return toast(message, type); };
    }
})(window);
