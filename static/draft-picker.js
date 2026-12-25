/*
 * How many drafts Generate writes, on Compose and on an article.
 *
 * Each platform ticked multiplies the count, so four ticks and "10" is forty
 * drafts, and nothing on the page said so. The button now names the total, and
 * the ticks and the count start as they were for the last set that was made in
 * this browser. The first time, the server ticks the connected platforms and
 * suggests a small number.
 *
 *   DraftPicker.start({kind: 'compose', button: element, total: element});
 *   DraftPicker.draw();       after changing the count from a script
 *   DraftPicker.remember();   once drafts were made; remember({count: false}) for a
 *                             post written by hand, which has platforms and no count
 */
(function (global) {
    'use strict';
    var doc = global.document, page = null;
    var NAMES = { linkedin: 'LinkedIn', threads: 'Threads', twitter: 'X', facebook: 'Facebook', instagram: 'Instagram', youtube: 'YouTube' };

    function boxes() { return Array.prototype.slice.call(doc.querySelectorAll('#platform-checkboxes input')); }
    function counter() { return doc.getElementById('posts-per-platform'); }
    function ticked() { return boxes().filter(function (b) { return b.checked; }).map(function (b) { return b.value; }); }

    // The count as typed, or 0 while it is empty or outside what the field takes.
    function count() {
        var input = counter(), n = Number(input.value);
        return n >= Number(input.min) && n <= Number(input.max) && n % 1 === 0 ? n : 0;
    }

    function saved() {
        try { return JSON.parse(global.localStorage.getItem('insights-drafts:' + page.kind)) || {}; } catch (e) { return {}; }
    }

    function list(names) {
        return names.length < 2 ? names.join('') : names.slice(0, -1).join(', ') + ' and ' + names[names.length - 1];
    }

    function draw() {
        if (!page) return;
        var platforms = ticked(), each = count(), all = platforms.length * each;
        page.button.textContent = '\u2728 ' + (all ? 'Generate ' + all + (all === 1 ? ' draft' : ' drafts') : 'Generate drafts');
        page.total.textContent = !platforms.length ? 'Tick at least one platform.'
            : !each ? '' : each + (platforms.length > 1 ? ' each' : '') + ' for ' + list(platforms.map(function (p) { return NAMES[p] || p; })) + '.';
    }

    function start(options) {
        page = options;
        var before = saved(), input = counter();
        var known = boxes().filter(function (b) { return (before.platforms || []).indexOf(b.value) !== -1; });
        if (known.length) {
            boxes().forEach(function (b) {
                b.checked = known.indexOf(b) !== -1;
                var tile = b.closest('.platform-checkbox-box');
                if (tile) tile.classList.toggle('selected', b.checked);
            });
        }
        if (before.count >= 1) input.value = Math.min(Math.floor(before.count), Number(input.max));
        input.addEventListener('input', draw);
        // Compose ticks its tiles from a click, an article from the box itself.
        var group = doc.getElementById('platform-checkboxes');
        group.addEventListener('click', draw);
        group.addEventListener('change', draw);
        draw();
    }

    function remember(what) {
        if (!page || !ticked().length) return;
        var next = { platforms: ticked(), count: what && what.count === false ? saved().count : count() };
        try { global.localStorage.setItem('insights-drafts:' + page.kind, JSON.stringify(next)); } catch (e) { /* private window */ }
    }

    global.DraftPicker = { start: start, draw: draw, remember: remember };
})(window);
