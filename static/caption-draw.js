/* Puts one group of caption words in a .caption-strip, one of them lit.
 *
 * One file for the preview (templates/video.html) and for the finished video
 * (video_render.py runs it in the drawing browser), so the two always agree.
 * `lit` is the number of the word being said, or -1 for none. `look` is
 * {style, colors: {accent, on_accent, accent_ink}, unit}; unit is the size of one
 * pixel of a 1080 wide frame. Words are text, never markup.
 */
function drawCaption(strip, words, lit, look) {
    strip.className = 'caption-strip caption-' + look.style;
    strip.style.setProperty('--u', look.unit);
    strip.style.setProperty('--fit', 1);
    for (const [name, color] of Object.entries(look.colors)) strip.style.setProperty('--' + name.replace('_', '-'), color);
    const said = document.createElement('div');
    said.className = 'caption-said';
    words.forEach((text, i) => {
        const word = document.createElement('span');
        word.className = 'caption-word' + (i === lit ? ' is-lit' : '');
        word.textContent = text;
        said.append(word, ' ');
    });
    strip.replaceChildren(...(words.length ? [said] : []));
    if (!words.length) return;
    // A word wider than the frame, or more lines than the band holds, makes the text smaller.
    const across = strip.clientWidth, down = strip.clientHeight || Infinity;
    for (let turn = 0; turn < 4; turn++) {
        const wide = Math.max(said.scrollWidth, ...Array.from(said.children, word => word.offsetWidth +
            2 * parseFloat(getComputedStyle(said).paddingLeft)));
        const over = Math.max(wide / across, said.offsetHeight / down);
        if (over <= 1) break;
        strip.style.setProperty('--fit', parseFloat(strip.style.getPropertyValue('--fit')) / over * 0.98);
    }
}
