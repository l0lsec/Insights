/* Sizes the text of a graphic (templates/graphic.html) so nothing overflows.
 *
 * One file for the preview in the editor and for the drawn picture (graphics.py
 * runs it in the headless browser), so the two always agree.
 *
 * Each slide's text scales as one, from --k. The largest scale at which the text
 * is inside its box and no word is wider than its line wins. A word too long for
 * a line even at the smallest scale is broken rather than run off the picture, and
 * the big number shrinks to its line by itself (--n), leaving the words their size.
 * The inner slides of a carousel share the smallest scale among them, so the
 * text does not change size as someone swipes.
 *
 * Returns [{fits, scale, smallest}] in slide order; smallest is the smallest
 * text on the slide in pixels.
 */
function fitGraphic(doc) {
    const LEAST = 0.4, MOST = 1.35;
    const slides = Array.from(doc.querySelectorAll('.stage')).map(stage => {
        const body = stage.querySelector('.body');
        const fit = stage.querySelector('.fit');
        const texts = Array.from(fit.querySelectorAll('[data-field]'));
        const number = fit.querySelector('.num');
        const at = scale => {
            fit.style.setProperty('--k', scale);
            if (number) {
                fit.style.setProperty('--n', 1);
                fit.style.setProperty('--n', Math.min(1, number.clientWidth / number.scrollWidth * 0.98));
            }
            return fit.offsetHeight <= body.clientHeight + 0.5 &&
                fit.scrollWidth <= body.clientWidth + 0.5 && texts.every(el => el.scrollWidth <= el.clientWidth + 1);
        };
        const largest = () => {
            if (at(MOST)) return MOST;
            let low = LEAST, high = MOST;
            for (let i = 0; i < 9; i++) {
                const middle = (low + high) / 2;
                if (at(middle)) low = middle; else high = middle;
            }
            return low;
        };
        fit.classList.remove('break-words');
        let scale = largest();
        if (!at(scale)) {
            fit.classList.add('break-words');
            scale = largest();
        }
        return { stage, texts, at, scale };
    });
    const inner = slides.filter(slide => slide.stage.classList.contains('d-slide'));
    const shared = Math.min(...inner.map(slide => slide.scale));
    inner.forEach(slide => { slide.scale = shared; });
    return slides.map(slide => ({
        fits: slide.at(slide.scale),
        scale: slide.scale,
        smallest: Math.min(...slide.texts.filter(el => el.textContent.trim())
            .map(el => parseFloat(doc.defaultView.getComputedStyle(el).fontSize))),
    }));
}
