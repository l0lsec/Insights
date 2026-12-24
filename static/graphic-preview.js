/* Shows a graphic's page (templates/graphic.html) inside another page, at any size.
 *
 * It is the page the picture is drawn from, sized with the same fitGraphic, so what
 * shows here is what gets posted. Needs graphic-fit.js.
 *
 *   showGraphic(box, html, scaleOf)  ->  Promise of the page's document
 *
 * ``scaleOf(width, height)`` says how much of its full size to show it at; it is
 * asked again when the box changes size. The frame is kept between calls.
 */
function showGraphic(box, html, scaleOf) {
    let frame = box.querySelector('iframe');
    if (!frame) {
        const holder = document.createElement('div');
        frame = document.createElement('iframe');
        frame.title = box.dataset.title || 'Picture';
        frame.style.cssText = 'border: 0; display: block; transform-origin: 0 0';
        holder.style.overflow = 'hidden';
        holder.append(frame);
        box.append(holder);
        new ResizeObserver(() => { if (box.rescale) box.rescale(); }).observe(box);
    }
    return new Promise(resolve => {
        frame.onload = () => {
            const doc = frame.contentDocument;
            const width = doc.body.scrollWidth, height = doc.body.scrollHeight;
            frame.width = width;
            frame.height = height;
            fitGraphic(doc);
            box.rescale = () => {
                const scale = scaleOf(width, height);
                frame.style.transform = `scale(${scale})`;
                frame.parentElement.style.width = `${Math.round(width * scale)}px`;
                frame.parentElement.style.height = `${Math.round(height * scale)}px`;
            };
            box.rescale();
            resolve(doc);
        };
        frame.srcdoc = html;
    });
}
