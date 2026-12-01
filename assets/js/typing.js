(() => {
  // Types the hero title once on load. Loaded in <head> so the title is hidden before first paint.
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const root = document.documentElement;
  root.classList.add('title-typing');
  // Never leave the title hidden if something below fails.
  const reveal = () => root.classList.remove('title-typing');
  const safety = setTimeout(reveal, 6000);

  document.addEventListener('DOMContentLoaded', () => {
    const title = document.querySelector('.title');
    if (!title) { reveal(); return; }
    title.setAttribute('aria-label', title.textContent.replace(/\s+/g, ' ').trim());

    const walker = document.createTreeWalker(title, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    const chars = [];
    nodes.forEach(node => {
      const frag = document.createDocumentFragment();
      for (const c of node.data) {
        const s = document.createElement('span');
        s.className = 'ch';
        s.setAttribute('aria-hidden', 'true');
        s.textContent = c;
        frag.append(s);
        chars.push(s);
      }
      node.replaceWith(frag);
    });

    let i = 0;
    function step() {
      if (i) chars[i - 1].classList.remove('caret');
      chars[i].classList.add('on', 'caret');
      i += 1;
      if (i < chars.length) {
        setTimeout(step, chars[i - 1].textContent === ' ' ? 130 : 55 + Math.random() * 45);
        return;
      }
      clearTimeout(safety);
      reveal();
      setTimeout(() => chars[i - 1].classList.remove('caret'), 2400);
    }
    setTimeout(step, 350);
  });
})();
