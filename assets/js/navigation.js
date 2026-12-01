(() => {
  const toc = document.getElementById('contents');
  const button = document.getElementById('contents-toggle');
  const links = [...toc.querySelectorAll('a'), ...document.querySelectorAll('.nav-links a')];
  const sections = [...document.querySelectorAll('main > section[id]')];
  const wide = matchMedia('(min-width:70rem)');
  document.documentElement.classList.add('has-contents');
  button.hidden = false;

  function setOpen(open) {
    button.setAttribute('aria-expanded', String(open));
    toc.classList.toggle('is-open', open);
  }
  button.addEventListener('click', () => {
    const open = button.getAttribute('aria-expanded') !== 'true';
    setOpen(open);
    if (open) (toc.querySelector('[aria-current]') || toc.querySelector('a')).focus({ preventScroll: true });
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && toc.classList.contains('is-open')) {
      setOpen(false);
      button.focus({ preventScroll: true });
    }
  });
  function dismissOutside(event) {
    if (toc.classList.contains('is-open') && !toc.contains(event.target) && !button.contains(event.target)) setOpen(false);
  }
  document.addEventListener('pointerdown', dismissOutside);
  document.addEventListener('focusin', dismissOutside);
  wide.addEventListener('change', () => setOpen(false));
  toc.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (!link || !toc.classList.contains('is-open') || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const heading = document.querySelector(link.hash + ' h2');
    setOpen(false);
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    // The link's default action handles the fragment, scrolling, and browser history.
  });

  let current, pending = false;
  function markSection() {
    pending = false;
    let id = '';
    for (const section of sections) {
      if (section.getBoundingClientRect().top > Math.min(innerHeight * .35, 240)) break;
      id = section.id;
    }
    if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) id = sections[sections.length - 1].id;
    if (current === id) return;
    current = id;
    for (const link of links) {
      if (link.hash === '#' + id) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }
  function schedule() {
    if (!pending) { pending = true; requestAnimationFrame(markSection); }
  }
  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule);
  window.addEventListener('pageshow', schedule);
  new ResizeObserver(schedule).observe(document.querySelector('main'));
  markSection();
})();
