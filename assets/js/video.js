(() => {
  // Overview video: starts when it scrolls into view, pauses when it leaves.
  const video = document.getElementById('ov-player');
  if (!video) return;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return; // leave it paused
  let started = false;
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting) { if (!started) started = true; video.play().catch(() => {}); }
    else if (!video.paused) video.pause();
  }, { threshold: .15 }).observe(video);
})();
