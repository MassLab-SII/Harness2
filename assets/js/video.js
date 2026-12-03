(() => {
  // Hero link opens the overview video in a native modal; closing stops playback.
  const dlg = document.getElementById('vmodal');
  if (!dlg || !dlg.showModal) return;
  const link = document.getElementById('watch-video'), video = document.getElementById('vmodal-player');
  link.addEventListener('click', () => { dlg.showModal(); video.play().catch(() => {}); });
  const shut = () => { video.pause(); video.currentTime = 0; if (dlg.open) dlg.close(); };
  document.getElementById('vmodal-close').addEventListener('click', shut);
  dlg.addEventListener('click', e => { if (e.target === dlg) shut(); }); // click the backdrop
  dlg.addEventListener('cancel', e => { e.preventDefault(); shut(); }); // Esc
})();
