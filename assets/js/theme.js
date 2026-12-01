(() => {
  const root = document.documentElement;
  const key = 'harness2-theme';
  try { if (localStorage.getItem(key) === 'dark') root.dataset.theme = 'dark'; } catch {}

  document.addEventListener('DOMContentLoaded', () => {
    const button = document.getElementById('theme-toggle');
    const browserColor = document.querySelector('meta[name="theme-color"]');
    function sync() {
      const label = root.dataset.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      button.setAttribute('aria-label', label);
      button.title = label;
      browserColor.content = getComputedStyle(root).getPropertyValue('--hero-band').trim();
    }
    sync();
    button.hidden = false;
    function changeTheme() {
      const theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      root.dataset.theme = theme;
      try { localStorage.setItem(key, theme); } catch {}
      sync();
      window.dispatchEvent(new Event('themechange'));
    }
    let transitioning = false;
    button.addEventListener('click', () => {
      if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) {
        changeTheme();
        return;
      }
      if (transitioning) return;
      transitioning = true;
      document.startViewTransition(changeTheme).finished.finally(() => { transitioning = false; });
    });
  });
})();
