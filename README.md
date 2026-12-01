# Harness Tax for GUI Agents — project page

Static site: plain HTML, CSS and JavaScript, with a hand-written WebGL background. There is no build step and nothing to install to serve it.

```
index.html
assets/css/style.css
assets/js/theme.js      light/dark theme and saved preference
assets/js/navigation.js section navigation and mobile contents menu
assets/js/field.js      WebGL background (126-node lattice + dust)
assets/js/app.js        leaderboard, configuration explorer, SFT panel
assets/data/summary.json  Table 1 statistics and 126 configuration means per model (generated)
assets/icons/             model logos (generated)
```

## Preview locally

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploy (GitHub Pages)

Published from the `gh-pages` branch of https://github.com/MassLab-SII/Harness2 at https://masslab-sii.github.io/Harness2/. `.nojekyll` is included so files are served as-is.
