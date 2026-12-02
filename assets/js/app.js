// Harness² project page: leaderboard, configuration explorer, SFT panel. Data: assets/data/summary.json.
(async function () {
  const D = await (await fetch('assets/data/summary.json')).json();
  const $ = s => document.querySelector(s);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

  const PROTO = [['native_tool_calls', 'Native calls'], ['python_block', 'Python blocks'], ['json_block', 'JSON blocks']];
  const IFACE = [['unified_schema', 'Unified-schema'], ['code_as_action', 'Code-as-action'], ['primitive', 'Primitive']];
  function readChartPalette() {
    const css = getComputedStyle(document.documentElement);
    const token = name => css.getPropertyValue('--' + name).trim();
    return { ink: token('fg'), muted: token('dim'), accent: token('accent'), line: token('line2'), band: token('chart-band'),
      interfaces: { unified_schema: token('i-unified'), code_as_action: token('i-code'), primitive: token('i-prim') } };
  }
  let palette = readChartPalette();
  const PAIRS = [['full', 1], ['full', 5], ['full', 10], ['recent_k', 1], ['recent_k', 5], ['recent_k', 10], ['step_brief', 1]];
  const PAIR_LABEL = ([h, n]) => ({ full: 'Full', recent_k: 'Recent', step_brief: 'Briefs' }[h]) + ' · ' + n;
  const RES = [['1920x1080', '1920×1080'], ['1280x720', '1280×720']];

  const cfgId = (f, t, n, h, r) => `${f}__${t}__images${n}__${h}__${r}`;
  const cfgIndex = Object.fromEntries(D.configs.map((c, i) => [c.id, i]));
  for (const m of D.models) m.cfgMeans = m.cfg_means;
  const fmt = v => isNaN(v) ? '—' : v.toFixed(2);
  const sgn = v => (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v).toFixed(2);

  // Colour scale for 0..100.
  const STOPS = [[0, [11, 20, 48]], [25, [29, 61, 143]], [50, [47, 127, 208]], [75, [79, 211, 240]], [100, [200, 251, 255]]];
  function color(v, a = 1) {
    if (isNaN(v)) return `rgba(40,46,64,${a})`;
    for (let i = 1; i < STOPS.length; i++) if (v <= STOPS[i][0]) {
      const [x0, c0] = STOPS[i - 1], [x1, c1] = STOPS[i], k = (v - x0) / (x1 - x0);
      return `rgba(${c0.map((c, j) => Math.round(c + (c1[j] - c) * k)).join(',')},${a})`;
    }
    return `rgba(200,251,255,${a})`;
  }

  /* ---------------- leaderboard ---------------- */
  let sortKey = 'hi', sortDir = -1;
  const board = $('#board'), detailsButton = $('#board-details');
  const headers = [...board.querySelectorAll('th[data-k]')];
  const tbody = $('#board tbody');
  function renderBoard() {
    const rows = D.models.map(m => ({ m, ...m.stats, label: m.label }));
    const byHi = [...rows].sort((a, b) => b.hi - a.hi); byHi.forEach((r, i) => r.rank = i + 1);
    rows.sort((a, b) => {
      return typeof a[sortKey] === 'string' ? sortDir * a[sortKey].localeCompare(b[sortKey]) : sortDir * (a[sortKey] - b[sortKey]);
    });
    const best = k => Math.max(...rows.map(r => r[k]));
    tbody.innerHTML = rows.map(r => `
      <tr data-id="${r.m.id}">
        <td class="num">${r.rank}</td>
        <td><div class="mcell"><img src="assets/icons/${r.m.icon}.png" alt="">${r.label}<span class="tag">${r.m.kind === 'open' ? 'open' : 'closed'}</span></div></td>
        <td class="num hi ${r.hi === best('hi') ? 'top' : ''}">${fmt(r.hi)}</td>
        <td class="num ${r.mean === best('mean') ? 'top' : ''}">${fmt(r.mean)}</td>
        <td class="num detail">${fmt(r.worst)}</td><td class="num detail">${fmt(r.best)}</td><td class="num detail">${fmt(r.sd)}</td>
        <td class="num detail">${fmt(r.p10)}–${fmt(r.p90)}</td>
        <td><canvas class="strip" data-id="${r.m.id}"></canvas></td>
      </tr>`).join('');
    headers.forEach(th => {
      if (th.dataset.k === sortKey) th.setAttribute('aria-sort', sortDir === -1 ? 'descending' : 'ascending');
      else th.removeAttribute('aria-sort');
    });
    tbody.querySelectorAll('canvas.strip').forEach(drawStrip);
    tbody.querySelectorAll('tr').forEach(tr => tr.addEventListener('click', () => {
      selectModel(tr.dataset.id); document.getElementById('explorer').scrollIntoView();
    }));
  }
  function drawStrip(cv) {
    const m = D.models.find(x => x.id === cv.dataset.id), dpr = devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight; cv.width = w * dpr; cv.height = h * dpr;
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    g.strokeStyle = palette.line; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    const sorted = [...m.cfgMeans].sort((a, b) => a - b), q = p => sorted[Math.floor(p * (sorted.length - 1))];
    g.fillStyle = palette.band; g.fillRect(q(.25) / 100 * w, 4, (q(.75) - q(.25)) / 100 * w, h - 8);
    D.configs.forEach((c, i) => {
      const x = 3 + m.cfgMeans[i] / 100 * (w - 6), y = h / 2 + (((i * 37) % 11) - 5) * 1.8;
      g.fillStyle = palette.interfaces[c.tool]; g.globalAlpha = .85;
      g.beginPath(); g.arc(x, y, 1.9, 0, 7); g.fill();
    });
    g.globalAlpha = 1; g.fillStyle = palette.ink; g.fillRect(m.stats.mean / 100 * w - .5, 2, 1, h - 4);
  }
  headers.forEach(th => th.querySelector('button').addEventListener('click', () => {
    if (sortKey === th.dataset.k) sortDir *= -1;
    else { sortKey = th.dataset.k; sortDir = ['rank', 'label'].includes(sortKey) ? 1 : -1; }
    renderBoard();
  }));
  detailsButton.addEventListener('click', () => {
    const expanded = board.classList.toggle('show-details');
    detailsButton.setAttribute('aria-expanded', String(expanded));
    detailsButton.textContent = expanded ? 'Fewer metrics' : 'More metrics';
    $('#board-note').hidden = !expanded;
    if (!expanded && headers.some(th => th.dataset.k === sortKey && th.classList.contains('detail'))) {
      sortKey = 'hi'; sortDir = -1;
    }
    renderBoard();
  });
  detailsButton.hidden = false;
  renderBoard();
  window.addEventListener('resize', () => tbody.querySelectorAll('canvas.strip').forEach(drawStrip));

  /* ---------------- explorer ---------------- */
  const S = {};
  function loadInterfaceSwitch() {
    S.model = 'k3';
    S.refMode = 'fixed';
    S.ref = D.harness_tax_example.alternative; // Primitive, before the switch shown in Overview.
    setFromId(D.harness_tax_example.reference); // Unified, after the switch.
  }
  loadInterfaceSwitch();
  S.model = 'astra'; // Open on the top model; the Overview link still loads the Kimi K3 switch.
  $('#explore-switch').addEventListener('click', () => { loadInterfaceSwitch(); update(); });
  const chips = $('#chips');
  const chipOrder = ['astra', 'fable', 'qwen38', 'glm', 'k3', 'k26', 'deepseek', 'qwen35'];
  const chipRanks = new Map(chipOrder.map((id, i) => [id, i]));
  const chipModels = [...D.models].sort((a, b) => (chipRanks.get(a.id) ?? chipOrder.length) - (chipRanks.get(b.id) ?? chipOrder.length));
  chips.innerHTML = chipModels.map(m => `<button class="chip" data-id="${m.id}"><img src="assets/icons/${m.icon}.png" alt="">${m.label}</button>`).join('');
  chips.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => selectModel(b.dataset.id)));

  const controls = $('#controls');
  const groups = [
    ['Action interface', 't', IFACE.map(([v, l]) => [v, l])],
    ['Output protocol', 'f', PROTO.map(([v, l]) => [v, l])],
    ['History · screenshots', 'pair', PAIRS.map((p, i) => [i, PAIR_LABEL(p)])],
    ['Input resolution', 'r', RES.map(([v, l]) => [v, l])],
  ];
  controls.innerHTML = groups.map(([lab, key, opts]) => `<div class="ctl"><label>${lab}</label><div class="seg" data-key="${key}">${
    opts.map(([v, l]) => `<button data-v="${v}">${l}</button>`).join('')}</div></div>`).join('');
  controls.querySelectorAll('.seg').forEach(seg => seg.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const k = seg.dataset.key; S[k] = k === 'pair' ? +b.dataset.v : b.dataset.v; update();
  }));

  function currentId() { const [h, n] = PAIRS[S.pair]; return cfgId(S.f, S.t, n, h, S.r); }
  function model() { return D.models.find(m => m.id === S.model); }
  function selectModel(id) { S.model = id; update(); }
  function setFromId(id) {
    const c = D.configs[cfgIndex[id]];
    S.f = c.format; S.t = c.tool; S.r = c.resolution; S.pair = PAIRS.findIndex(([h, n]) => h === c.history && n === c.images);
  }
  function bestId(m) { let b = 0; m.cfgMeans.forEach((v, i) => { if (v > m.cfgMeans[b]) b = i; }); return D.configs[b].id; }
  const describe = id => {
    const c = D.configs[cfgIndex[id]];
    return `${IFACE.find(x => x[0] === c.tool)[1]} · ${PROTO.find(x => x[0] === c.format)[1]} · ${PAIR_LABEL([c.history, c.images])} · ${c.resolution.replace('x', '×')}`;
  };

  $('#setref').addEventListener('click', () => { S.ref = currentId(); S.refMode = 'fixed'; update(); });
  $('#bestref').addEventListener('click', () => { S.refMode = 'best'; update(); });

  // Animated number readout.
  function tween(el, to, render) {
    const from = parseFloat(el.dataset.v ?? to), t0 = performance.now(); el.dataset.v = to;
    if (reducedMotion.matches) { el.textContent = render(to); return; }
    (function step(now) {
      const k = Math.min(1, (now - t0) / 450), e = 1 - Math.pow(1 - k, 3), v = from + (to - from) * e;
      el.textContent = render(v); if (k < 1) requestAnimationFrame(step);
    })(t0);
  }

  function update() {
    const m = model(), id = currentId(), i = cfgIndex[id], v = m.cfgMeans[i];
    if (S.refMode === 'best') S.ref = bestId(m);
    const ref = m.cfgMeans[cfgIndex[S.ref]], tax = v - ref;
    chips.querySelectorAll('.chip').forEach(b => b.classList.toggle('on', b.dataset.id === S.model));
    controls.querySelectorAll('.seg').forEach(seg => seg.querySelectorAll('button').forEach(b =>
      b.classList.toggle('on', String(S[seg.dataset.key]) === b.dataset.v)));
    $('#cfgid').textContent = id;
    tween($('#score'), v, x => x.toFixed(2));
    const taxEl = $('#tax'); tween(taxEl, tax, sgn);
    taxEl.className = 'numeric ' + (tax < -0.005 ? 'neg' : tax > 0.005 ? 'pos' : '');
    $('#taxlab').textContent = S.refMode === 'best' ? 'vs model\'s best harness' : 'vs reference harness';
    const order = [...m.cfgMeans].map((x, j) => [x, j]).sort((a, b) => b[0] - a[0]);
    $('#rank').textContent = (order.findIndex(([, j]) => j === i) + 1) + ' / 126';
    $('#gapbest').textContent = sgn(v - order[0][0]);
    $('#refid').textContent = 'Reference: ' + describe(S.ref) + ' — ' + fmt(ref);
    drawMap(); drawBars();
  }

  /* harness map */
  const map = $('#map'), tip = $('#tip');
  const ROWS = [], COLS = [];
  IFACE.forEach(([t]) => PROTO.forEach(([f]) => ROWS.push([t, f])));
  RES.forEach(([r]) => PAIRS.forEach((p, k) => COLS.push([r, k])));
  let geom = null, hover = null;
  function drawMap() {
    const dpr = devicePixelRatio || 1, w = map.clientWidth, narrow = w < 640;
    const left = narrow ? 92 : 150, top = narrow ? 54 : 50, right = 10, bottom = 8;
    const cw = (w - left - right) / COLS.length, ch = Math.min(34, Math.max(22, cw * 0.62)), h = top + ch * ROWS.length + bottom + 6;
    map.style.height = h + 'px'; map.width = w * dpr; map.height = h * dpr;
    const g = map.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    geom = { left, top, cw, ch };
    const m = model(), cur = cfgIndex[currentId()], refI = cfgIndex[S.ref];
    g.font = `11px ${getComputedStyle(document.body).fontFamily}`;
    // column headers
    RES.forEach(([, lab], ri) => {
      const x0 = left + ri * 7 * cw;
      g.fillStyle = palette.accent; g.textAlign = 'center'; g.fillText(lab, x0 + 3.5 * cw, 14);
      g.strokeStyle = palette.line; g.beginPath(); g.moveTo(x0 + 4, 20); g.lineTo(x0 + 7 * cw - 4, 20); g.stroke();
    });
    COLS.forEach(([, k], c) => {
      const [hh, n] = PAIRS[k]; g.fillStyle = palette.muted; g.textAlign = 'center';
      const lab = { full: 'F', recent_k: 'R', step_brief: 'B' }[hh], x = left + (c + .5) * cw;
      // Narrow screens stack letter over image count so neighbouring labels do not collide.
      if (narrow) { g.fillText(lab, x, 32); g.fillText(n, x, 43); } else g.fillText(lab + n, x, 38);
    });
    // row headers
    ROWS.forEach(([t, f], r) => {
      const y = top + r * ch + ch / 2 + 4; g.textAlign = 'right';
      g.fillStyle = palette.interfaces[t]; g.fillRect(4, top + r * ch + 3, 2, ch - 6);
      g.fillStyle = palette.ink;
      const pl = PROTO.find(p => p[0] === f)[1].split(' ')[0];
      g.fillText(narrow ? pl : IFACE.find(x => x[0] === t)[1].split('-')[0] + ' · ' + pl, left - 10, y);
    });
    ROWS.forEach(([t, f], r) => COLS.forEach(([res, k], c) => {
      const [hh, n] = PAIRS[k], i = cfgIndex[cfgId(f, t, n, hh, res)], v = m.cfgMeans[i];
      const x = left + c * cw + 1.5, y = top + r * ch + 1.5, cwi = cw - 3, chi = ch - 3;
      g.fillStyle = color(v); g.beginPath(); g.roundRect ? g.roundRect(x, y, cwi, chi, 4) : g.rect(x, y, cwi, chi); g.fill();
      // Black and white text have equal contrast around score 47 on this colour scale.
      if (cw > 34) { g.fillStyle = v >= 47 ? '#000' : '#fff'; g.textAlign = 'center'; g.fillText(v.toFixed(0), x + cwi / 2, y + chi / 2 + 4); }
      if (i === refI) { g.setLineDash([3, 3]); g.strokeStyle = '#ffb37a'; g.lineWidth = 1.5; g.strokeRect(x - .5, y - .5, cwi + 1, chi + 1); g.setLineDash([]); }
      if (i === cur) { g.strokeStyle = '#fff'; g.lineWidth = 2; g.shadowColor = '#7fe3ff'; g.shadowBlur = 14; g.strokeRect(x - 1, y - 1, cwi + 2, chi + 2); g.shadowBlur = 0; }
      if (hover && hover.r === r && hover.c === c && i !== cur) { g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1; g.strokeRect(x - .5, y - .5, cwi + 1, chi + 1); }
    }));
  }
  function hit(e) {
    const rect = map.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
    const c = Math.floor((x - geom.left) / geom.cw), r = Math.floor((y - geom.top) / geom.ch);
    if (c < 0 || r < 0 || c >= COLS.length || r >= ROWS.length) return null;
    const [t, f] = ROWS[r], [res, k] = COLS[c], [hh, n] = PAIRS[k];
    return { r, c, x, y, id: cfgId(f, t, n, hh, res) };
  }
  map.addEventListener('pointermove', e => {
    const h = hit(e); hover = h; drawMap();
    if (!h) { tip.style.opacity = 0; return; }
    const v = model().cfgMeans[cfgIndex[h.id]];
    tip.innerHTML = `${describe(h.id)}<br><b>${fmt(v)}</b> &nbsp; ${sgn(v - model().cfgMeans[cfgIndex[S.ref]])} vs ref`;
    tip.style.opacity = 1;
    const wrap = map.parentElement.getBoundingClientRect(), mr = map.getBoundingClientRect();
    const tx = Math.min(mr.left - wrap.left + h.x + 14, wrap.width - tip.offsetWidth - 10);
    tip.style.left = tx + 'px'; tip.style.top = (mr.top - wrap.top + h.y + 16) + 'px';
  });
  map.addEventListener('pointerleave', () => { hover = null; tip.style.opacity = 0; drawMap(); });
  map.addEventListener('click', e => { const h = hit(e); if (h) { setFromId(h.id); update(); } });
  window.addEventListener('resize', () => drawMap());

  /* all-model bars for the current harness */
  const barsEl = $('#models-bars');
  barsEl.innerHTML = D.models.map(m => `<div class="bar" data-id="${m.id}"><span>${m.label}</span><div class="track"><div class="fill"></div></div><span class="v"></span></div>`).join('');
  barsEl.querySelectorAll('.bar').forEach(b => b.addEventListener('click', () => selectModel(b.dataset.id)));
  function drawBars() {
    const i = cfgIndex[currentId()];
    const ranked = D.models.map(m => [m.id, m.cfgMeans[i]]).sort((a, b) => b[1] - a[1]);
    ranked.forEach(([id, v], k) => {
      const el = barsEl.querySelector(`[data-id="${id}"]`); el.style.order = k;
      el.querySelector('.fill').style.width = v + '%'; el.querySelector('.v').textContent = fmt(v);
      el.classList.toggle('on', id === S.model);
    });
    barsEl.style.display = 'flex'; barsEl.style.flexDirection = 'column';
  }

  update();
  window.addEventListener('themechange', () => {
    palette = readChartPalette();
    tbody.querySelectorAll('canvas.strip').forEach(drawStrip);
    drawMap();
  });

  /* ---------------- SFT ---------------- */
  const gainLabel = gain => gain > 0 && gain < 1 ? '&lt;1 pt' : (gain > 0 ? '+' : '') + Math.round(gain);
  // Bars show the gain itself on one shared 0 → max scale; before/after scores are printed beside each row.
  const sftGains = D.sft.components.flatMap(([, rows]) => rows.map(([, b, s]) => s - b));
  const sftMax = Math.max(1, Math.ceil(Math.max(...sftGains) / 5) * 5);
  $('#sftgrid').innerHTML = D.sft.components.map(([name, rows]) => `<div class="panel"><h3>${name}</h3>${rows.map(([l, b, s]) => `
    <div class="srow"><span class="n">${l}<small>${Math.round(b)} → ${Math.round(s)}</small></span>
      <div class="tr"><div class="g" style="width:${Math.max(0, s - b) / sftMax * 100}%"></div></div>
      <span class="d">${gainLabel(s - b)}</span></div>`).join('')}</div>`).join('');

  /* ---------------- misc ---------------- */
  $('#copybib').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#bibtex').textContent); $('#copybib').textContent = 'Copied'; }
    catch { $('#copybib').textContent = 'Select & copy'; }
    setTimeout(() => $('#copybib').textContent = 'Copy', 1600);
  });
  document.querySelectorAll('[data-pending]').forEach(a => { if (a.getAttribute('href') === '#') a.title = 'Link available soon'; });

  // Overview: one interface switch, played one way on a loop. Falls drop with a bounce, rises overshoot,
  // and a dashed ghost keeps the old height in view.
  (function interfaceSwap() {
    const box = $('#swap'), ex = D.harness_tax_example;
    const ids = { before: ex.alternative, after: ex.reference }; // primitive -> unified_schema
    const cols = ['k3', 'astra', 'qwen38'].map(id => {
      const m = D.models.find(x => x.id === id);
      const from = m.cfgMeans[cfgIndex[ids.before]], to = m.cfgMeans[cfgIndex[ids.after]], d = to - from;
      const dir = Math.abs(d) < 1 ? 'flat' : d > 0 ? 'up' : 'down';
      const el = document.createElement('div');
      el.className = 'swap-col ' + dir;
      el.innerHTML = `<div class="plot"><div class="ghost" style="height:${from}%"></div><div class="bar"></div>`
        + `<div class="tag"><span class="d numeric">${dir === 'flat' ? 'same' : (d > 0 ? '+' : '−') + Math.abs(d).toFixed(1)}</span><span class="v numeric"></span></div></div>`
        + `<div class="nm"><img src="assets/icons/${m.icon}.png" alt="">${m.label}</div>`;
      $('#swap-rows').appendChild(el);
      return { el, from, to, dir, bar: el.querySelector('.bar'), tag: el.querySelector('.tag'), v: el.querySelector('.v') };
    });
    const bounce = k => { // easeOutBounce
      const n = 7.5625, w = 2.75;
      if (k < 1 / w) return n * k * k;
      if (k < 2 / w) return n * (k -= 1.5 / w) * k + .75;
      if (k < 2.5 / w) return n * (k -= 2.25 / w) * k + .9375;
      return n * (k -= 2.625 / w) * k + .984375;
    };
    const overshoot = k => 1 + 2.7 * (k - 1) ** 3 + 1.7 * (k - 1) ** 2; // easeOutBack
    const put = (c, v) => { c.bar.style.height = v + '%'; c.tag.style.bottom = v + '%'; c.v.textContent = v.toFixed(1); };
    const settle = after => { box.dataset.s = after ? 'after' : 'before'; cols.forEach(c => put(c, after ? c.to : c.from)); };

    const HOLD = 900, DROP = 1000, SHOW = 2000, FADE = 350; // ms; one loop is about 4.3 s
    let raf = 0, timers = [];
    const later = (fn, ms) => timers.push(setTimeout(fn, ms));
    function drop() {
      const t0 = performance.now(), dur = DROP;
      box.dataset.s = 'moving';
      (function step(now) {
        const k = Math.min(1, (now - t0) / dur);
        cols.forEach(c => put(c, c.from + (c.to - c.from) * (c.dir === 'down' ? bounce(k) : overshoot(k))));
        if (k < 1) raf = requestAnimationFrame(step); else settle(true);
      })(t0);
    }
    function cycle() {
      box.classList.remove('fade'); settle(false);
      later(drop, HOLD);
      later(() => box.classList.add('fade'), HOLD + DROP + SHOW);
      later(cycle, HOLD + DROP + SHOW + FADE);
    }
    function stop() { cancelAnimationFrame(raf); timers.forEach(clearTimeout); timers = []; }

    settle(reducedMotion.matches);
    // Run only while visible; each start replays from the top.
    let visible = false, running = false;
    const sync = () => {
      const run = visible && !document.hidden && !reducedMotion.matches;
      if (run && !running) { running = true; cycle(); }
      if (!run && running) { running = false; stop(); box.classList.remove('fade'); settle(!reducedMotion.matches ? false : true); }
    };
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; sync(); }, { threshold: .4 }).observe(box);
    document.addEventListener('visibilitychange', sync);
  })();

  // Count-up for hero stats.
  document.querySelectorAll('[data-count]').forEach(el => {
    const to = +el.dataset.count; el.dataset.v = 0; tween(el, to, v => Math.round(v).toLocaleString('en-US'));
  });

  // Reveal section content as it comes into view.
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: .08 });
  document.querySelectorAll('.section > *').forEach(el => { el.classList.add('reveal'); io.observe(el); });
})();
