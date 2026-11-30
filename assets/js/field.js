// Background field: 126 harness nodes (9 interface×protocol rows × 14 history/resolution columns)
// floating in a slowly rotating volume of dust. Plain WebGL1, no dependencies.
(function () {
  const canvas = document.getElementById('field');
  const gl = canvas.getContext('webgl', { antialias: true, premultipliedAlpha: false });
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!gl) { canvas.style.display = 'none'; return; }

  const vs = `
    attribute vec3 p; attribute float s; attribute vec3 c;
    uniform mat4 m; uniform float t, dpr, fade;
    varying vec3 vc; varying float va;
    void main(){
      vec3 q = p;
      q.y += 0.03*sin(t*0.6 + p.x*3.0 + p.z*2.0);
      vec4 w = m*vec4(q,1.0);
      gl_Position = w;
      float depth = clamp(1.6/w.w, 0.2, 3.0);
      gl_PointSize = s*dpr*depth;
      vc = c; va = fade*clamp(1.3 - w.w*0.22, 0.12, 1.0);
    }`;
  const fs = `
    precision mediump float; varying vec3 vc; varying float va;
    void main(){
      vec2 d = gl_PointCoord - 0.5; float r = length(d);
      float a = smoothstep(0.5, 0.0, r); a = a*a*0.85 + smoothstep(0.12,0.0,r)*0.6;
      gl_FragColor = vec4(vc, a*va);
    }`;
  const lvs = `
    attribute vec3 p; uniform mat4 m; uniform float t, fade; varying float va;
    void main(){ vec3 q=p; q.y += 0.03*sin(t*0.6 + p.x*3.0 + p.z*2.0);
      vec4 w=m*vec4(q,1.0); gl_Position=w; va=fade*clamp(1.2-w.w*0.25,0.05,1.0)*0.16; }`;
  const lfs = `precision mediump float; varying float va; void main(){ gl_FragColor=vec4(0.5,0.85,1.0,va); }`;

  function prog(a, b) {
    const p = gl.createProgram();
    [[gl.VERTEX_SHADER, a], [gl.FRAGMENT_SHADER, b]].forEach(([k, src]) => {
      const sh = gl.createShader(k); gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(p, sh);
    });
    gl.linkProgram(p); return p;
  }
  const P = prog(vs, fs), L = prog(lvs, lfs);

  // Interface colours shared with the page: unified, code, primitive.
  const IFACE = [[0.94, 0.63, 0.29], [0.66, 0.55, 0.88], [0.25, 0.71, 0.79]];
  const pts = [], sizes = [], cols = [];
  const ROWS = 9, COLS = 14, node = (r, c) => [(c - (COLS - 1) / 2) * 0.16, (r - (ROWS - 1) / 2) * 0.16, 0];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    pts.push(...node(r, c)); sizes.push(7 + Math.random() * 3); cols.push(...IFACE[Math.floor(r / 3)]);
  }
  const N_DUST = reduce ? 500 : 1600;
  for (let i = 0; i < N_DUST; i++) {
    const R = 1.2 + Math.random() * 3.2, th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
    pts.push(R * Math.sin(ph) * Math.cos(th), R * Math.cos(ph) * 0.6, R * Math.sin(ph) * Math.sin(th));
    sizes.push(1.2 + Math.random() * 2.6);
    const k = Math.random(); cols.push(0.55 + 0.3 * k, 0.75 + 0.15 * k, 1.0);
  }
  const lines = [];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    if (c + 1 < COLS) lines.push(...node(r, c), ...node(r, c + 1));
    if (r + 1 < ROWS) lines.push(...node(r, c), ...node(r + 1, c));
  }
  function buf(data) { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW); return b; }
  const bP = buf(pts), bS = buf(sizes), bC = buf(cols), bL = buf(lines);
  function attr(p, name, b, n) { const loc = gl.getAttribLocation(p, name); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0); }

  let W = 0, H = 0, dpr = 1;
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W * dpr; canvas.height = H * dpr; gl.viewport(0, 0, canvas.width, canvas.height);
  }
  window.addEventListener('resize', resize); resize();
  let mx = 0, my = 0, tx = 0, ty = 0;
  window.addEventListener('pointermove', e => { tx = e.clientX / W - 0.5; ty = e.clientY / H - 0.5; });

  function mul(a, b) { const o = new Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }
  function persp(f, asp, n, fa) { const t = 1 / Math.tan(f / 2); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]; }
  function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]; }
  function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]; }
  function trans(x, y, z) { return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]; }

  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  const t0 = performance.now();
  function frame(now) {
    const t = reduce ? 0 : (now - t0) / 1000;
    mx += (tx - mx) * 0.04; my += (ty - my) * 0.04;
    // Fade the lattice as the hero scrolls away, keep a faint dust layer for the rest of the page.
    const fade = Math.max(0.28, 1 - window.scrollY / (H * 0.9));
    const asp = W / Math.max(H, 1);
    const model = mul(trans(0, -0.05, -3.4), mul(rotX(-0.35 + my * 0.25), rotY(t * 0.05 - 0.5 + mx * 0.5)));
    const m = mul(persp(0.9, asp, 0.1, 50), model);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(L); attr(L, 'p', bL, 3);
    gl.uniformMatrix4fv(gl.getUniformLocation(L, 'm'), false, m);
    gl.uniform1f(gl.getUniformLocation(L, 't'), t); gl.uniform1f(gl.getUniformLocation(L, 'fade'), fade);
    gl.drawArrays(gl.LINES, 0, lines.length / 3);

    gl.useProgram(P); attr(P, 'p', bP, 3); attr(P, 's', bS, 1); attr(P, 'c', bC, 3);
    gl.uniformMatrix4fv(gl.getUniformLocation(P, 'm'), false, m);
    gl.uniform1f(gl.getUniformLocation(P, 't'), t); gl.uniform1f(gl.getUniformLocation(P, 'dpr'), dpr);
    gl.uniform1f(gl.getUniformLocation(P, 'fade'), fade);
    gl.drawArrays(gl.POINTS, 0, pts.length / 3);
    if (!reduce) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
