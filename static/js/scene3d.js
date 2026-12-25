
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const D = window.PAGE_DATA || {};
const VER = encodeURIComponent(D.version || '1');
const REG = window.PAGE_SCENE3D || {};

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
async function gunzip(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}
const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) { const c = i / 255; LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }

export function decodeBg(b, n, lo, step) {
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  for (let k = 0; k < 3; k++) {
    let acc = 0; const o = k * n, hi = 3 * n + k * n;
    for (let i = 0; i < n; i++) {
      const z = b[o + i] | (b[hi + i] << 8);
      acc = (acc + ((z >>> 1) ^ -(z & 1))) & 65535;
      pos[i * 3 + k] = lo[k] + acc * step;
    }
    let c = 0; const co = 6 * n + k * n;
    for (let i = 0; i < n; i++) { c = (c + b[co + i]) & 255; col[i * 3 + k] = LIN[c]; }
  }
  return { pos, col };
}
export function makePoints(bg, size) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(bg.pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(bg.col, 3));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({ size, sizeAttenuation: true, vertexColors: true }));
  pts.frustumCulled = false;
  return pts;
}

const bgCache = new Map();
export function loadBg(name) {
  if (bgCache.has(name)) return bgCache.get(name);
  const base = `static/mesh3d/${name}/`;
  const p = (async () => {
    const meta = await (await fetch(base + 'bg.json?v=' + VER)).json();
    const bg = decodeBg(await gunzip(base + 'bg.bin.gz?v=' + VER), meta.points, meta.bg_lo, meta.bg_step);
    return { meta, bg };
  })();
  bgCache.set(name, p); p.catch(() => bgCache.delete(name));
  return p;
}

const cache = new Map();
function loadScene(name) {
  const key = name;
  if (cache.has(key)) return cache.get(key);
  const base = `static/scene3d/${name}/`;
  const p = (async () => {
    const meta = await (await fetch(base + 'meta.json?v=' + VER)).json();
    const [mb, anim, ...bgb] = await Promise.all(['mesh.bin.gz', 'anim.bin.gz'].concat(meta.bg.map((b) => b.file)).map((f) => gunzip(base + f + '?v=' + VER)));
    const F = meta.faces, N = meta.verts, T = meta.frames;
    const buf = mb.buffer.slice(mb.byteOffset, mb.byteOffset + mb.byteLength);
    const index = new Uint32Array(buf, 0, F * 3), c8 = new Uint8Array(buf, F * 12, N * 3);
    const col = new Float32Array(N * 3);
    for (let i = 0; i < N * 3; i++) col[i] = LIN[c8[i]];
    const M = T * 3 * N, q = new Int32Array(M);
    for (let j = 0; j < M; j++) { const z = anim[j] | (anim[M + j] << 8); q[j] = (z >>> 1) ^ -(z & 1); }
    for (let r = 0; r < T * 3; r++) { const s = r * N; for (let i = 1; i < N; i++) q[s + i] += q[s + i - 1]; }
    const S = 3 * N;
    for (let t = 1; t < T; t++) {
      const a = t * S, b = a - S, c = b - S;
      if (t === 1) for (let j = 0; j < S; j++) q[a + j] += q[b + j];
      else for (let j = 0; j < S; j++) q[a + j] += 2 * q[b + j] - q[c + j];
    }
    const pos = new Float32Array(M), lo = meta.lo, st = meta.step;
    for (let t = 0; t < T; t++) for (let k = 0; k < 3; k++) {
      const s0 = (t * 3 + k) * N, d0 = t * S;
      for (let i = 0; i < N; i++) pos[d0 + i * 3 + k] = lo[k] + q[s0 + i] * st;
    }
    return { name, meta, index, col, pos, bg: meta.bg.map((b, i) => ({ size: b.size, fit: b.fit, data: decodeBg(bgb[i], b.points, b.lo, b.step) })) };
  })();
  cache.set(key, p); p.catch(() => cache.delete(key));
  return p;
}

class SceneViewer {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(0xffffff, 1);
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1000);
    this.scene.add(this.camera);
    this.scene.add(new THREE.HemisphereLight(0xffffff, new THREE.Color('#c0c8d0'), 1.7));
    const key = new THREE.DirectionalLight(0xffffff, 1.5); key.position.set(-1.2, 2.2, 2.4); this.camera.add(key);
    key.target.position.set(0, 0, -1); this.camera.add(key.target);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, rotateSpeed: 0.7, zoomSpeed: 0.7 });
    this.controls.addEventListener('start', () => { this.touched = true; this.onInteract && this.onInteract(); });
    this.sc = null; this.frame = -1; this.visible = false; this.follow = false; this.showBg = true; this.touched = false;
    new ResizeObserver(() => this.resize()).observe(host);
    const loop = () => { requestAnimationFrame(loop); if (this.visible && this.sc) this.tick(); };
    requestAnimationFrame(loop);
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    if (this.sc && this.follow) {
      const ty = Math.tan(THREE.MathUtils.degToRad(this.sc.meta.fov_y) / 2), tx = ty * this.sc.meta.aspect;
      this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.max(ty, tx / this.camera.aspect)));
    } else this.camera.fov = OVERVIEW_FOV;
    this.camera.updateProjectionMatrix();

    const k = 1.5 / Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2);
    if (this.pts) this.pts.children.forEach((p) => { p.material.size = p.userData.size * k; });
  }
  camAt(t) {
    const c = this.sc.meta.cams[t], m = new THREE.Matrix4();
    m.set(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], 0, 0, 0, 1);
    return m;
  }
  setScene(sc) {
    if (this.mesh) {
      this.scene.remove(this.mesh, this.pts); this.mesh.geometry.dispose(); this.mesh.material.dispose();
      this.pts.children.forEach((p) => { p.geometry.dispose(); p.material.dispose(); });
    }
    this.sc = sc; this.frame = -1;
    const N = sc.meta.verts, g = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.posAttr);
    g.setAttribute('color', new THREE.BufferAttribute(sc.col, 3));
    g.setIndex(new THREE.BufferAttribute(sc.index, 1));
    this.mesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    this.mesh.frustumCulled = false;
    this.pts = new THREE.Group();
    sc.bg.forEach((b) => { const p = makePoints(b.data, b.size); p.userData.size = b.size; this.pts.add(p); });
    this.pts.visible = this.showBg;
    this.scene.add(this.pts, this.mesh);

    const m0 = this.camAt(0), p0 = new THREE.Vector3().setFromMatrixPosition(m0);
    const x = new THREE.Vector3(), y = new THREE.Vector3(), z = new THREE.Vector3(); m0.extractBasis(x, y, z);
    const fwd = z.clone().negate(), ctr = new THREE.Vector3().fromArray(sc.meta.center);
    const depth = Math.max(1e-3, ctr.clone().sub(p0).dot(fwd));
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const mp = sc.pos.subarray(0, N * 3);
    for (let i = 0; i < mp.length; i++) { const k = i % 3; if (mp[i] < lo[k]) lo[k] = mp[i]; if (mp[i] > hi[k]) hi[k] = mp[i]; }
    for (let k = 0; k < 3; k++) {
      const v = [];
      sc.bg.filter((b) => b.fit !== false).forEach((b) => { const a = b.data.pos; for (let i = k; i < a.length; i += 3 * 23) v.push(a[i]); });
      if (v.length < 50) continue;
      v.sort((a, b) => a - b);
      lo[k] = Math.min(lo[k], v[Math.floor(v.length * 0.06)]); hi[k] = Math.max(hi[k], v[Math.floor(v.length * 0.94)]);
    }
    const c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    const r = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const back = p0.clone().sub(c); back.addScaledVector(y, -back.dot(y)); if (back.lengthSq() < 1e-9) back.copy(z); back.normalize();
    const dir = back.applyAxisAngle(y, THREE.MathUtils.degToRad(38)).multiplyScalar(Math.cos(THREE.MathUtils.degToRad(26)))
      .addScaledVector(y, Math.sin(THREE.MathUtils.degToRad(26)));
    const dist = 0.82 * r / Math.sin(THREE.MathUtils.degToRad(OVERVIEW_FOV) / 2);
    this.home = { p: c.clone().addScaledVector(dir, dist), up: y.clone(), target: c, depth };
    this.camera.near = Math.min(depth, dist) * 0.01; this.camera.far = Math.max(depth, dist) * 400;
    this.controls.minDistance = Math.min(depth, dist) * 0.1; this.controls.maxDistance = dist * 5;

    if (this.gizmo) { this.scene.remove(this.gizmo); this.gizmo.geometry.dispose(); this.gizmo.material.dispose(); }
    const gs = Math.min(depth, r) * 0.16, ty = Math.tan(THREE.MathUtils.degToRad(sc.meta.fov_y) / 2) * gs, tx = ty * sc.meta.aspect;
    const C = [[-tx, -ty, -gs], [tx, -ty, -gs], [tx, ty, -gs], [-tx, ty, -gs]], L = [];
    for (let i = 0; i < 4; i++) { L.push(0, 0, 0, ...C[i], ...C[i], ...C[(i + 1) % 4]); }
    const gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(L), 3));
    this.gizmo = new THREE.LineSegments(gg, new THREE.LineBasicMaterial({ color: 0xc4442a }));
    this.gizmo.matrixAutoUpdate = false; this.gizmo.frustumCulled = false; this.scene.add(this.gizmo);
    this.reset();
    this.resize();
    this.showFrame(0);
  }
  reset() {
    if (!this.sc) return;
    this.touched = false;
    this.camera.up.copy(this.home.up);
    this.camera.position.copy(this.home.p); this.controls.target.copy(this.home.target);
    this.controls.update();
  }
  setBg(on) { this.showBg = on; if (this.pts) this.pts.visible = on; }
  setFollow(on) { this.follow = on; this.controls.enabled = !on; if (!on) this.reset(); this.resize(); }
  showFrame(t) {
    const sc = this.sc; if (!sc) return;
    t = Math.max(0, Math.min(sc.meta.frames - 1, t | 0));
    if (t === this.frame) return;
    this.frame = t;
    const n = sc.meta.verts * 3;
    this.posAttr.array.set(sc.pos.subarray(t * n, (t + 1) * n)); this.posAttr.needsUpdate = true;
    this.mesh.geometry.computeVertexNormals();
  }
  tick() {
    if (this.clock) this.showFrame(this.clock());
    const mc = this.camAt(this.frame < 0 ? 0 : this.frame);
    this.gizmo.visible = !this.follow; this.gizmo.matrix.copy(mc);
    if (this.follow) { this.camera.position.setFromMatrixPosition(mc); this.camera.quaternion.setFromRotationMatrix(mc); }
    else this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

const OVERVIEW_FOV = 36;

function buildPane(root) {
  const stage = el('div', 'app3-stage pg-scene-stage');
  const side = el('div', 'app3-side is-video');
  const vidWrap = el('figure', 'app3-video'), video = el('video');
  video.muted = true; video.loop = true; video.playsInline = true; video.setAttribute('muted', ''); video.setAttribute('playsinline', ''); video.preload = 'auto';
  vidWrap.append(video, el('figcaption', null, 'Input video'));
  side.appendChild(vidWrap);
  const view = el('div', 'app3-view');
  const canvasHost = el('div', 'app3-canvas');
  const tag = el('span', 'app3-ours', 'Ours · 4D mesh in the reconstructed scene');
  const toggles = el('div', 'app3-toggles');
  const seg = el('div', 'app3-seg'); seg.setAttribute('role', 'group'); seg.setAttribute('aria-label', 'Background');
  const bgOn = el('button', null, 'With background'), bgOff = el('button', null, 'Mesh only');
  [bgOn, bgOff].forEach((b) => { b.type = 'button'; }); seg.append(bgOn, bgOff);
  const followBtn = el('button', 'app3-spin'); followBtn.type = 'button'; followBtn.title = 'Follow the input camera';
  followBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="7" width="12" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M15.5 10.5 20.5 8v8l-5-2.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg><span>Input camera</span>';
  const resetBtn = el('button', 'app3-spin app3-reset'); resetBtn.type = 'button'; resetBtn.title = 'Reset view';
  resetBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M4.5 4.5v4h4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span>Reset</span>';
  toggles.append(seg, followBtn, resetBtn);
  const hint = el('div', 'app3-hint', 'Drag to rotate · scroll to zoom');
  const status = el('div', 'app3-status');
  const bar = el('div', 'app3-bar');
  const playBtn = el('button', 'app3-play'); playBtn.type = 'button';
  const range = el('input', 'app3-range'); range.type = 'range'; range.min = 0; range.max = 1; range.step = 1; range.value = 0; range.setAttribute('aria-label', 'Frame');
  const clockTxt = el('span', 'app3-clock', '');
  bar.append(playBtn, range, clockTxt);
  view.append(canvasHost, tag, toggles, hint, status, bar);
  stage.append(side, view);
  const note = el('p', 'pg-scene-note', 'Background: static pixels of all frames, lifted to 3D with the depth and camera estimated by Pi3X. Moving objects and hands are left out, so they leave holes.');
  root.append(stage, note);

  let viewer = null, name = null, token = 0, playing = true, scrubbing = false, shown = false, meta = null;
  const fps = () => (meta ? meta.fps : 24), frames = () => (meta ? meta.frames : 1);
  const frameOf = () => Math.min(frames() - 1, Math.floor(video.currentTime * fps() + 1e-3));
  function setPlaying(p) {
    playing = p;
    playBtn.innerHTML = p ? '<svg viewBox="0 0 24 24"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>'
      : '<svg viewBox="0 0 24 24"><path d="M7 5v14l12-7z"/></svg>';
    playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
    if (p && shown) video.play().catch(() => {}); else video.pause();
  }
  playBtn.onclick = () => setPlaying(!playing);
  range.oninput = () => { scrubbing = true; video.pause(); video.currentTime = (+range.value + 0.5) / fps(); };
  range.onchange = () => { scrubbing = false; if (playing && shown) video.play().catch(() => {}); };
  function setBg(on) { bgOn.setAttribute('aria-pressed', on ? 'true' : 'false'); bgOff.setAttribute('aria-pressed', on ? 'false' : 'true'); viewer && viewer.setBg(on); }
  bgOn.onclick = () => setBg(true); bgOff.onclick = () => setBg(false);
  followBtn.setAttribute('aria-pressed', 'false');
  followBtn.onclick = () => { const on = followBtn.getAttribute('aria-pressed') !== 'true'; followBtn.setAttribute('aria-pressed', on ? 'true' : 'false'); viewer && viewer.setFollow(on); };
  resetBtn.onclick = () => { if (followBtn.getAttribute('aria-pressed') === 'true') followBtn.onclick(); else viewer && viewer.reset(); };

  async function load() {
    const my = ++token;
    status.textContent = 'Loading 3D…'; status.hidden = false; view.classList.add('is-loading');
    try {
      const sc = await loadScene(name);
      if (my !== token) return;
      if (!viewer) {
        viewer = new SceneViewer(canvasHost);
        viewer.clock = () => (scrubbing ? +range.value : frameOf());
        viewer.onInteract = () => hint.classList.add('is-gone');
      }
      meta = sc.meta;
      viewer.visible = shown;
      viewer.setScene(sc); viewer.setBg(bgOff.getAttribute('aria-pressed') !== 'true');
      followBtn.setAttribute('aria-pressed', sc.meta.overview === false ? 'true' : 'false');
      viewer.setFollow(followBtn.getAttribute('aria-pressed') === 'true');
      range.max = meta.frames - 1;
      status.hidden = true; view.classList.remove('is-loading');
      setPlaying(playing);

      const Q = new URLSearchParams(location.search);
      if (Q.get('bg') === '0') setBg(false);
      if (Q.get('still')) viewer.touched = true;
      if (Q.get('f') != null) { setPlaying(false); scrubbing = true; range.value = Math.min(meta.frames - 1, +Q.get('f')); }
    } catch (e) {
      if (my !== token) return;
      status.textContent = 'Could not load the 3D scene (' + (window.DecompressionStream ? e.message : 'browser too old') + ').';
    }
  }
  const upd = () => {
    if (shown && meta) { const f = scrubbing ? +range.value : frameOf(); if (!scrubbing) range.value = f; clockTxt.textContent = (f + 1) + ' / ' + frames(); }
    requestAnimationFrame(upd);
  };
  requestAnimationFrame(upd);
  setBg(true); setPlaying(true);

  return {
    has: (n) => !!REG[n],
    show(n) {
      shown = true; if (viewer) viewer.visible = true;
      if (n === name) { if (playing) video.play().catch(() => {}); return; }
      name = n;
      video.src = REG[n].video + '?v=' + VER; video.pause();
      meta = null; load();
    },
    hide() { shown = false; video.pause(); if (viewer) viewer.visible = false; },
  };
}

const root = document.getElementById('real-scene');
if (root) {
  root.replaceChildren();
  const pane = buildPane(root);
  window.PAGE_SCENE_PANE = pane;
  document.dispatchEvent(new CustomEvent('scene3d-ready'));
}
