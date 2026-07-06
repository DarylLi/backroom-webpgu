import * as THREE from "three/webgpu";
import { PointerLockControls } from "three/addons/controls/PointerLockControls.js";
import {
  abs,
  clamp,
  cos,
  float,
  floor,
  fract,
  length,
  max,
  mix,
  pass,
  pow,
  sin,
  step,
  smoothstep,
  time,
  vec2,
  vec3,
  vec4,
  positionWorld,
  viewportUV,
} from "three/tsl";

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fract1(x) {
  return x - Math.floor(x);
}

function hash2(x, y) {
  return fract1(Math.sin(x * 127.1 + y * 311.7) * 43758.5453123);
}

function makeWallpaperTexture(size = 1024) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(size, size);
  const d = img.data;

  const rx = 12;
  const ry = 6;

  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size;
      const px = u * rx;
      const py = v * ry;

      const bR = 0.7;
      const bG = 0.7;
      const bB = 0.4;

      const w = Math.abs(fract1(px) - 0.5);
      const cond1 = fract1(w + 0.7) < 0.05;
      const cond2 = fract1(px + 0.1) < 0.2 && fract1(py) < 0.7;

      const inner = fract1(
        0.5 * py + 1.0 * fract1(0.5 * Math.floor(px)) + 0.8 * w,
      );
      const t = Math.min(Math.abs(Math.abs(inner - 0.1) - 0.1), 0.1);
      const cond3 = fract1(w + 0.7) > 0.2 && t < 0.06;

      let r = bR;
      let g = bG;
      let b = bB;

      if (cond1 || cond2 || cond3) {
        r -= 0.1;
        g -= 0.1;
        b -= 0.1;
      }

      const n = hash2(x, y);
      const dirt = 0.94 + 0.06 * n;
      const vgr = 0.985 + 0.015 * Math.sin((u * 2.0 + v * 0.7) * Math.PI * 2);

      r = Math.min(1, Math.max(0, r * dirt * vgr));
      g = Math.min(1, Math.max(0, g * dirt * vgr));
      b = Math.min(1, Math.max(0, b * dirt * vgr));

      const i = (y * size + x) * 4;
      d[i + 0] = (r * 255) | 0;
      d[i + 1] = (g * 255) | 0;
      d[i + 2] = (b * 255) | 0;
      d[i + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 16;
  return tex;
}

function makeCeilingTextures(size = 1024) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  const emCanvas = document.createElement("canvas");
  emCanvas.width = size;
  emCanvas.height = size;
  const emCtx = emCanvas.getContext("2d");

  const img = ctx.createImageData(size, size);
  const emImg = emCtx.createImageData(size, size);
  const d = img.data;
  const e = emImg.data;

  const tiles = 8;
  const lineW = 0.03;

  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size;

      const tx = fract1(u * tiles);
      const ty = fract1(v * tiles);

      const grid = tx < lineW || tx > 1 - lineW || ty < lineW || ty > 1 - lineW;

      let r = 0.45;
      let g = 0.4;
      let b = 0.2;

      if (!grid) {
        r -= 0.08;
        g -= 0.08;
        b -= 0.08;
      }

      const n = hash2(x * 0.75, y * 0.75);
      const dirt = 0.94 + 0.06 * n;
      r = Math.min(1, Math.max(0, r * dirt));
      g = Math.min(1, Math.max(0, g * dirt));
      b = Math.min(1, Math.max(0, b * dirt));

      const i = (y * size + x) * 4;
      d[i + 0] = (r * 255) | 0;
      d[i + 1] = (g * 255) | 0;
      d[i + 2] = (b * 255) | 0;
      d[i + 3] = 255;

      e[i + 0] = 0;
      e[i + 1] = 0;
      e[i + 2] = 0;
      e[i + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  emCtx.putImageData(emImg, 0, 0);

  const diffuse = new THREE.CanvasTexture(canvas);
  diffuse.wrapS = THREE.RepeatWrapping;
  diffuse.wrapT = THREE.RepeatWrapping;
  diffuse.generateMipmaps = true;
  diffuse.minFilter = THREE.LinearMipmapLinearFilter;
  diffuse.magFilter = THREE.LinearFilter;
  diffuse.colorSpace = THREE.SRGBColorSpace;
  diffuse.anisotropy = 16;

  const emissive = new THREE.CanvasTexture(emCanvas);
  emissive.wrapS = THREE.ClampToEdgeWrapping;
  emissive.wrapT = THREE.ClampToEdgeWrapping;
  emissive.generateMipmaps = true;
  emissive.minFilter = THREE.LinearMipmapLinearFilter;
  emissive.magFilter = THREE.LinearFilter;
  emissive.colorSpace = THREE.SRGBColorSpace;
  emissive.anisotropy = 16;

  return { diffuse, emissive };
}

function makeCarpetTexture(size = 512) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const rng = mulberry32(0x1234567);

  ctx.fillStyle = "#5d4d24";
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 220000; i++) {
    const x = (rng() * size) | 0;
    const y = (rng() * size) | 0;
    const v = rng();
    const a = 0.03 + 0.09 * v;
    const c = v < 0.5 ? 20 : 240;
    ctx.fillStyle = `rgba(${c},${c * 0.9},${c * 0.5},${a})`;
    ctx.fillRect(x, y, 1, 1);
  }

  ctx.globalAlpha = 0.12;
  ctx.fillStyle = "#2a210e";
  for (let y = 0; y < size; y += 6) {
    ctx.fillRect(0, y, size, 1);
  }
  ctx.globalAlpha = 1;

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function shake(t) {
  const x = 0.05 * 3 * Math.sin(0.5 * t * 3 + Math.cos(0.2 * t));
  const y =
    0.05 * 3 * Math.sin(0.5 * t * 3 + Math.cos(0.2 * t)) + 0.1 * Math.sin(t);
  const z = 0.05 * 2 * Math.sin(0.5 * t * 2 + Math.cos(0.2 * t));
  return new THREE.Vector3(x, y, z);
}

const hud = document.getElementById("hud");
const blocker = document.getElementById("blocker");
const startButton = document.getElementById("start");
if (!("gpu" in navigator)) {
  hud.textContent = "WebGPU not available in this browser.";
  startButton.disabled = true;
  startButton.style.opacity = "0.5";
  startButton.style.cursor = "not-allowed";
  throw new Error("WebGPU not available");
}

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x050504);
scene.fog = new THREE.FogExp2(0x9e9452, 0.03);

const camera = new THREE.PerspectiveCamera(
  70,
  window.innerWidth / window.innerHeight,
  0.05,
  120,
);
camera.position.set(0, 1.7, 6);

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);
await renderer.init();

const controls = new PointerLockControls(camera, renderer.domElement);
controls.unlock();
startButton.addEventListener("click", () => {
  controls.lock();
});

controls.addEventListener("lock", () => {
  blocker.style.display = "none";
});

controls.addEventListener("unlock", () => {
  blocker.style.display = "grid";
});

const wallpaperTex = makeWallpaperTexture(1024);
wallpaperTex.repeat.set(18, 6);

const carpetTex = makeCarpetTexture(512);

const wallMat = new THREE.MeshStandardMaterial({
  map: wallpaperTex,
  roughness: 0.95,
  metalness: 0,
});

const invisibleMat = new THREE.MeshBasicMaterial({ visible: false });
const wallBoxMaterials = [
  wallMat,
  wallMat,
  invisibleMat,
  invisibleMat,
  wallMat,
  wallMat,
];

const floorMat = new THREE.MeshStandardMaterial({
  map: carpetTex,
  roughness: 1,
  metalness: 0,
});
const ceilingPanelMat = new THREE.MeshStandardNodeMaterial();

const roomH = 6;
const worldW = 40;
const worldD = 100;
const worldFrontZ = 12;
const worldBackZ = worldFrontZ - worldD;
const worldCenterZ = (worldFrontZ + worldBackZ) * 0.5;
const wallThickness = 0.22;
const playerRadius = 0.38;
const fixtureSpacing = 8;

wallMat.side = THREE.DoubleSide;
wallMat.needsUpdate = true;

carpetTex.repeat.set(worldW * 0.6, worldD * 0.6);

{
  const p = vec2(positionWorld.x, positionWorld.z);
  const px = p.x.mul(0.1).add(2.3);
  const py = p.y.mul(0.25).add(1.5);
  const ps = vec2(px, py);

  const inX = float(1.0).sub(step(0.475, abs(ps.x.sub(0.525))));
  const bandY = step(0.1, fract(ps.y.mul(2.0)));
  const inY = float(1.0).sub(step(0.2, fract(ps.y.mul(0.4))));
  const isLight = inX.mul(bandY).mul(inY);

  const base = vec3(0.45, 0.4, 0.2);
  const dark = base.sub(0.1);
  const gridX = float(1.0).sub(step(0.05, fract(ps.x)));
  const gridY = float(1.0).sub(step(0.1, fract(ps.y.mul(2.0))));
  const grid = max(gridX, gridY);
  const nonLight = mix(dark, base, grid);

  ceilingPanelMat.colorNode = mix(nonLight, vec3(1.0), isLight);
  ceilingPanelMat.emissiveNode = vec3(1.0).mul(isLight).mul(4.2);
  ceilingPanelMat.roughness = 0.85;
  ceilingPanelMat.metalness = 0.0;
}

const floorPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(worldW, worldD),
  floorMat,
);
floorPlane.rotation.x = -Math.PI / 2;
floorPlane.position.set(0, 0, worldCenterZ);
scene.add(floorPlane);

const ceilingPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(worldW, worldD),
  ceilingPanelMat,
);
ceilingPlane.rotation.x = Math.PI / 2;
ceilingPlane.position.set(0, roomH, worldCenterZ);
scene.add(ceilingPlane);

const wallAABBs = [];

function addWallBox(cx, cz, w, d, material = wallMat) {
  const mat = material === wallMat ? wallBoxMaterials : material;
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, roomH, d), mat);
  mesh.position.set(cx, roomH / 2, cz);
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  scene.add(mesh);

  wallAABBs.push({
    minX: cx - w / 2,
    maxX: cx + w / 2,
    minZ: cz - d / 2,
    maxZ: cz + d / 2,
  });

  return mesh;
}

addWallBox(
  -worldW / 2 + wallThickness / 2,
  worldCenterZ,
  wallThickness,
  worldD,
);
addWallBox(worldW / 2 - wallThickness / 2, worldCenterZ, wallThickness, worldD);

addWallBox(0, worldFrontZ - wallThickness / 2, worldW, wallThickness);
addWallBox(0, worldBackZ + wallThickness / 2, worldW, wallThickness);

const rngLayout = mulberry32(0x0bacc00f);
const wallCount = 34;

for (let i = 0; i < wallCount; i++) {
  const axis = rngLayout() < 0.5 ? "x" : "z";
  const len = 5 + rngLayout() * 16;
  const w = axis === "x" ? len : wallThickness;
  const d = axis === "z" ? len : wallThickness;
  const cx = (rngLayout() - 0.5) * (worldW - 6);
  const cz = worldBackZ + 6 + rngLayout() * (worldD - 12);

  if (Math.abs(cx) < 2.5 && Math.abs(cz - (worldFrontZ - 6)) < 6) continue;
  addWallBox(cx, cz, w, d);
}

const ambient = new THREE.AmbientLight(0xfff2b8, 0.22);
scene.add(ambient);

const ceilingLights = [];
const ceilingFixtures = [];
const ceilingLightPhase = [];

let fixtureIndex = 0;
for (
  let z = worldFrontZ - fixtureSpacing * 0.5;
  z > worldBackZ + fixtureSpacing * 0.5;
  z -= fixtureSpacing
) {
  const light = new THREE.PointLight(0xfff7c9, 1.0, 22, 2);
  light.position.set(0, roomH - 0.55, z);
  light.power = 320;
  scene.add(light);

  const fixture = new THREE.Mesh(
    new THREE.PlaneGeometry(3.2, 0.8),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: new THREE.Color(0xffffff),
      emissiveIntensity: 4.5,
      roughness: 0.25,
      metalness: 0,
    }),
  );
  fixture.position.set(0, roomH - 0.08, z);
  fixture.rotation.x = Math.PI / 2;
  scene.add(fixture);

  ceilingLights.push(light);
  ceilingFixtures.push(fixture);
  ceilingLightPhase.push(fixtureIndex * 1.73 + 0.25);
  fixtureIndex++;
}

const keyState = new Map();
window.addEventListener("keydown", (e) => keyState.set(e.code, true));
window.addEventListener("keyup", (e) => keyState.set(e.code, false));

let velocity = new THREE.Vector3();
const moveDir = new THREE.Vector3();
const tmpVec = new THREE.Vector3();
const shakeOffset = new THREE.Vector3();

const renderPipeline = new THREE.RenderPipeline(renderer);
const scenePass = pass(scene, camera);
const sceneColor = scenePass.getTextureNode("output");

const scanH = float(720);
const roundness = float(1.2);
const chromaAmount = float(0.8);
const chromaDist = float(0.0018);
const ghostAmount = float(0.18);
const ghostDist = float(0.013);
const borderSharpness = float(0.02);
const vignetting = float(2.0);
const noiseAmount = float(0.06);
const hNoiseAmount = float(0.02);

const rnd1 = (x) => fract(sin(x.mul(37549.54368976)).add(sin(x.mul(375.4567))));
const rnd2 = (p) =>
  fract(sin(p.x.mul(127.1).add(p.y.mul(311.7))).mul(43758.5453123));

function sampleScene(uv) {
  return sceneColor.sample(uv);
}

const uv0 = viewportUV;
const t = time;

const uvxCurved = uv0.x
  .sub(0.5)
  .div(max(float(0.002), cos(roundness.mul(abs(uv0.y.sub(0.5))))))
  .add(0.5);
const uvyCurved = uv0.y
  .sub(0.5)
  .div(max(float(0.002), cos(roundness.mul(abs(uvxCurved.sub(0.5))))))
  .add(0.5);

let uv = vec2(uvxCurved, uvyCurved);

const jitter = abs(sin(t.mul(113.0)))
  .mul(0.0005)
  .div(max(float(0.003), float(1.0).sub(uv.y)));
uv = vec2(uv.x.add(jitter), uv.y);

uv = vec2(uv.x, floor(uv.y.mul(scanH)).div(scanH));

const hNoise = rnd1(t.add(uv.y.mul(0.1))).mul(abs(uv.x.sub(0.5)));
uv = vec2(uv.x.add(hNoiseAmount.mul(hNoise)), uv.y);

const uvIn = clamp(uv, vec2(0.0), vec2(1.0));

const base = sampleScene(uvIn);

const chromaShift = chromaDist.mul(chromaAmount);
const baseR = sampleScene(
  clamp(vec2(uvIn.x.add(chromaShift), uvIn.y), vec2(0.0), vec2(1.0)),
).x;
const baseG = base.y;
const baseB = sampleScene(
  clamp(vec2(uvIn.x.sub(chromaShift), uvIn.y), vec2(0.0), vec2(1.0)),
).z;

let col = vec3(baseR, baseG, baseB);

const band = smoothstep(
  0.0,
  0.05,
  fract(uv0.y.mul(0.1).add(t.mul(0.2)).add(rnd1(t).mul(0.1))),
);
col = col.mul(mix(vec3(1.0, 0.8, 0.75), vec3(1.0), band));

const band2 = float(1.0).sub(
  smoothstep(
    0.0,
    0.01,
    fract(uv0.y.mul(0.09).add(t.mul(0.1)).add(rnd1(t).mul(0.1))),
  ),
);
const blueLeak = vec3(0.4, 0.5, 1.3).mul(rnd2(vec2(uv0.x.mul(15.0), t)));
col = col.add(blueLeak.mul(band2).mul(0.45));

const band3 = float(1.0).sub(
  smoothstep(
    0.0,
    0.2,
    fract(uv0.y.mul(0.23).add(t.mul(0.23)).add(rnd1(t).mul(0.4))),
  ),
);
const sparkleA = smoothstep(
  0.95,
  1.0,
  rnd2(vec2(uv0.x.mul(40.0), t.add(floor(uv0.y.mul(scanH))))).sub(
    rnd2(vec2(uv0.x.mul(20.0), t.add(floor(uv0.y.mul(scanH))))).mul(0.09),
  ),
);
col = col.add(vec3(1.0, 0.5, 1.2).mul(band3).mul(0.55).mul(sparkleA));

const ghost = sampleScene(
  clamp(vec2(uvIn.x.sub(ghostDist), uvIn.y), vec2(0.0), vec2(1.0)),
).xyz;
col = col.add(vec3(0.3).sub(ghost).mul(ghostAmount));

const grain = rnd2(vec2(uv0.x.mul(1137.0), uv0.y.mul(791.0)).add(vec2(t, t)));
col = col.add(vec3(grain.sub(0.5)).mul(noiseAmount));

const vign = pow(float(1.0).sub(length(uv0.sub(0.5))), vignetting);
col = col.mul(vign);

const borderX = smoothstep(
  0.0,
  borderSharpness,
  float(0.5).sub(abs(uv0.x.sub(0.5))),
);
const borderY = smoothstep(
  0.0,
  borderSharpness,
  float(0.5).sub(abs(uv0.y.sub(0.5))),
);
col = col.mul(borderX.mul(borderY));

renderPipeline.outputNode = vec4(col, 1.0);

let lastT = performance.now() / 1000;

function animate() {
  const now = performance.now() / 1000;
  const dt = Math.min(0.05, Math.max(0, now - lastT));
  lastT = now;

  updateMovement(dt);
  updateCeilingLights(now);

  renderPipeline.render();
  //   updateHud();
}

renderer.setAnimationLoop(animate);

function updateMovement(dt) {
  //   if (!controls.isLocked) return;

  const speed = 6.5;
  const accel = 18.0;
  const damping = 8.0;

  velocity.multiplyScalar(Math.exp(-damping * dt));

  moveDir.set(0, 0, 0);
  if (keyState.get("KeyW")) moveDir.z -= 1;
  if (keyState.get("KeyS")) moveDir.z += 1;
  if (keyState.get("KeyA")) moveDir.x -= 1;
  if (keyState.get("KeyD")) moveDir.x += 1;
  moveDir.normalize();

  if (moveDir.lengthSq() > 0) {
    tmpVec.copy(moveDir).multiplyScalar(speed * accel * dt);
    velocity.x += tmpVec.x;
    velocity.z += tmpVec.z;
  }

  controls.moveRight(velocity.x * dt);
  controls.moveForward(velocity.z * dt);

  const p = controls.object.position;
  p.x = THREE.MathUtils.clamp(
    p.x,
    -worldW / 2 + playerRadius,
    worldW / 2 - playerRadius,
  );
  p.y = 1.7;
  p.z = THREE.MathUtils.clamp(
    p.z,
    worldBackZ + playerRadius,
    worldFrontZ - playerRadius,
  );

  resolveCollisionsXZ(p);

  camera.position.sub(shakeOffset);
  shakeOffset.copy(shake(nowForShake()));
  camera.position.add(shakeOffset);
}

function resolveCollisionsXZ(pos) {
  for (let it = 0; it < 3; it++) {
    for (let i = 0; i < wallAABBs.length; i++) {
      const a = wallAABBs[i];
      const minX = a.minX - playerRadius;
      const maxX = a.maxX + playerRadius;
      const minZ = a.minZ - playerRadius;
      const maxZ = a.maxZ + playerRadius;

      if (pos.x <= minX || pos.x >= maxX || pos.z <= minZ || pos.z >= maxZ)
        continue;

      const dx1 = maxX - pos.x;
      const dx2 = pos.x - minX;
      const dz1 = maxZ - pos.z;
      const dz2 = pos.z - minZ;

      const penX = Math.min(dx1, dx2);
      const penZ = Math.min(dz1, dz2);

      if (penX < penZ) {
        pos.x += dx1 < dx2 ? dx1 : -dx2;
      } else {
        pos.z += dz1 < dz2 ? dz1 : -dz2;
      }
    }
  }
}

function nowForShake() {
  return performance.now() / 1000;
}

function updateCeilingLights(now) {
  for (let i = 0; i < ceilingLights.length; i++) {
    const ph = ceilingLightPhase[i];
    const slow = 0.92 + 0.08 * Math.sin(now * 0.8 + ph);
    const buzz = 0.97 + 0.03 * Math.sin(now * 12.0 + ph * 3.1);
    const k = Math.max(0.78, slow * buzz);
    ceilingLights[i].power = 320 * k;
    ceilingFixtures[i].material.emissiveIntensity = 4.5 * k;
  }
}

function updateHud() {
  const p = controls.object.position;
  hud.textContent = `pos: ${p.x.toFixed(2)} ${p.y.toFixed(2)} ${p.z.toFixed(
    2,
  )}\nWebGPU: ${renderer.isWebGPURenderer ? "yes" : "no"}`;
}

function onResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

window.addEventListener("resize", onResize);
