#!/usr/bin/env python3
"""Gate 7 Playwright Three.js r187 Runtime Parity Capture (CHAR-14).

Serves public/ over localhost, renders <hero>_aaa.glb under RoomEnvironment + THREE.NeutralToneMapping
(exact 90mm camera matching Blender studio_lookdev_v3.py, aoMapIntensity=1.0, MeshoptDecoder),
verifies live aoMap activation + zero console/WebGL errors, and saves render_13_threejs_neutral_front.png.
"""
import argparse, json, threading, time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

REPO = Path("/home/antigravity/daniyung07/false-positive")

HTML_TMPL = r"""<!doctype html>
<html>
<head><meta charset="utf-8"><link rel="icon" href="data:,"><style>html,body{margin:0;background:#161617;overflow:hidden}</style></head>
<body>
<script type="importmap">
{
  "imports": {
    "three": "/node_modules/three/build/three.module.js",
    "three/addons/": "/node_modules/three/examples/jsm/"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const params = new URLSearchParams(location.search);
const glbUrl = params.get('glb');
const size = parseInt(params.get('size') || '1024', 10);

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.setSize(size, size, false);
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2e2e30);

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.78;

const key = new THREE.DirectionalLight(0xfff4e6, 2.85);
key.position.set(-2.35, 2.30, 2.55);
scene.add(key);

const fill = new THREE.DirectionalLight(0xdce8ff, 1.08);
fill.position.set(2.65, 1.25, 2.35);
scene.add(fill);

const rim = new THREE.DirectionalLight(0xeef4ff, 1.35);
rim.position.set(0.0, 2.1, -2.8);
scene.add(rim);

const loader = new GLTFLoader();
loader.setMeshoptDecoder(MeshoptDecoder);

const stats = { meshes: 0, prims: 0, aoMapActive: 0, aoChannels: {}, sheenMats: [], zeroRough: [], bones: 0, errors: [] };

try {
  const gltf = await loader.loadAsync(glbUrl);
  const root = gltf.scene;
  scene.add(root);

  root.traverse((o) => {
    if (o.isBone) stats.bones++;
    if (o.isMesh) {
      stats.meshes++;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      stats.prims += mats.length;
      for (const m of mats) {
        if (!m) continue;
        if (m.aoMap) {
          stats.aoMapActive++;
          m.aoMapIntensity = 1.0;
          const ch = String(m.aoMap.channel ?? 0);
          stats.aoChannels[ch] = (stats.aoChannels[ch] || 0) + 1;
        }
        if (m.sheen && m.sheen > 0) stats.sheenMats.push(m.name);
        if (!m.roughnessMap && m.roughness < 0.044) stats.zeroRough.push(m.name);
        if (m.alphaMap || m.transparent) {
          if (m.alphaTest >= 0.4) { m.transparent = false; m.depthWrite = true; m.side = THREE.DoubleSide; }
        }
      }
    }
  });

  const box = new THREE.Box3().setFromObject(root);
  const mn = box.min, mx = box.max;
  const h = Math.max(1.2, mx.y - mn.y);
  const center = new THREE.Vector3((mn.x + mx.x) * 0.5, mn.y + h * 0.51, (mn.z + mx.z) * 0.5);

  // Exact 90mm horizontal FOV matching Blender 36mm sensor
  const vfovDeg = THREE.MathUtils.radToDeg(2.0 * Math.atan(18.0 / 90.0));
  const cam = new THREE.PerspectiveCamera(vfovDeg, 1.0, 0.05, 50.0);
  const dist = (h / 0.80) / (2.0 * Math.tan(THREE.MathUtils.degToRad(vfovDeg * 0.5)));
  cam.position.set(center.x, center.y, center.z + dist);
  cam.lookAt(center);

  stats.boundsMin = [mn.x, mn.y, mn.z];
  stats.boundsMax = [mx.x, mx.y, mx.z];
  stats.drawCallsBefore = renderer.info.render.calls;
  renderer.render(scene, cam);
  stats.drawCalls = renderer.info.render.calls;
  stats.triangles = renderer.info.render.triangles;
  window.__PARITY_DONE__ = true;
  window.__PARITY_STATS__ = stats;
} catch (e) {
  stats.errors.push(String(e));
  window.__PARITY_DONE__ = true;
  window.__PARITY_STATS__ = stats;
}
</script>
</body>
</html>"""


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-rel", required=True, help="Path relative to repo root, e.g. public/assets/models/marcus_zero_aaa.glb")
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()

    tmp_html = REPO / "assets_src" / "shared_v3" / "_parity_viewer.html"
    tmp_html.write_text(HTML_TMPL)

    handler = partial(QuietHandler, directory=str(REPO))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    console_errors = []
    try:
        url = f"http://127.0.0.1:{port}/assets_src/shared_v3/_parity_viewer.html?glb=/{args.glb_rel}&size={args.size}"
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                    "--no-sandbox",
                ],
            )
            page = browser.new_page(viewport={"width": args.size, "height": args.size})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_function("() => window.__PARITY_DONE__ === true", timeout=90000)
            time.sleep(0.5)
            stats = page.evaluate("() => window.__PARITY_STATS__")
            Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=args.out_png)
            browser.close()
    finally:
        httpd.shutdown()
        try:
            tmp_html.unlink(missing_ok=True)
        except Exception:
            pass

    stats["console_errors"] = console_errors
    stats["out_png"] = args.out_png
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
