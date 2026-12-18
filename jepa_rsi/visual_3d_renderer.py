#!/usr/bin/env python3
"""Headless Chromium WebGL renderer + Basalt Vision self-critique & visual self-repair for 3D Three.js scenes.

Provides:
  1. `render_threejs_to_png(js_code, out_png)`:
     - Wraps `buildScene(THREE)` inside an offline HTML harness loading `data/vendor/three.min.js`.
     - Renders with headless Chromium (`--use-gl=angle --use-angle=swiftshader`, zero GPU VRAM used!).
     - Verifies non-blank / multi-tone render via PIL pixel standard deviation & unique color count.
  2. `critique_render_with_basalt_vision(api_base, model_name, prompt, png_path)`:
     - Sends the rendered 512x512 PNG as a `data:image/png;base64,...` multimodal message to local Basalt
       (`Q4_VISION=dynamic` or `gpu0`) and parses a structured 5-criterion `0-10` visual score + concrete fixes.
  3. CLI mode (`--collect-visual-sft`):
     - Generates rich 3D Three.js scenes via Basalt, renders them with Chromium, critiques them with Qwen4 Vision,
       runs a Turn-2 visual self-repair pass if `score < 8.0`, and saves verified high-craft scenes (`score >= 7.5`)
       + visual repair traces to JSONL for `v5` SFT!
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageStat

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jepa_rsi.verifier import extract_js_code, split_thinking

DEFAULT_THREE_JS = _REPO_ROOT / "data" / "vendor" / "three.min.js"

_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
html, body {{ margin: 0; padding: 0; overflow: hidden; background: #10141c; width: {width}px; height: {height}px; }}
canvas {{ display: block; }}
</style>
<script src="file://{three_js_path}"></script>
</head>
<body>
<script>
window.__RENDER_ERR = "";
try {{
  const _buildFn = new Function("THREE", {js_json} + "\\nreturn (typeof buildScene === 'function') ? buildScene(THREE) : null;");
  const res = _buildFn(THREE);
  const scene = (res && res.scene) ? res.scene : (res && res.isScene ? res : null);
  if (!scene) throw new Error("buildScene did not return a THREE.Scene or {{scene, camera}}");
  let camera = (res && res.camera) ? res.camera : null;
  if (!camera) {{
    camera = new THREE.PerspectiveCamera(45, {width} / {height}, 0.1, 1000);
    camera.position.set(6, 5, 8);
    camera.lookAt(0, 1, 0);
  }}
  if (camera.isPerspectiveCamera) {{
    camera.aspect = {width} / {height};
    camera.updateProjectionMatrix();
  }}
  // Ensure scene is visible even if model forgot ambient lighting
  let hasLight = false;
  scene.traverse(o => {{ if (o.isLight) hasLight = true; }});
  if (!hasLight) {{
    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dl = new THREE.DirectionalLight(0xffffff, 0.9);
    dl.position.set(5, 10, 7);
    scene.add(dl);
  }}
  const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
  renderer.setSize({width}, {height});
  renderer.setPixelRatio(1);
  if (renderer.shadowMap) {{
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  }}
  document.body.appendChild(renderer.domElement);
  renderer.render(scene, camera);
  document.title = "RENDER_OK";
}} catch (err) {{
  window.__RENDER_ERR = String(err && err.stack ? err.stack : err);
  document.body.style.background = "#ff00ff";
  document.title = "RENDER_ERR";
}}
</script>
</body>
</html>
"""


def _clean_js(js_code: str) -> str:
    s = re.sub(r"^\s*import\s+.*?;?\s*$", "", js_code, flags=re.MULTILINE)
    s = re.sub(r"\bexport\s+default\s+", "", s)
    s = re.sub(r"\bexport\s+(?=function|const|let|var)", "", s)
    return s


def render_threejs_to_png(
    js_code: str,
    out_png: Path,
    width: int = 512,
    height: int = 512,
    three_js_path: Path = DEFAULT_THREE_JS,
    timeout_s: float = 15.0,
) -> Tuple[bool, str, Dict[str, float]]:
    """Render `buildScene(THREE)` JS via headless Chromium SwiftShader WebGL and verify non-blankness."""
    if not three_js_path.is_file():
        return False, f"missing_three_js:{three_js_path}", {}
    if not js_code.strip():
        return False, "empty_js", {}

    out_png.parent.mkdir(parents=True, exist_ok=True)
    html = _HTML_TEMPLATE.format(
        width=width,
        height=height,
        three_js_path=str(three_js_path.resolve()),
        js_json=json.dumps(_clean_js(js_code)),
    )

    with tempfile.TemporaryDirectory(prefix="jepa_webgl_") as tmpdir:
        html_path = Path(tmpdir) / "scene.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            "chromium",
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            f"--window-size={width},{height}",
            "--hide-scrollbars",
            "--virtual-time-budget=1200",
            f"--screenshot={str(out_png.resolve())}",
            f"file://{html_path.resolve()}",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode != 0 or not out_png.is_file():
                return False, f"chromium_rc={proc.returncode}:{(proc.stderr or '')[:200]}", {}
        except subprocess.TimeoutExpired:
            return False, f"chromium_timeout>{timeout_s}s", {}
        except Exception as e:
            return False, f"chromium_err:{e}", {}

    try:
        im = Image.open(out_png).convert("RGB")
        stat = ImageStat.Stat(im)
        mean_std = sum(stat.stddev) / 3.0
        mean_rgb = [round(v, 1) for v in stat.mean]
        # Detect magenta error fallback (#ff00ff -> R~255, G~0, B~255, std~0)
        if mean_std < 3.0 and mean_rgb[0] > 230 and mean_rgb[1] < 25 and mean_rgb[2] > 230:
            return False, "js_runtime_error_magenta", {"mean_std": round(mean_std, 2)}
        if mean_std < 5.0:
            return False, f"blank_or_flat_render(std={mean_std:.2f})", {"mean_std": round(mean_std, 2)}
        # Check color richness on downsampled thumbnail
        small = im.resize((64, 64))
        px = small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata()
        n_colors = len(set(px))
        if n_colors < 12:
            return False, f"low_color_diversity(colors={n_colors})", {"mean_std": round(mean_std, 2), "n_colors": n_colors}
        return True, "", {"mean_std": round(mean_std, 2), "n_colors": float(n_colors)}
    except Exception as e:
        return False, f"pil_err:{e}", {}


def _chat_basalt(
    api_base: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 1600,
    temperature: float = 0.5,
    reasoning_effort: str = "low",
    timeout_s: float = 180.0,
    api_key: str = "",
) -> Tuple[str, Optional[str]]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
    }
    if reasoning_effort and reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0].get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        if reasoning and "</think>" not in content:
            return (f"<think>\n{reasoning}\n</think>\n{content}" if content else f"<think>\n{reasoning}"), None
        return content, None
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:220]}"
    except Exception as e:
        return "", str(e)


def critique_render_with_basalt_vision(
    api_base: str,
    model_name: str,
    scene_prompt: str,
    png_path: Path,
) -> Tuple[float, str]:
    """Score a rendered 3D scene PNG (`0-10`) using Qwen4 Vision and return concrete improvement feedback."""
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    critique_text = (
        f"You are a senior 3D technical artist evaluating a Three.js render for the prompt:\n"
        f"\"{scene_prompt}\"\n\n"
        "Score the rendered image from 0 to 10 across these 5 criteria (0-2 each):\n"
        "1. Subject match & recognizable silhouette\n"
        "2. Grounding & contact (no accidental floating/clipping parts)\n"
        "3. Proportions & multi-part geometric detail\n"
        "4. Lighting, contrast & material variety\n"
        "5. Camera framing (subject centered, well-scaled, not clipped)\n\n"
        "Output ONLY a JSON object with keys `score` (number 0-10) and `fixes` (concise 1-2 sentence concrete list of geometric/lighting/camera improvements)."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": critique_text},
            ],
        }
    ]
    comp, err = _chat_basalt(
        api_base=api_base,
        model_name=model_name,
        messages=messages,
        max_tokens=320,
        temperature=0.1,
        reasoning_effort="low",
    )
    if err or not comp:
        return 0.0, f"vision_err:{err or 'empty'}"
    _, ans = split_thinking(comp)
    txt = ans or comp
    m = re.search(r"\{[\s\S]*?\}", txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = float(obj.get("score", 0.0))
            fixes = str(obj.get("fixes", "")).strip()
            return max(0.0, min(10.0, score)), fixes
        except Exception:
            pass
    ms = re.search(r"score[\"']?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", txt, flags=re.IGNORECASE)
    score = float(ms.group(1)) if ms else 5.0
    return max(0.0, min(10.0, score)), txt[:260]


RICH_3D_PROMPTS: List[Tuple[str, str]] = [
    ("lighthouse_cliff", "Build a stylized 3D coastal lighthouse perched on a rocky dark-slate cliff above a deep teal ocean plane, with a red-and-white striped tapered tower, glass lantern room glowing warm amber, and a tiny wooden dock below."),
    ("cyberpunk_ramen", "Build a 3D miniature cyberpunk night ramen stall on a dark wet street tile: wooden counter, four stools, sloped corrugated awning, hanging red lanterns (emissive spheres), warm interior point light, and neon-cyan sign bar."),
    ("solar_orrery", "Build a brass mechanical 3D solar system orrery on a dark mahogany circular base with an emissive golden sun at center, four concentric tilted brass orbit rings, and textured/colored planets with a ringed gas giant."),
    ("floating_island", "Build a stylized 3D low-poly floating sky island with a faceted rocky underside cone, lush green grass top cap, two layered pine trees, a tiny red-roofed cottage, and a cascading blue waterfall cylinder."),
    ("medieval_bridge", "Build a 3D stone arched bridge spanning a blue river between two grassy embankments, with stone parapets, four wrought-iron warm-glowing lanterns on posts, and a small wooden rowboat underneath."),
    ("retro_arcade", "Build a detailed 3D retro 1980s arcade cabinet on a checkered floor with angled glowing cyan/magenta CRT screen, joystick and colorful buttons on the control deck, illuminated marquee header, and side art panels."),
    ("japanese_torii", "Build a serene 3D vermilion Japanese Torii gate standing on stone plinths over a calm reflective pond, flanked by two stone lanterns with warm lights and a curved wooden footbridge in the background."),
    ("rocket_launchpad", "Build a 3D white-and-orange orbital rocket standing upright on a steel launchpad with four lattice gantry legs, crimson launch tower with umbilical arm, concrete flame trench, and dramatic spotlighting."),
    ("cozy_desk", "Build a 3D miniature developer desk diorama: warm oak tabletop on matte-black legs, ultrawide glowing monitor, mechanical keyboard, ceramic coffee mug with handle, articulated desk lamp casting warm light, and a potted succulent."),
    ("chess_endgame", "Build an 8x8 3D wooden chessboard with beveled frame and clearly recognizable sculptural chess pieces (king with cross, queen with crown, rook with battlements, pawn) arranged in a dramatic endgame under rim lighting."),
    ("bioluminescent_mushroom", "Build a 3D twilight forest clearing featuring a cluster of three giant glowing cyan-and-violet bioluminescent mushrooms with curved stems, spotted dome caps, surrounding mossy stones, and floating firefly spheres."),
    ("vintage_biplane", "Build a 3D vintage red-and-cream biplane suspended in banking flight above stylized white puffy cloud clusters, complete with dual wings, interplane struts, spinning propeller, tailfin, and open cockpit."),
    ("greenhouse_dome", "Build a 3D geodesic glass-and-steel botanical dome resting on a stone foundation, containing warm-lit interior planter beds, stylized palm and fern geometry, and a gravel entry path."),
    ("mountain_observatory", "Build a 3D astronomical observatory on a snowy mountain peak: cylindrical white concrete tower, slotted hemispherical silver dome with protruding telescope tube, exterior staircase, and cool moonlit illumination."),
    ("steampunk_clocktower", "Build a 3D steampunk brick-and-brass clock tower with an illuminated cream clock face and dark hands, exposed interlocking metallic gears along the side, copper spire roof, and warm lantern glow."),
    ("desert_oasis", "Build a 3D desert oasis diorama: rolling golden sand dunes, recessed turquoise water pool, curved palm trees with green frond clusters, a striped canvas nomad tent, and a warm glowing campfire."),
    ("submarine_reef", "Build a 3D yellow research submarine hovering over a colorful low-poly coral reef on a sandy seabed, with front viewport dome, twin rear propellers, top conning tower, and underwater blue lighting."),
    ("alpine_chalet", "Build a 3D snow-covered wooden alpine A-frame chalet with steeply pitched roof, stone chimney, glowing amber windows, stacked firewood, surrounding snow-dusted pine trees, and dusk blue sky lighting."),
    ("robot_workshop", "Build a friendly 3D articulated bipedal robot standing on a metallic workbench platform, featuring an expressive glowing visor head, antenna, hinged shoulders/arms, chest gauge panel, and dramatic studio key/rim lights."),
    ("ancient_ruins", "Build a 3D sunlit ancient marble temple ruin on a stepped stone plinth with fluted columns (some intact, two broken with fallen drums on the ground), carved pediment beam, and creeping green moss accents."),
    ("harbor_tugboat", "Build a 3D chunky red-and-white harbor tugboat floating on dark blue ocean waves, with black rubber fender tires along the hull, glass-windowed pilothouse, smokestack, mast, and warm cabin light."),
    ("sushi_platter", "Build a 3D lacquered black-and-red wooden sushi board with neatly arranged nigiri pieces (salmon/tuna tops on rice cushions), maki rolls, green wasabi mound, soy sauce dish, and resting wooden chopsticks."),
    ("crystal_cavern", "Build a 3D underground basalt rock cavern illuminated by clusters of translucent emissive amethyst and cyan hexagonal crystal spires rising from a dark reflective pool."),
    ("windmill_hill", "Build a 3D Dutch-style stone-and-timber windmill atop a terraced green hill, with four angled lattice sails, conical roof cap, wooden door, stone pathway, and warm golden-hour directional sunlight."),
    ("bonsai_pot", "Build a 3D sculptural Japanese bonsai tree planted in a glazed ceramic rectangular tray with dark soil, curved gnarly brown trunk and branches, layered deep-green foliage pads, and soft gallery studio lighting."),
    ("train_station_platform", "Build a 3D miniature vintage steam locomotive stopped beside a covered brick railway platform with glowing globe lamps, wooden bench, iron canopy pillars, and steel rails on gravel ballast."),
    ("wizard_study", "Build a 3D isometric fantasy wizard tower room corner: stone floor, tall wooden bookshelf with colorful books, oak table holding an open spellbook, glowing crystal ball on a stand, and potion flasks."),
    ("coral_atoll_island", "Build a 3D stylized volcanic tropical island rising from concentric turquoise-to-navy water rings, with terraced rocky cliffs, sandy beach cove, wooden pier, and leaning palm trees."),
    ("modern_villa", "Build a 3D minimalist cantilevered modernist concrete-and-glass hillside house with infinity lap pool, warm wood soffit accents, interior glowing floor-to-ceiling windows, and evening architectural lighting."),
    ("hot_air_balloons", "Build a 3D scenic canyon vista with three colorful vertically striped hot air balloons floating at varied heights above layered terracotta mesas, each with wicker basket and warm burner glow."),
    ("nordic_longship", "Build a 3D Viking wooden longship on choppy dark-blue sea with curved dragon-head prow, striped billowing square sail, row of colorful round shields along the gunwale, and oars."),
    ("vinyl_turntable", "Build a 3D audiophile walnut-plinth vinyl record player with spinning black grooved LP, red center label, brushed aluminum tonearm and counterweight, speed strobe dial, and warm studio spotlight."),
    ("cyber_monolith", "Build a 3D sci-fi obsidian monolith floating above a concentric glowing cyan energy ring platform in a misty dark crater, flanked by four angled sensor pylons."),
    ("green_tram", "Build a 3D vintage European streetcar tram on cobbled street tracks with cream-and-forest-green body, illuminated headlights, roof pantograph arm, overhead wire posts, and warm evening streetlights."),
    ("ice_castle", "Build a 3D crystalline ice palace perched on a jagged glacier ridge with faceted translucent pale-blue spires, arched grand entrance bridge, glowing interior cyan core, and cool arctic rim lighting."),
    ("coffee_espresso_bar", "Build a 3D stylized stainless-steel espresso machine on a marble cafe counter beside a coffee grinder, two ceramic cups on saucers, glass pastry cloche, and warm pendant lighting."),
]


def collect_visual_3d_sft(args: argparse.Namespace) -> None:
    """Generate rich 3D Three.js scenes, render in headless Chromium, score with Qwen4 Vision, self-repair if < 8."""
    sys_prompt = (
        "You are an expert Three.js 3D artist and graphics programmer. "
        "Write a self-contained JavaScript function `function buildScene(THREE)` that returns `{ scene, camera }` "
        "using standard Three.js r149 APIs (BoxGeometry, SphereGeometry, CylinderGeometry, ConeGeometry, TorusGeometry, "
        "PlaneGeometry, ExtrudeGeometry, LatheGeometry, Group, MeshStandardMaterial, DirectionalLight, AmbientLight, "
        "PointLight, HemisphereLight, PerspectiveCamera, etc. — NO external textures/URLs or OrbitControls). "
        "Keep the scene visually rich, grounded (no floating parts), well-lit, well-framed by `camera.lookAt(...)`, and concise (70-110 lines). "
        "Do NOT use `import`, `export`, or redeclare `THREE`. "
        "Output ONLY a single ```javascript ... ``` code block after brief thinking."
    )
    api_base = args.api_base.rstrip("/")
    req = urllib.request.Request(api_base + "/models")
    with urllib.request.urlopen(req, timeout=15) as resp:
        model_name = str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])
    print(f"[visual-3d] Connected to Basalt vision model={model_name} at {api_base}", flush=True)

    if getattr(args, "prompts_file", "") and Path(args.prompts_file).is_file():
        prompts = []
        for ln in open(args.prompts_file, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            row = json.loads(ln)
            slug = str(row.get("task_id", f"scene_{len(prompts)}"))
            title = str(row.get("title") or row.get("prompt") or "")
            p_txt = (
                f"Build a visually detailed, grounded, well-lit Three.js 3D scene of: {title}. "
                f"Use multi-part geometry, distinct PBR materials/colors, studio lighting, and clean framing."
            )
            prompts.append((slug, p_txt))
        prompts = prompts[: args.max_scenes]
    else:
        prompts = RICH_3D_PROMPTS[: args.max_scenes]
    out_sft = Path(args.out_sft)
    out_repair = Path(args.out_repair)
    render_dir = Path(args.render_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    out_sft.parent.mkdir(parents=True, exist_ok=True)

    kept_sft: List[Dict[str, Any]] = []
    kept_repairs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, (slug, prompt) in enumerate(prompts, start=1):
        # Turn 1: Generate initial 3D scene
        comp1, err1 = _chat_basalt(
            api_base=api_base,
            model_name=model_name,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2600,
            temperature=0.6,
            reasoning_effort="low",
        )
        js1 = extract_js_code(comp1) if not err1 else ""
        png1 = render_dir / f"{slug}_t1.png"
        ok1, rerr1, stats1 = render_threejs_to_png(js1, png1) if js1 else (False, err1 or "empty_js", {})
        score1, fixes1 = (critique_render_with_basalt_vision(api_base, model_name, prompt, png1) if ok1 else (0.0, f"Render failed: {rerr1}"))

        best_comp, best_score = (comp1, score1) if ok1 else ("", 0.0)
        repaired = False

        # Turn 2: Visual self-repair if render failed or vision score < 8.0
        if (not ok1) or score1 < 8.0:
            repair_user = (
                f"Original 3D scene request:\n{prompt}\n\n"
                f"Your previous Three.js code:\n```javascript\n{js1[:4500]}\n```\n\n"
                f"Headless WebGL visual review (score {score1:.1f}/10):\n{fixes1}\n\n"
                "Fix every issue above and return the improved complete `function buildScene(THREE)` returning `{ scene, camera }` in a single ```javascript ... ``` block."
            )
            comp2, err2 = _chat_basalt(
                api_base=api_base,
                model_name=model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": repair_user},
                ],
                max_tokens=2600,
                temperature=0.4,
                reasoning_effort="low",
            )
            js2 = extract_js_code(comp2) if not err2 else ""
            png2 = render_dir / f"{slug}_t2.png"
            ok2, rerr2, _ = render_threejs_to_png(js2, png2) if js2 else (False, err2 or "empty_js", {})
            score2, _ = (critique_render_with_basalt_vision(api_base, model_name, prompt, png2) if ok2 else (0.0, rerr2))
            if ok2 and score2 > best_score:
                best_comp, best_score = comp2, score2
                repaired = True
                if score2 >= 7.5 and len(comp2) <= 7500:
                    kept_repairs.append({
                        "task_id": f"visual3d_repair_{slug}",
                        "source": "self_repair",
                        "domain": "threejs_node",
                        "reasoning_effort": "low",
                        "system_prompt": sys_prompt,
                        "prompt": repair_user,
                        "completion": comp2,
                        "vision_score_before": score1,
                        "vision_score_after": score2,
                    })

        if best_comp and best_score >= args.min_score and len(best_comp) <= 7500:
            kept_sft.append({
                "task_id": f"visual3d_{slug}",
                "source": "visual_3d_scene",
                "domain": "threejs_node",
                "reasoning_effort": "low",
                "system_prompt": sys_prompt,
                "prompt": prompt,
                "completion": best_comp,
                "vision_score": best_score,
                "repaired": repaired,
            })

        print(
            f"  [visual-3d {idx:2d}/{len(prompts)}] {slug:24s} | t1_ok={int(ok1)} s1={score1:.1f} -> best={best_score:.1f} "
            f"(kept_sft={len(kept_sft)}, repairs={len(kept_repairs)}) | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    with open(out_sft, "w", encoding="utf-8") as f:
        for r in kept_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_repair, "w", encoding="utf-8") as f:
        for r in kept_repairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[visual-3d] DONE: saved {len(kept_sft)} scenes -> {out_sft}, {len(kept_repairs)} repairs -> {out_repair}", flush=True)


def _self_test() -> None:
    sample_js = """
function buildScene(THREE) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x162032);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(4, 3, 5);
  camera.lookAt(0, 0.8, 0);
  scene.add(new THREE.AmbientLight(0xffffff, 0.5));
  const dl = new THREE.DirectionalLight(0xfff1d6, 1.1);
  dl.position.set(5, 8, 4);
  scene.add(dl);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(10, 10),
    new THREE.MeshStandardMaterial({ color: 0x263547, roughness: 0.8 })
  );
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);
  const cube = new THREE.Mesh(
    new THREE.BoxGeometry(1.4, 1.4, 1.4),
    new THREE.MeshStandardMaterial({ color: 0xe66a3c, metalness: 0.2, roughness: 0.4 })
  );
  cube.position.y = 0.7;
  scene.add(cube);
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.55, 24, 16),
    new THREE.MeshStandardMaterial({ color: 0x3ec6e0, metalness: 0.4, roughness: 0.25 })
  );
  sphere.position.set(0, 1.95, 0);
  scene.add(sphere);
  return { scene, camera };
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.png"
        ok, err, stats = render_threejs_to_png(sample_js, p)
        assert ok, f"Render failed: {err} {stats}"
        print(f"WEBGL_SELF_TEST_PASSED: {stats}")


def main() -> None:
    p = argparse.ArgumentParser(description="Headless Chromium WebGL renderer + Basalt Vision 3D collector.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--collect-visual-sft", action="store_true")
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-scenes", type=int, default=36)
    p.add_argument("--prompts-file", default="", help="Optional JSONL of extra 3D scene titles/prompts.")
    p.add_argument("--min-score", type=float, default=7.0)
    p.add_argument("--out-sft", default="data/v5_visual3d_sft.jsonl")
    p.add_argument("--out-repair", default="data/v5_visual3d_repairs.jsonl")
    p.add_argument("--render-dir", default="logs/v5_visual3d_renders")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    elif args.collect_visual_sft:
        collect_visual_3d_sft(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
