#!/usr/bin/env python3
"""Prepare zero-leakage v5 training, distillation, GRPO, and Suite-5 evaluation datasets.

Generates & self-verifies:
  1. 60 GLSL shaders (40 train / 20 Suite-5 val) — 100% compiled via `glslangValidator`.
  2. 60 Rust systems & 3D math tasks (40 train / 20 Suite-5 val) — 100% tested via `rustc --test`.
  3. 60 Train-only multi-constraint IFEval tasks — strictly disjoint from `data/matilda24_suite.jsonl`.
  4. 30 Long-context retrieval & synthesis anchor tasks (4k-7k chars) — verified via `verify_exact_boxed`.
  5. ~350 Anti-slop Creative Writing SFT rows (`stindardlogic/creative-writing-sft-50k`, Apache 2.0).
  6. ~100 Concise procedural 3D SFT rows (`3dcodeverse/3dcodeverse-2m`, `n_tokens <= 1800`).

Strict zero-leakage check against ALL existing validation suites before writing outputs!
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jepa_rsi.matilda_graders import verify_matilda_task

GLSL_SYS = (
    "You are an expert GLSL shader and real-time 3D graphics engineer. "
    "Think briefly about the math and GLSL ES 3.00 types, then output a single complete, compilable "
    "```glsl ... ``` shader with `#version 300 es` (and `precision highp float;` for fragment shaders)."
)
RUST_SYS = (
    "You are an expert Rust systems and 3D graphics programmer. "
    "Think step by step about ownership, edge cases, and numerical precision, then output a single clean "
    "```rust ... ``` code block implementing the exact required function/struct signatures (no external crates)."
)
IFEVAL_SYS = (
    "You are a precise assistant. Carefully satisfy EVERY formatting, length, keyword, and structural "
    "constraint requested by the user without adding extra preambles or apologies."
)
LONGCTX_SYS = (
    "You are a careful analytical reader. Read the provided technical document thoroughly, verify the exact "
    "facts, and put your final answer inside `\\boxed{...}`."
)
CREATIVE_SYS = (
    "You are a gifted literary writer with vivid imagery, natural cadence, and grounded emotional truth. "
    "Avoid cliches and generic filler."
)

ANTI_SLOP_PATTERNS = [
    r"\bdelve\b",
    r"\btapestry\b",
    r"\btestament to\b",
    r"\bsymphony of\b",
    r"\bin conclusion\b",
    r"\bwhispered secrets\b",
    r"\bwhirlwind of\b",
    r"\bit'?s worth noting\b",
    r"\bnavigating the\b",
    r"\bkaleidoscope of\b",
    r"\bechoes of\b",
]
_SLOP_RE = re.compile("|".join(ANTI_SLOP_PATTERNS), flags=re.IGNORECASE)


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_val_leakage_sets() -> Tuple[Set[str], Set[str]]:
    val_files = [
        "data/tasks_val.jsonl",
        "data/tasks_val_tier1.jsonl",
        "data/tasks_val_general.jsonl",
        "data/tasks_val_general_60.jsonl",
        "data/tasks_val_hard_42.jsonl",
        "data/tasks_val_3d.jsonl",
        "data/matilda24_suite.jsonl",
    ]
    ids: Set[str] = set()
    prompts: Set[str] = set()
    for vf in val_files:
        p = _REPO_ROOT / vf
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("task_id"):
                    ids.add(str(r["task_id"]))
                if r.get("prompt"):
                    prompts.add(_norm_prompt(str(r["prompt"])))
    return ids, prompts


# ---------------------------------------------------------------------------
# 1. 60 Deterministic GLSL Shader Tasks (40 train / 20 val)
# ---------------------------------------------------------------------------
def build_glsl_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    specs: List[Dict[str, Any]] = []

    # Family A: 3D Raymarching SDF Fragment Shaders (18 tasks)
    sdf_shapes = [
        ("sphere", "sdSphere", "float sdSphere(vec3 p, float r) { return length(p) - r; }", "sdSphere(p, 0.9)"),
        ("box", "sdBox", "float sdBox(vec3 p, vec3 b) { vec3 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }", "sdBox(p, vec3(0.7, 0.5, 0.6))"),
        ("roundbox", "sdRoundBox", "float sdRoundBox(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r; }", "sdRoundBox(p, vec3(0.6, 0.4, 0.5), 0.12)"),
        ("torus", "sdTorus", "float sdTorus(vec3 p, vec2 t) { vec2 q = vec2(length(p.xz) - t.x, p.y); return length(q) - t.y; }", "sdTorus(p, vec2(0.85, 0.25))"),
        ("capsule", "sdCapsule", "float sdCapsule(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0); return length(pa - ba * h) - r; }", "sdCapsule(p, vec3(0.0, -0.5, 0.0), vec3(0.0, 0.5, 0.0), 0.3)"),
        ("cylinder", "sdCylinder", "float sdCylinder(vec3 p, float h, float r) { vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h); return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)); }", "sdCylinder(p, 0.7, 0.45)"),
        ("octahedron", "sdOctahedron", "float sdOctahedron(vec3 p, float s) { p = abs(p); return (p.x + p.y + p.z - s) * 0.57735027; }", "sdOctahedron(p, 0.9)"),
        ("smooth_union", "smin", "float smin(float a, float b, float k) { float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, h) - k * h * (1.0 - h); }", "smin(length(p - vec3(-0.4,0.0,0.0)) - 0.6, length(p - vec3(0.4,0.0,0.0)) - 0.6, 0.25)"),
        ("csg_sub", "opSubtract", "float opSubtract(float d1, float d2) { return max(-d1, d2); }", "opSubtract(length(p - vec3(0.3,0.2,0.3)) - 0.55, length(p) - 0.85)"),
        ("csg_inter", "opIntersect", "float opIntersect(float d1, float d2) { return max(d1, d2); }", "opIntersect(length(p - vec3(-0.25,0.0,0.0)) - 0.8, length(p - vec3(0.25,0.0,0.0)) - 0.8)"),
        ("twist_torus", "opTwist", "vec3 opTwist(vec3 p, float k) { float c = cos(k * p.y); float s = sin(k * p.y); mat2 m = mat2(c, -s, s, c); return vec3(m * p.xz, p.y); }", "length(opTwist(p, 1.5)) - 0.8"),
        ("rep_spheres", "opRep", "vec3 opRep(vec3 p, vec3 c) { return mod(p + 0.5 * c, c) - 0.5 * c; }", "length(opRep(p, vec3(2.2))) - 0.45"),
        ("cone", "sdCone", "float sdCone(vec3 p, vec2 c, float h) { float q = length(p.xz); return max(dot(c.xy, vec2(q, p.y)), -h - p.y); }", "sdCone(p - vec3(0.0, 0.5, 0.0), normalize(vec2(0.8, 0.6)), 1.0)"),
        ("gyroid", "sdGyroid", "float sdGyroid(vec3 p, float scale) { p *= scale; return abs(dot(sin(p), cos(p.zxy))) / scale - 0.06; }", "max(length(p) - 1.0, sdGyroid(p, 5.0))"),
        ("menger_cross", "sdCross", "float sdCross(vec3 p, float r) { vec3 a = abs(p); float da = max(a.x, a.y); float db = max(a.y, a.z); float dc = max(a.z, a.x); return min(da, min(db, dc)) - r; }", "max(length(p) - 1.0, -sdCross(p, 0.35))"),
        ("ellipsoid", "sdEllipsoid", "float sdEllipsoid(vec3 p, vec3 r) { float k0 = length(p / r); float k1 = length(p / (r * r)); return k0 * (k0 - 1.0) / max(k1, 1e-4); }", "sdEllipsoid(p, vec3(0.9, 0.5, 0.65))"),
        ("link", "sdLink", "float sdLink(vec3 p, float le, float r1, float r2) { vec3 q = vec3(p.x, max(abs(p.y) - le, 0.0), p.z); return length(vec2(length(q.xy) - r1, q.z)) - r2; }", "sdLink(p, 0.25, 0.55, 0.18)"),
        ("hex_prism", "sdHexPrism", "float sdHexPrism(vec3 p, vec2 h) { const vec3 k = vec3(-0.8660254, 0.5, 0.57735); p = abs(p); p.xy -= 2.0 * min(dot(k.xy, p.xy), 0.0) * k.xy; vec2 d = vec2(length(p.xy - vec2(clamp(p.x, -k.z*h.x, k.z*h.x), h.x)) * sign(p.y - h.x), p.z - h.y); return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)); }", "sdHexPrism(p, vec2(0.65, 0.4))"),
    ]
    for slug, fn_name, fn_code, call_expr in sdf_shapes:
        prompt = (
            f"Write a GLSL ES 3.00 fragment shader (`#version 300 es`, `precision highp float;`) that raymarches a 3D `{slug}` scene. "
            f"Requirements:\n"
            f"- Uniforms: `uniform vec2 u_resolution;` and `uniform float u_time;`\n"
            f"- Output: `out vec4 fragColor;`\n"
            f"- Implement helper `{fn_name}(...)`, `float map(vec3 p)`, and finite-difference `vec3 calcNormal(vec3 p)`.\n"
            f"- Shade the hit surface with directional diffuse + Fresnel rim lighting and gamma-correct the final color."
        )
        ref = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;

{fn_code}

mat2 rot2D(float a) {{
    float s = sin(a), c = cos(a);
    return mat2(c, -s, s, c);
}}

float map(vec3 p) {{
    p.xz *= rot2D(u_time * 0.4);
    float dObj = {call_expr};
    float dFloor = p.y + 1.1;
    return min(dObj, dFloor);
}}

vec3 calcNormal(vec3 p) {{
    vec2 e = vec2(0.001, 0.0);
    return normalize(vec3(
        map(p + e.xyy) - map(p - e.xyy),
        map(p + e.yxy) - map(p - e.yxy),
        map(p + e.yyx) - map(p - e.yyx)
    ));
}}

void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / max(u_resolution.y, 1.0);
    vec3 ro = vec3(0.0, 0.3, 3.2);
    vec3 rd = normalize(vec3(uv, -1.5));
    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 80; i++) {{
        float d = map(ro + rd * t);
        if (d < 0.001) {{ hit = true; break; }}
        t += d;
        if (t > 25.0) break;
    }}
    vec3 col = vec3(0.06, 0.09, 0.14);
    if (hit) {{
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p);
        vec3 l = normalize(vec3(0.6, 0.8, 0.5));
        float diff = max(dot(n, l), 0.0);
        float fres = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col = vec3(0.25, 0.55, 0.85) * (0.15 + 0.85 * diff) + vec3(0.35) * fres;
    }}
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}}"""
        specs.append({
            "task_id": f"glsl/sdf_{slug}",
            "stage": "frag",
            "prompt": prompt,
            "required_symbols": ["u_resolution", "fragColor", fn_name, "calcNormal"],
            "min_lines": 18,
            "ref": ref,
        })

    # Family B: PBR, Lighting, Post-Processing, & Procedural Noise Fragment Shaders (24 tasks)
    frag_effects = [
        ("blinn_phong", ["u_lightDir", "u_viewPos", "fragColor", "blinnPhong"], "Blinn-Phong shading with diffuse, specular shininess, and ambient terms inside a helper `vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 albedo, float shininess)`",
         """#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
uniform vec3 u_lightDir;
uniform vec3 u_viewPos;
uniform vec3 u_albedo;
out vec4 fragColor;
vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 albedo, float shininess) {
    vec3 h = normalize(l + v);
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), shininess);
    return albedo * (0.12 + 0.88 * diff) + vec3(0.4) * spec;
}
void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(u_viewPos - v_worldPos);
    vec3 l = normalize(u_lightDir);
    vec3 col = blinnPhong(n, v, l, u_albedo, 48.0);
    fragColor = vec4(col, 1.0);
}"""),
        ("pbr_ggx", ["distributionGGX", "fresnelSchlick", "geometrySmith", "fragColor"], "Cook-Torrance PBR microfacet BRDF implementing `distributionGGX`, `geometrySmith`, and `fresnelSchlick` with ACES-style tone mapping",
         """#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
uniform vec3 u_camPos;
uniform vec3 u_lightPos;
uniform vec3 u_albedo;
uniform float u_metallic;
uniform float u_roughness;
out vec4 fragColor;
const float PI = 3.14159265359;
float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = max(dot(N, H), 0.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}
float geometrySchlickGGX(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}
float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) * geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_camPos - v_worldPos);
    vec3 L = normalize(u_lightPos - v_worldPos);
    vec3 H = normalize(V + L);
    vec3 F0 = mix(vec3(0.04), u_albedo, u_metallic);
    float D = distributionGGX(N, H, u_roughness);
    float G = geometrySmith(N, V, L, u_roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (D * G * F) / max(4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0), 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - u_metallic);
    vec3 col = (kD * u_albedo / PI + spec) * max(dot(N, L), 0.0) + 0.05 * u_albedo;
    col = col / (col + vec3(1.0));
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}"""),
        ("toon_cel", ["quantizeBand", "u_lightDir", "fragColor"], "Stylized toon/cel shading with a `float quantizeBand(float x, float bands)` helper and crisp silhouette rim outline",
         """#version 300 es
precision highp float;
in vec3 v_normal;
in vec3 v_viewDir;
uniform vec3 u_lightDir;
uniform vec3 u_baseColor;
out vec4 fragColor;
float quantizeBand(float x, float bands) {
    return floor(clamp(x, 0.0, 0.999) * bands) / bands;
}
void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(v_viewDir);
    float ndl = max(dot(n, normalize(u_lightDir)), 0.0);
    float cel = 0.25 + 0.75 * quantizeBand(ndl, 4.0);
    float outline = smoothstep(0.22, 0.28, max(dot(n, v), 0.0));
    fragColor = vec4(u_baseColor * cel * outline, 1.0);
}"""),
        ("fbm_clouds", ["hash21", "valueNoise", "fbm", "fragColor"], "2D procedural fractal Brownian motion (`hash21`, `valueNoise`, `fbm`) rendering animated drifting volumetric clouds",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i), b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0)), d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0, amp = 0.5;
    for (int i = 0; i < 5; i++) {
        v += amp * valueNoise(p);
        p *= 2.02;
        amp *= 0.5;
    }
    return v;
}
void main() {
    vec2 uv = gl_FragCoord.xy / max(u_resolution, vec2(1.0));
    float n = fbm(uv * 5.0 + vec2(u_time * 0.15, 0.0));
    vec3 sky = mix(vec3(0.2, 0.45, 0.8), vec3(0.95, 0.96, 0.98), smoothstep(0.4, 0.75, n));
    fragColor = vec4(sky, 1.0);
}"""),
        ("voronoi_caustics", ["hash22", "voronoi", "fragColor"], "Animated underwater Voronoi cellular caustics implementing `vec2 hash22(vec2 p)` and `float voronoi(vec2 uv)`",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
vec2 hash22(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453);
}
float voronoi(vec2 uv) {
    vec2 g = floor(uv), f = fract(uv);
    float md = 8.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 o = vec2(float(x), float(y));
            vec2 r = o + 0.5 + 0.4 * sin(u_time + 6.2831 * hash22(g + o)) - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}
void main() {
    vec2 uv = gl_FragCoord.xy / max(u_resolution.y, 1.0) * 6.0;
    float c = pow(clamp(voronoi(uv), 0.0, 1.0), 2.5);
    fragColor = vec4(mix(vec3(0.02, 0.18, 0.35), vec3(0.45, 0.92, 1.0), c), 1.0);
}"""),
        ("aces_tonemap", ["acesFilm", "u_sceneTex", "fragColor"], "Post-processing HDR tone-mapping shader implementing `vec3 acesFilm(vec3 x)` + vignette over `uniform sampler2D u_sceneTex;`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_sceneTex;
uniform float u_exposure;
out vec4 fragColor;
vec3 acesFilm(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
void main() {
    vec3 hdr = texture(u_sceneTex, v_uv).rgb * max(u_exposure, 0.01);
    vec3 col = acesFilm(hdr);
    float vig = 1.0 - 0.35 * dot(v_uv - 0.5, v_uv - 0.5);
    fragColor = vec4(pow(col * vig, vec3(1.0 / 2.2)), 1.0);
}"""),
        ("sobel_edge", ["sobelEdge", "u_tex", "fragColor"], "3x3 Sobel edge-detection post-process filter implementing `float sobelEdge(sampler2D tex, vec2 uv, vec2 texel)`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texelSize;
out vec4 fragColor;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
float sobelEdge(sampler2D tex, vec2 uv, vec2 texel) {
    float tl = luma(texture(tex, uv + texel * vec2(-1.0,  1.0)).rgb);
    float tm = luma(texture(tex, uv + texel * vec2( 0.0,  1.0)).rgb);
    float tr = luma(texture(tex, uv + texel * vec2( 1.0,  1.0)).rgb);
    float ml = luma(texture(tex, uv + texel * vec2(-1.0,  0.0)).rgb);
    float mr = luma(texture(tex, uv + texel * vec2( 1.0,  0.0)).rgb);
    float bl = luma(texture(tex, uv + texel * vec2(-1.0, -1.0)).rgb);
    float bm = luma(texture(tex, uv + texel * vec2( 0.0, -1.0)).rgb);
    float br = luma(texture(tex, uv + texel * vec2( 1.0, -1.0)).rgb);
    float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    float gy = -tl - 2.0 * tm - tr + bl + 2.0 * bm + br;
    return length(vec2(gx, gy));
}
void main() {
    float e = clamp(sobelEdge(u_tex, v_uv, u_texelSize), 0.0, 1.0);
    fragColor = vec4(vec3(e), 1.0);
}"""),
        ("gaussian_blur", ["gaussianBlur", "u_tex", "fragColor"], "Separable 9-tap Gaussian blur fragment shader implementing `vec3 gaussianBlur(sampler2D tex, vec2 uv, vec2 dir)`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_direction;
out vec4 fragColor;
vec3 gaussianBlur(sampler2D tex, vec2 uv, vec2 dir) {
    float w[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(tex, uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 off = dir * float(i);
        res += texture(tex, uv + off).rgb * w[i];
        res += texture(tex, uv - off).rgb * w[i];
    }
    return res;
}
void main() {
    fragColor = vec4(gaussianBlur(u_tex, v_uv, u_direction), 1.0);
}"""),
        ("chromatic_aberration", ["u_tex", "u_strength", "fragColor"], "Radial chromatic aberration lens post-process shifting R/G/B channels outward from screen center",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_strength;
out vec4 fragColor;
void main() {
    vec2 dir = v_uv - 0.5;
    float dist = length(dir);
    vec2 off = dir * dist * u_strength;
    float r = texture(u_tex, v_uv + off).r;
    float g = texture(u_tex, v_uv).g;
    float b = texture(u_tex, v_uv - off).b;
    fragColor = vec4(r, g, b, 1.0);
}"""),
        ("hologram_scanline", ["u_time", "u_color", "fragColor"], "Sci-fi hologram shader with Fresnel glow, animated horizontal scanlines, and translucent alpha modulation",
         """#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
uniform vec3 u_camPos;
uniform vec3 u_color;
uniform float u_time;
out vec4 fragColor;
void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(u_camPos - v_worldPos);
    float fres = pow(1.0 - abs(dot(n, v)), 2.5);
    float scan = 0.5 + 0.5 * sin(v_worldPos.y * 45.0 - u_time * 8.0);
    float alpha = clamp(fres * 0.8 + scan * 0.25, 0.1, 1.0);
    fragColor = vec4(u_color * (0.6 + 0.9 * fres + 0.3 * scan), alpha);
}"""),
        ("water_ripples", ["waveHeight", "u_time", "fragColor"], "Procedural animated water surface computing analytic/finite-diff normal perturbation from `float waveHeight(vec2 p, float t)` + Fresnel sky reflection",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform float u_time;
out vec4 fragColor;
float waveHeight(vec2 p, float t) {
    float h = sin(p.x * 10.0 + t * 2.0) * 0.03;
    h += cos(p.y * 12.0 - t * 1.7) * 0.025;
    h += sin((p.x + p.y) * 18.0 + t * 3.1) * 0.012;
    return h;
}
void main() {
    float e = 0.004;
    float h0 = waveHeight(v_uv, u_time);
    float hx = waveHeight(v_uv + vec2(e, 0.0), u_time);
    float hy = waveHeight(v_uv + vec2(0.0, e), u_time);
    vec3 n = normalize(vec3(h0 - hx, h0 - hy, e));
    vec3 l = normalize(vec3(0.4, 0.7, 0.6));
    float spec = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 40.0);
    vec3 col = mix(vec3(0.03, 0.22, 0.36), vec3(0.15, 0.55, 0.72), max(dot(n, l), 0.0)) + vec3(spec);
    fragColor = vec4(col, 1.0);
}"""),
        ("triplanar_mapping", ["triplanarSample", "u_tex", "fragColor"], "World-space triplanar texture blending shader implementing `vec3 triplanarSample(sampler2D tex, vec3 p, vec3 n, float scale)`",
         """#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_normal;
uniform sampler2D u_tex;
uniform float u_scale;
out vec4 fragColor;
vec3 triplanarSample(sampler2D tex, vec3 p, vec3 n, float scale) {
    vec3 w = pow(abs(normalize(n)), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    vec3 cx = texture(tex, p.yz * scale).rgb;
    vec3 cy = texture(tex, p.xz * scale).rgb;
    vec3 cz = texture(tex, p.xy * scale).rgb;
    return cx * w.x + cy * w.y + cz * w.z;
}
void main() {
    vec3 col = triplanarSample(u_tex, v_worldPos, v_normal, u_scale);
    fragColor = vec4(col, 1.0);
}"""),
        ("normal_map_tbn", ["u_normalMap", "u_lightDir", "fragColor"], "Tangent-space normal mapping fragment shader reconstructing world normal via TBN matrix (`in vec3 v_tangent; in vec3 v_bitangent; in vec3 v_normal;`)",
         """#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_tangent;
in vec3 v_bitangent;
in vec3 v_normal;
uniform sampler2D u_normalMap;
uniform vec3 u_lightDir;
out vec4 fragColor;
void main() {
    mat3 tbn = mat3(normalize(v_tangent), normalize(v_bitangent), normalize(v_normal));
    vec3 nTS = texture(u_normalMap, v_uv).xyz * 2.0 - 1.0;
    vec3 nWS = normalize(tbn * nTS);
    float diff = max(dot(nWS, normalize(u_lightDir)), 0.0);
    fragColor = vec4(vec3(0.2 + 0.8 * diff), 1.0);
}"""),
        ("exponential_fog", ["applyFog", "u_fogColor", "fragColor"], "Distance exponential-squared atmospheric fog shader implementing `vec3 applyFog(vec3 rgb, float dist, vec3 fogCol, float density)`",
         """#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_color;
uniform vec3 u_camPos;
uniform vec3 u_fogColor;
uniform float u_fogDensity;
out vec4 fragColor;
vec3 applyFog(vec3 rgb, float dist, vec3 fogCol, float density) {
    float f = exp(-pow(dist * density, 2.0));
    return mix(fogCol, rgb, clamp(f, 0.0, 1.0));
}
void main() {
    float d = length(v_worldPos - u_camPos);
    fragColor = vec4(applyFog(v_color, d, u_fogColor, u_fogDensity), 1.0);
}"""),
        ("checkerboard_aa", ["filteredChecker", "fragColor"], "Derivative-filtered anti-aliased procedural checkerboard using `fwidth` inside `float filteredChecker(vec2 uv)`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;
float filteredChecker(vec2 uv) {
    vec2 w = fwidth(uv) + 0.001;
    vec2 i = 2.0 * (abs(fract((uv - 0.5 * w) * 0.5) - 0.5) - abs(fract((uv + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}
void main() {
    float c = filteredChecker(v_uv * 12.0);
    fragColor = vec4(mix(vec3(0.15), vec3(0.9), c), 1.0);
}"""),
        ("lava_emissive", ["hash21", "blackbody", "fragColor"], "Procedural molten lava shader mapping animated noise to a `vec3 blackbody(float t)` emissive palette",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
float hash21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1,0)), f.x), mix(hash21(i + vec2(0,1)), hash21(i + vec2(1,1)), f.x), f.y);
}
vec3 blackbody(float t) {
    t = clamp(t, 0.0, 1.0);
    return vec3(smoothstep(0.0, 0.5, t), smoothstep(0.35, 0.85, t), smoothstep(0.7, 1.0, t));
}
void main() {
    vec2 uv = gl_FragCoord.xy / max(u_resolution.y, 1.0) * 6.0;
    float n = 0.6 * noise(uv + vec2(u_time * 0.2)) + 0.4 * noise(uv * 2.3 - vec2(0.0, u_time * 0.35));
    fragColor = vec4(blackbody(n), 1.0);
}"""),
        ("starfield_parallax", ["starLayer", "u_time", "fragColor"], "Multi-layer 2D parallax starfield shader implementing `vec3 starLayer(vec2 uv)` over 3 depth planes",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
float hash21(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 starLayer(vec2 uv) {
    vec2 id = floor(uv), f = fract(uv) - 0.5;
    float h = hash21(id);
    vec2 pos = vec2(h - 0.5, fract(h * 34.5) - 0.5) * 0.7;
    float d = length(f - pos);
    float bright = smoothstep(0.12, 0.01, d) * step(0.65, h);
    return vec3(0.8 + 0.2 * sin(h * 6.28), 0.85, 1.0) * bright;
}
void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / max(u_resolution.y, 1.0);
    vec3 col = vec3(0.01, 0.02, 0.05);
    for (int i = 1; i <= 3; i++) {
        float sc = float(i) * 5.0;
        col += starLayer(uv * sc + vec2(u_time * 0.1 * float(i), 0.0));
    }
    fragColor = vec4(col, 1.0);
}"""),
        ("sky_gradient_sun", ["u_sunDir", "u_resolution", "fragColor"], "Procedural atmospheric sky dome with Rayleigh-like horizon gradient and glowing solar disc along `uniform vec3 u_sunDir;`",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform vec3 u_sunDir;
out vec4 fragColor;
void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / max(u_resolution.y, 1.0);
    vec3 rd = normalize(vec3(uv, -1.2));
    float h = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky = mix(vec3(0.85, 0.62, 0.48), vec3(0.12, 0.34, 0.72), pow(h, 0.6));
    float sunAmt = max(dot(rd, normalize(u_sunDir)), 0.0);
    sky += vec3(1.0, 0.88, 0.65) * (pow(sunAmt, 16.0) * 0.35 + smoothstep(0.996, 0.999, sunAmt));
    fragColor = vec4(sky, 1.0);
}"""),
        ("dissolve_burn", ["u_dissolve", "u_noiseTex", "fragColor"], "Noise-driven alpha dissolve effect with glowing orange burn edge controlled by `uniform float u_dissolve;`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_albedoTex;
uniform sampler2D u_noiseTex;
uniform float u_dissolve;
out vec4 fragColor;
void main() {
    float n = texture(u_noiseTex, v_uv).r;
    if (n < u_dissolve) discard;
    vec3 base = texture(u_albedoTex, v_uv).rgb;
    float edge = 1.0 - smoothstep(0.0, 0.06, n - u_dissolve);
    vec3 col = mix(base, vec3(1.0, 0.38, 0.05) * 2.0, edge);
    fragColor = vec4(col, 1.0);
}"""),
        ("aurora_ribbons", ["u_time", "u_resolution", "fragColor"], "Procedural northern lights aurora ribbons in night sky using layered sine-warped vertical bands",
         """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / max(u_resolution, vec2(1.0));
    vec3 col = mix(vec3(0.01, 0.03, 0.08), vec3(0.03, 0.07, 0.16), uv.y);
    for (int i = 0; i < 4; i++) {
        float fi = float(i);
        float wave = 0.45 + 0.14 * sin(uv.x * (4.0 + fi) + u_time * (0.4 + 0.15 * fi) + fi);
        float band = exp(-abs(uv.y - wave) * 14.0);
        vec3 c = mix(vec3(0.1, 0.95, 0.55), vec3(0.45, 0.25, 0.95), fi / 3.0);
        col += c * band * 0.35;
    }
    fragColor = vec4(col, 1.0);
}"""),
        ("crt_retro", ["u_tex", "barrelDistort", "fragColor"], "Retro CRT monitor post-process with `vec2 barrelDistort(vec2 uv, float k)`, scanlines, and phosphor mask",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_resolution;
out vec4 fragColor;
vec2 barrelDistort(vec2 uv, float k) {
    vec2 c = uv * 2.0 - 1.0;
    c *= 1.0 + k * dot(c, c);
    return c * 0.5 + 0.5;
}
void main() {
    vec2 uv = barrelDistort(v_uv, 0.16);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec3 col = texture(u_tex, uv).rgb;
    float scan = 0.85 + 0.15 * sin(uv.y * u_resolution.y * 3.14159);
    fragColor = vec4(col * scan, 1.0);
}"""),
        ("ssao_hemisphere_weight", ["calcOcclusionWeight", "u_depthTex", "fragColor"], "Screen-space range-checked ambient occlusion weight helper `float calcOcclusionWeight(float sampleDepth, float fragDepth, float radius)` over `u_depthTex`",
         """#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_depthTex;
uniform float u_radius;
out vec4 fragColor;
float calcOcclusionWeight(float sampleDepth, float fragDepth, float radius) {
    float rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(fragDepth - sampleDepth), 1e-4));
    return (sampleDepth < fragDepth - 0.002 ? 1.0 : 0.0) * rangeCheck;
}
void main() {
    float d0 = texture(u_depthTex, v_uv).r;
    float occ = 0.0;
    for (int i = 0; i < 8; i++) {
        float ang = float(i) * 0.785398;
        vec2 off = vec2(cos(ang), sin(ang)) * u_radius;
        occ += calcOcclusionWeight(texture(u_depthTex, v_uv + off).r, d0, u_radius);
    }
    float ao = 1.0 - occ / 8.0;
    fragColor = vec4(vec3(ao), 1.0);
}"""),
        ("shadow_pcf", ["sampleShadowPCF", "u_shadowMap", "fragColor"], "3x3 Percentage-Closer Filtering (PCF) shadow map sampler implementing `float sampleShadowPCF(sampler2D map, vec3 projCoords, float bias)`",
         """#version 300 es
precision highp float;
in vec4 v_lightSpacePos;
uniform sampler2D u_shadowMap;
uniform vec2 u_shadowTexel;
out vec4 fragColor;
float sampleShadowPCF(sampler2D map, vec3 projCoords, float bias) {
    float shadow = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float pcf = texture(map, projCoords.xy + vec2(float(x), float(y)) * u_shadowTexel).r;
            shadow += (projCoords.z - bias > pcf) ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}
void main() {
    vec3 proj = (v_lightSpacePos.xyz / max(v_lightSpacePos.w, 1e-5)) * 0.5 + 0.5;
    float s = sampleShadowPCF(u_shadowMap, proj, 0.003);
    fragColor = vec4(vec3(1.0 - 0.7 * s), 1.0);
}"""),
        ("iridescent_soap", ["thinFilmColor", "fragColor"], "Thin-film interference iridescent shader implementing `vec3 thinFilmColor(float ndv, float thickness)` for soap bubbles / metallic coatings",
         """#version 300 es
precision highp float;
in vec3 v_normal;
in vec3 v_viewDir;
uniform float u_thickness;
out vec4 fragColor;
vec3 thinFilmColor(float ndv, float thickness) {
    float phase = thickness * max(ndv, 0.05) * 6.28318;
    return 0.5 + 0.5 * cos(phase + vec3(0.0, 2.094, 4.188));
}
void main() {
    float ndv = clamp(dot(normalize(v_normal), normalize(v_viewDir)), 0.0, 1.0);
    vec3 irid = thinFilmColor(ndv, u_thickness);
    float fres = pow(1.0 - ndv, 3.0);
    fragColor = vec4(mix(vec3(0.08), irid, 0.35 + 0.65 * fres), 1.0);
}"""),
    ]
    for slug, syms, desc, ref in frag_effects:
        prompt = (
            f"Write a GLSL ES 3.00 fragment shader (`#version 300 es`, `precision highp float;`) for {desc}.\n"
            f"Must declare and use all required identifiers: {', '.join(f'`{s}`' for s in syms)}."
        )
        specs.append({
            "task_id": f"glsl/frag_{slug}",
            "stage": "frag",
            "prompt": prompt,
            "required_symbols": syms,
            "min_lines": 10,
            "ref": ref,
        })

    # Family C: 3D Vertex Shaders (18 tasks)
    vert_effects = [
        ("mvp_basic", ["u_model", "u_view", "u_proj", "gl_Position"], "standard MVP vertex transformation outputting world position and normal via `mat3(u_model)`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_worldPos;
out vec3 v_normal;
void main() {
    vec4 wp = u_model * vec4(a_position, 1.0);
    v_worldPos = wp.xyz;
    v_normal = normalize(mat3(u_model) * a_normal);
    gl_Position = u_proj * u_view * wp;
}"""),
        ("gerstner_wave", ["u_time", "gerstnerWave", "gl_Position"], "Gerstner ocean wave vertex displacement implementing `vec3 gerstnerWave(vec3 p, float t)`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform mat4 u_mvp;
uniform float u_time;
out float v_height;
vec3 gerstnerWave(vec3 p, float t) {
    float phase = p.x * 1.4 + p.z * 0.9 - t * 2.2;
    return vec3(p.x + 0.12 * cos(phase), p.y + 0.25 * sin(phase), p.z + 0.08 * cos(phase));
}
void main() {
    vec3 displaced = gerstnerWave(a_position, u_time);
    v_height = displaced.y;
    gl_Position = u_mvp * vec4(displaced, 1.0);
}"""),
        ("wind_foliage", ["u_time", "u_windDir", "gl_Position"], "Procedural wind-swaying tree/grass vertex shader scaling bend amplitude by vertex height `a_position.y`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform mat4 u_mvp;
uniform float u_time;
uniform vec2 u_windDir;
out float v_sway;
void main() {
    float mask = max(a_position.y, 0.0);
    float sway = sin(u_time * 2.5 + a_position.x * 0.7 + a_position.z * 0.5) * 0.15 * mask * mask;
    vec3 pos = a_position + vec3(u_windDir.x * sway, 0.0, u_windDir.y * sway);
    v_sway = sway;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
        ("instanced_mesh", ["a_instanceOffset", "a_instanceScale", "gl_Position"], "GPU-instanced vertex shader transforming per-instance offset `a_instanceOffset` and scale `a_instanceScale`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_instanceOffset;
layout(location = 2) in float a_instanceScale;
uniform mat4 u_viewProj;
out vec3 v_worldPos;
void main() {
    vec3 wp = a_position * a_instanceScale + a_instanceOffset;
    v_worldPos = wp;
    gl_Position = u_viewProj * vec4(wp, 1.0);
}"""),
        ("billboard_sprite", ["u_camRight", "u_camUp", "gl_Position"], "Camera-facing cylindrical/spherical billboard sprite vertex shader using `u_camRight` and `u_camUp`",
         """#version 300 es
layout(location = 0) in vec2 a_quadPos;
uniform vec3 u_center;
uniform vec2 u_size;
uniform vec3 u_camRight;
uniform vec3 u_camUp;
uniform mat4 u_viewProj;
out vec2 v_uv;
void main() {
    vec3 wp = u_center + u_camRight * (a_quadPos.x * u_size.x) + u_camUp * (a_quadPos.y * u_size.y);
    v_uv = a_quadPos + 0.5;
    gl_Position = u_viewProj * vec4(wp, 1.0);
}"""),
        ("morph_target", ["a_posA", "a_posB", "u_morphWeight", "gl_Position"], "Blendshape morph-target vertex shader interpolating `a_posA` and `a_posB` by `u_morphWeight`",
         """#version 300 es
layout(location = 0) in vec3 a_posA;
layout(location = 1) in vec3 a_posB;
uniform float u_morphWeight;
uniform mat4 u_mvp;
out float v_blend;
void main() {
    float w = clamp(u_morphWeight, 0.0, 1.0);
    vec3 pos = mix(a_posA, a_posB, w);
    v_blend = w;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
        ("normal_extrude_outline", ["a_normal", "u_outlineWidth", "gl_Position"], "Inverted-hull outline vertex shader extruding vertices along `a_normal` by `u_outlineWidth`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
uniform float u_outlineWidth;
uniform mat4 u_mvp;
out vec3 v_normal;
void main() {
    vec3 pos = a_position + normalize(a_normal) * u_outlineWidth;
    v_normal = a_normal;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
        ("quat_skin_rotate", ["rotateByQuat", "u_quat", "gl_Position"], "Quaternion vertex rotation implementing `vec3 rotateByQuat(vec3 v, vec4 q)`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform vec4 u_quat;
uniform mat4 u_viewProj;
out vec3 v_pos;
vec3 rotateByQuat(vec3 v, vec4 q) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
void main() {
    vec3 rp = rotateByQuat(a_position, normalize(u_quat));
    v_pos = rp;
    gl_Position = u_viewProj * vec4(rp, 1.0);
}"""),
        ("heightmap_terrain", ["u_heightMap", "u_heightScale", "gl_Position"], "Heightmap terrain displacement vertex shader sampling `u_heightMap` at `a_uv`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec2 a_uv;
uniform sampler2D u_heightMap;
uniform float u_heightScale;
uniform mat4 u_mvp;
out vec2 v_uv;
out float v_elev;
void main() {
    float h = texture(u_heightMap, a_uv).r * u_heightScale;
    vec3 pos = vec3(a_position.x, a_position.y + h, a_position.z);
    v_uv = a_uv;
    v_elev = h;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
        ("twist_deform", ["u_twistAngle", "gl_Position"], "Y-axis procedural twist deformation vertex shader rotating `(x, z)` proportionally to `a_position.y * u_twistAngle`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform float u_twistAngle;
uniform mat4 u_mvp;
out vec3 v_pos;
void main() {
    float ang = a_position.y * u_twistAngle;
    float c = cos(ang), s = sin(ang);
    vec3 pos = vec3(c * a_position.x - s * a_position.z, a_position.y, s * a_position.x + c * a_position.z);
    v_pos = pos;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
        ("spherical_bend", ["u_bendRadius", "gl_Position"], "Planetary curvature world-bend vertex shader curving distant vertices downward by `dist^2 / (2 * u_bendRadius)`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform mat4 u_model;
uniform mat4 u_viewProj;
uniform vec3 u_camPos;
uniform float u_bendRadius;
out vec3 v_worldPos;
void main() {
    vec4 wp = u_model * vec4(a_position, 1.0);
    vec2 d = wp.xz - u_camPos.xz;
    wp.y -= dot(d, d) / max(2.0 * u_bendRadius, 1.0);
    v_worldPos = wp.xyz;
    gl_Position = u_viewProj * wp;
}"""),
        ("shadow_pass", ["u_lightViewProj", "u_model", "gl_Position"], "Depth-only directional shadow-map pass vertex shader transforming into light clip space",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform mat4 u_model;
uniform mat4 u_lightViewProj;
out float v_depth;
void main() {
    vec4 lp = u_lightViewProj * u_model * vec4(a_position, 1.0);
    v_depth = lp.z / max(lp.w, 1e-5);
    gl_Position = lp;
}"""),
        ("fullscreen_triangle", ["gl_VertexID", "v_uv", "gl_Position"], "Attribute-less fullscreen post-process triangle vertex shader generating `v_uv` and `gl_Position` purely from `gl_VertexID`",
         """#version 300 es
out vec2 v_uv;
void main() {
    vec2 pos = vec2(float((gl_VertexID & 1) << 2), float((gl_VertexID & 2) << 1)) - 1.0;
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}"""),
        ("skybox_cubemap", ["u_view", "u_proj", "v_dir", "gl_Position"], "Infinite skybox vertex shader stripping translation via `mat4(mat3(u_view))` and setting `gl_Position = pos.xyww`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_dir;
void main() {
    v_dir = a_position;
    vec4 clip = u_proj * mat4(mat3(u_view)) * vec4(a_position, 1.0);
    gl_Position = clip.xyww;
}"""),
        ("tbn_basis", ["a_tangent", "v_bitangent", "gl_Position"], "Normal-mapping vertex shader computing orthonormal world-space T, B, N vectors (`v_tangent`, `v_bitangent`, `v_normal`)",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec4 a_tangent;
uniform mat4 u_model;
uniform mat4 u_viewProj;
out vec3 v_tangent;
out vec3 v_bitangent;
out vec3 v_normal;
void main() {
    mat3 m3 = mat3(u_model);
    vec3 N = normalize(m3 * a_normal);
    vec3 T = normalize(m3 * a_tangent.xyz);
    T = normalize(T - dot(T, N) * N);
    v_tangent = T;
    v_normal = N;
    v_bitangent = cross(N, T) * a_tangent.w;
    gl_Position = u_viewProj * u_model * vec4(a_position, 1.0);
}"""),
        ("skinned_2bone", ["a_boneWeights", "u_bone0", "u_bone1", "gl_Position"], "Linear-blend 2-bone skeletal skinning vertex shader blending `u_bone0` and `u_bone1` by `a_boneWeights`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec2 a_boneWeights;
uniform mat4 u_bone0;
uniform mat4 u_bone1;
uniform mat4 u_viewProj;
out vec3 v_worldPos;
void main() {
    mat4 skin = u_bone0 * a_boneWeights.x + u_bone1 * a_boneWeights.y;
    vec4 wp = skin * vec4(a_position, 1.0);
    v_worldPos = wp.xyz;
    gl_Position = u_viewProj * wp;
}"""),
        ("ribbon_trail", ["a_side", "u_width", "gl_Position"], "3D camera-aligned ribbon trail vertex shader expanding along `cross(tangent, viewDir)` using `a_side` and `u_width`",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_tangent;
layout(location = 2) in float a_side;
uniform vec3 u_camPos;
uniform float u_width;
uniform mat4 u_viewProj;
out float v_side;
void main() {
    vec3 viewDir = normalize(u_camPos - a_position);
    vec3 right = normalize(cross(normalize(a_tangent), viewDir));
    vec3 wp = a_position + right * (a_side * u_width);
    v_side = a_side;
    gl_Position = u_viewProj * vec4(wp, 1.0);
}"""),
        ("ripple_flag", ["u_time", "a_uv", "gl_Position"], "Waving cloth flag vertex shader pinning left edge (`a_uv.x == 0`) and displacing Z with traveling sine waves",
         """#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec2 a_uv;
uniform float u_time;
uniform mat4 u_mvp;
out vec2 v_uv;
void main() {
    float amp = a_uv.x * 0.25;
    float dz = sin(a_uv.x * 9.0 - u_time * 4.5 + a_uv.y * 2.0) * amp;
    vec3 pos = a_position + vec3(0.0, 0.0, dz);
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(pos, 1.0);
}"""),
    ]
    for slug, syms, desc, ref in vert_effects:
        prompt = (
            f"Write a GLSL ES 3.00 vertex shader (`#version 300 es`) implementing {desc}.\n"
            f"Must declare and use all required identifiers: {', '.join(f'`{s}`' for s in syms)}."
        )
        specs.append({
            "task_id": f"glsl/vert_{slug}",
            "stage": "vert",
            "prompt": prompt,
            "required_symbols": syms,
            "min_lines": 6,
            "ref": ref,
        })

    # Self-verify 100% of reference shaders via glslangValidator!
    verified: List[Dict[str, Any]] = []
    for sp in specs:
        task = {
            "task_id": sp["task_id"],
            "source": "glsl_shader",
            "domain": "glsl_shader",
            "stage": sp["stage"],
            "reasoning_effort": "low",
            "system_prompt": GLSL_SYS,
            "prompt": sp["prompt"],
            "required_symbols": sp["required_symbols"],
            "min_lines": sp["min_lines"],
        }
        vr = verify_matilda_task(task, f"```glsl\n{sp['ref']}\n```")
        assert vr.passed, f"GLSL ref failed {sp['task_id']}: {vr.error}"
        verified.append(task)

    rng = random.Random(501)
    rng.shuffle(verified)
    return verified[:40], verified[40:60]


# ---------------------------------------------------------------------------
# 2. 60 Deterministic Rust Systems & 3D Math Tasks (40 train / 20 val)
# ---------------------------------------------------------------------------
def build_rust_tasks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw: List[Tuple[str, str, str, str]] = [
        ("vec3_cross_norm", "Implement `pub fn cross_normalized(a: [f64; 3], b: [f64; 3]) -> Option<[f64; 3]>` returning the unit cross product of `a` and `b`, or `None` if its magnitude is `< 1e-12`.",
         "pub fn cross_normalized(a: [f64; 3], b: [f64; 3]) -> Option<[f64; 3]> { let c = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; let n = (c[0]*c[0]+c[1]*c[1]+c[2]*c[2]).sqrt(); if n < 1e-12 { None } else { Some([c[0]/n, c[1]/n, c[2]/n]) } }",
         "let c = cross_normalized([1.0,0.0,0.0],[0.0,2.0,0.0]).unwrap(); assert!((c[2]-1.0).abs()<1e-9); assert!(cross_normalized([1.0,2.0,3.0],[2.0,4.0,6.0]).is_none());"),
        ("quat_mul", "Implement `pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4]` multiplying two quaternions in `[w, x, y, z]` order.",
         "pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] { [a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2], a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]] }",
         "let q = quat_mul([0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0]); assert!((q[3]-1.0).abs()<1e-9 && q[0].abs()<1e-9);"),
        ("quat_rotate_vec", "Implement `pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3]` rotating 3D vector `v` by unit quaternion `q = [w, x, y, z]`.",
         "pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] { let (w,x,y,z) = (q[0],q[1],q[2],q[3]); let tx = 2.0*(y*v[2]-z*v[1]); let ty = 2.0*(z*v[0]-x*v[2]); let tz = 2.0*(x*v[1]-y*v[0]); [v[0]+w*tx+(y*tz-z*ty), v[1]+w*ty+(z*tx-x*tz), v[2]+w*tz+(x*ty-y*tx)] }",
         "let s = std::f64::consts::FRAC_1_SQRT_2; let r = quat_rotate([s,0.0,0.0,s],[1.0,0.0,0.0]); assert!(r[0].abs()<1e-9 && (r[1]-1.0).abs()<1e-9 && r[2].abs()<1e-9);"),
        ("ray_sphere", "Implement `pub fn ray_sphere_hit(ro: [f64; 3], rd: [f64; 3], center: [f64; 3], radius: f64) -> Option<f64>` returning the smallest non-negative `t >= 0.0` where `ro + t * rd` hits the sphere (`rd` is unit length).",
         "pub fn ray_sphere_hit(ro: [f64; 3], rd: [f64; 3], c: [f64; 3], r: f64) -> Option<f64> { let oc = [ro[0]-c[0], ro[1]-c[1], ro[2]-c[2]]; let b = oc[0]*rd[0]+oc[1]*rd[1]+oc[2]*rd[2]; let cc = oc[0]*oc[0]+oc[1]*oc[1]+oc[2]*oc[2]-r*r; let disc = b*b - cc; if disc < 0.0 { return None; } let sq = disc.sqrt(); let t0 = -b - sq; if t0 >= 0.0 { return Some(t0); } let t1 = -b + sq; if t1 >= 0.0 { Some(t1) } else { None } }",
         "assert!((ray_sphere_hit([0.0,0.0,-5.0],[0.0,0.0,1.0],[0.0,0.0,0.0],1.0).unwrap() - 4.0).abs() < 1e-9); assert!(ray_sphere_hit([0.0,3.0,-5.0],[0.0,0.0,1.0],[0.0,0.0,0.0],1.0).is_none());"),
        ("aabb_overlap", "Implement `pub fn aabb_intersect_vol(a_min: [f64; 3], a_max: [f64; 3], b_min: [f64; 3], b_max: [f64; 3]) -> f64` returning the overlapping volume of two 3D axis-aligned bounding boxes (0.0 if disjoint).",
         "pub fn aabb_intersect_vol(a0: [f64; 3], a1: [f64; 3], b0: [f64; 3], b1: [f64; 3]) -> f64 { let mut v = 1.0; for i in 0..3 { let d = a1[i].min(b1[i]) - a0[i].max(b0[i]); if d <= 0.0 { return 0.0; } v *= d; } v }",
         "assert!((aabb_intersect_vol([0.0,0.0,0.0],[2.0,2.0,2.0],[1.0,1.0,1.0],[3.0,3.0,3.0]) - 1.0).abs() < 1e-9); assert_eq!(aabb_intersect_vol([0.0;3],[1.0;3],[2.0;3],[3.0;3]), 0.0);"),
        ("tri_area_3d", "Implement `pub fn triangle_area_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64` returning the exact area of a 3D triangle.",
         "pub fn triangle_area_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 { let u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]]; let v=[c[0]-a[0],c[1]-a[1],c[2]-a[2]]; let cr=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]; 0.5*(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]).sqrt() }",
         "assert!((triangle_area_3d([0.0,0.0,0.0],[3.0,0.0,0.0],[0.0,4.0,0.0]) - 6.0).abs() < 1e-9);"),
        ("mat3_det", "Implement `pub fn mat3_det(m: [[f64; 3]; 3]) -> f64` computing the determinant of a 3x3 matrix.",
         "pub fn mat3_det(m: [[f64; 3]; 3]) -> f64 { m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]) }",
         "assert!((mat3_det([[1.0,2.0,3.0],[0.0,4.0,5.0],[1.0,0.0,6.0]]) - 22.0).abs() < 1e-9);"),
        ("point_plane_dist", "Implement `pub fn signed_point_plane_dist(p: [f64; 3], plane_pt: [f64; 3], normal: [f64; 3]) -> f64` returning signed distance from `p` to the plane (normalize `normal` internally).",
         "pub fn signed_point_plane_dist(p: [f64; 3], q: [f64; 3], n: [f64; 3]) -> f64 { let nl=(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).sqrt(); ((p[0]-q[0])*n[0]+(p[1]-q[1])*n[1]+(p[2]-q[2])*n[2])/nl }",
         "assert!((signed_point_plane_dist([1.0,5.0,2.0],[0.0,2.0,0.0],[0.0,3.0,0.0]) - 3.0).abs() < 1e-9);"),
        ("barycentric_2d", "Implement `pub fn barycentric_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 3]>` returning `[u, v, w]` such that `p = u*a + v*b + w*c` and `u+v+w = 1`, or `None` if degenerate.",
         "pub fn barycentric_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 3]> { let v0=[b[0]-a[0],b[1]-a[1]]; let v1=[c[0]-a[0],c[1]-a[1]]; let v2=[p[0]-a[0],p[1]-a[1]]; let d=v0[0]*v1[1]-v1[0]*v0[1]; if d.abs()<1e-12 { return None; } let v=(v2[0]*v1[1]-v1[0]*v2[1])/d; let w=(v0[0]*v2[1]-v2[0]*v0[1])/d; Some([1.0-v-w, v, w]) }",
         "let bc = barycentric_2d([1.0,1.0],[0.0,0.0],[3.0,0.0],[0.0,3.0]).unwrap(); assert!((bc[0]-1.0/3.0).abs()<1e-9 && (bc[1]-1.0/3.0).abs()<1e-9);"),
        ("slerp_vec", "Implement `pub fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3]` with `t` clamped to `[0.0, 1.0]`.",
         "pub fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] { let t = t.clamp(0.0, 1.0); [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t] }",
         "assert_eq!(lerp3([0.0,2.0,4.0],[10.0,6.0,8.0],0.5), [5.0,4.0,6.0]); assert_eq!(lerp3([0.0;3],[1.0;3],2.0), [1.0;3]);"),
        ("merge_intervals", "Implement `pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)>` merging all overlapping or touching closed intervals `[a, b]` and returning them sorted.",
         "pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> { if ivs.is_empty() { return vec![]; } ivs.sort_unstable(); let mut out = vec![ivs[0]]; for (s,e) in ivs.into_iter().skip(1) { let last = out.last_mut().unwrap(); if s <= last.1 { last.1 = last.1.max(e); } else { out.push((s,e)); } } out }",
         "assert_eq!(merge_intervals(vec![(5,7),(1,3),(2,5),(10,12)]), vec![(1,7),(10,12)]); assert_eq!(merge_intervals(vec![]), vec![]);"),
        ("rle_encode", "Implement `pub fn rle_encode(s: &str) -> Vec<(char, usize)>` performing run-length encoding on Unicode chars.",
         "pub fn rle_encode(s: &str) -> Vec<(char, usize)> { let mut out: Vec<(char, usize)> = vec![]; for ch in s.chars() { if let Some(last) = out.last_mut() { if last.0 == ch { last.1 += 1; continue; } } out.push((ch, 1)); } out }",
         "assert_eq!(rle_encode(\"aaabbc\"), vec![('a',3),('b',2),('c',1)]); assert_eq!(rle_encode(\"\"), vec![]);"),
        ("rle_decode", "Implement `pub fn rle_decode(runs: &[(char, usize)]) -> String` expanding run-length pairs back into a `String`.",
         "pub fn rle_decode(runs: &[(char, usize)]) -> String { let mut s = String::new(); for &(c, n) in runs { for _ in 0..n { s.push(c); } } s }",
         "assert_eq!(rle_decode(&[('x',3),('y',0),('z',2)]), \"xxxzz\");"),
        ("balanced_brackets", "Implement `pub fn is_balanced(s: &str) -> bool` checking whether `()`, `[]`, and `{}` brackets in `s` are properly balanced (ignoring non-bracket chars).",
         "pub fn is_balanced(s: &str) -> bool { let mut st = vec![]; for c in s.chars() { match c { '(' => st.push(')'), '[' => st.push(']'), '{' => st.push('}'), ')' | ']' | '}' => if st.pop() != Some(c) { return false; }, _ => {} } } st.is_empty() }",
         "assert!(is_balanced(\"{a[b(c)]}\")); assert!(!is_balanced(\"{[}]\")); assert!(!is_balanced(\"(\"));"),
        ("binary_search_first", "Implement `pub fn lower_bound(arr: &[i64], target: i64) -> usize` returning the first index `i` where `arr[i] >= target` (or `arr.len()` if none).",
         "pub fn lower_bound(arr: &[i64], target: i64) -> usize { let (mut lo, mut hi) = (0, arr.len()); while lo < hi { let mid = lo + (hi - lo) / 2; if arr[mid] < target { lo = mid + 1; } else { hi = mid; } } lo }",
         "assert_eq!(lower_bound(&[1,2,2,2,5], 2), 1); assert_eq!(lower_bound(&[1,2,5], 9), 3); assert_eq!(lower_bound(&[], 0), 0);"),
        ("sieve_primes", "Implement `pub fn primes_up_to(n: usize) -> Vec<usize>` returning all prime numbers `<= n` in ascending order.",
         "pub fn primes_up_to(n: usize) -> Vec<usize> { if n < 2 { return vec![]; } let mut is_p = vec![true; n+1]; is_p[0]=false; is_p[1]=false; let mut i=2; while i*i<=n { if is_p[i] { let mut j=i*i; while j<=n { is_p[j]=false; j+=i; } } i+=1; } (2..=n).filter(|&x| is_p[x]).collect() }",
         "assert_eq!(primes_up_to(20), vec![2,3,5,7,11,13,17,19]); assert_eq!(primes_up_to(1), vec![]);"),
        ("edit_distance", "Implement `pub fn levenshtein(a: &str, b: &str) -> usize` computing the Levenshtein edit distance over Unicode chars.",
         "pub fn levenshtein(a: &str, b: &str) -> usize { let ca: Vec<char> = a.chars().collect(); let cb: Vec<char> = b.chars().collect(); let m = cb.len(); let mut dp: Vec<usize> = (0..=m).collect(); for (i, &x) in ca.iter().enumerate() { let mut prev = dp[0]; dp[0] = i + 1; for (j, &y) in cb.iter().enumerate() { let tmp = dp[j+1]; let cost = if x == y { 0 } else { 1 }; dp[j+1] = (dp[j+1]+1).min(dp[j]+1).min(prev+cost); prev = tmp; } } dp[m] }",
         "assert_eq!(levenshtein(\"kitten\",\"sitting\"), 3); assert_eq!(levenshtein(\"\",\"abc\"), 3);"),
        ("kadane_max_sub", "Implement `pub fn max_subarray_sum(nums: &[i64]) -> Option<i64>` returning the maximum sum of any non-empty contiguous subarray (`None` if empty).",
         "pub fn max_subarray_sum(nums: &[i64]) -> Option<i64> { let mut it = nums.iter().copied(); let first = it.next()?; let (mut cur, mut best) = (first, first); for x in it { cur = x.max(cur + x); best = best.max(cur); } Some(best) }",
         "assert_eq!(max_subarray_sum(&[-2,1,-3,4,-1,2,1,-5,4]), Some(6)); assert_eq!(max_subarray_sum(&[-5,-2,-8]), Some(-2)); assert_eq!(max_subarray_sum(&[]), None);"),
        ("topo_sort", "Implement `pub fn topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>` returning a valid topological ordering of nodes `0..n` (breaking ties by smallest node index), or `None` if a cycle exists.",
         "pub fn topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> { use std::collections::BinaryHeap; use std::cmp::Reverse; let mut adj = vec![vec![]; n]; let mut indeg = vec![0usize; n]; for &(u,v) in edges { adj[u].push(v); indeg[v]+=1; } let mut heap: BinaryHeap<Reverse<usize>> = (0..n).filter(|&i| indeg[i]==0).map(Reverse).collect(); let mut out = vec![]; while let Some(Reverse(u)) = heap.pop() { out.push(u); for &v in &adj[u] { indeg[v]-=1; if indeg[v]==0 { heap.push(Reverse(v)); } } } if out.len()==n { Some(out) } else { None } }",
         "assert_eq!(topo_sort(4, &[(0,1),(0,2),(1,3),(2,3)]), Some(vec![0,1,2,3])); assert_eq!(topo_sort(2, &[(0,1),(1,0)]), None);"),
        ("dijkstra_sp", "Implement `pub fn shortest_path(n: usize, edges: &[(usize, usize, u64)], src: usize, dst: usize) -> Option<u64>` computing the shortest directed path distance from `src` to `dst`.",
         "pub fn shortest_path(n: usize, edges: &[(usize, usize, u64)], src: usize, dst: usize) -> Option<u64> { use std::collections::BinaryHeap; use std::cmp::Reverse; let mut adj = vec![vec![]; n]; for &(u,v,w) in edges { adj[u].push((v,w)); } let mut dist = vec![u64::MAX; n]; dist[src]=0; let mut pq = BinaryHeap::new(); pq.push(Reverse((0u64, src))); while let Some(Reverse((d,u))) = pq.pop() { if d > dist[u] { continue; } if u == dst { return Some(d); } for &(v,w) in &adj[u] { let nd = d.saturating_add(w); if nd < dist[v] { dist[v]=nd; pq.push(Reverse((nd,v))); } } } None }",
         "assert_eq!(shortest_path(4, &[(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0, 3), Some(4)); assert_eq!(shortest_path(3, &[(0,1,5)], 0, 2), None);"),
        ("ring_buffer", "Implement `pub struct RingBuf<T>` with `pub fn new(cap: usize) -> Self`, `pub fn push(&mut self, v: T) -> bool` (returns false if full), `pub fn pop(&mut self) -> Option<T>`, and `pub fn len(&self) -> usize`.",
         "pub struct RingBuf<T> { buf: Vec<Option<T>>, head: usize, len: usize, cap: usize } impl<T> RingBuf<T> { pub fn new(cap: usize) -> Self { let mut buf = Vec::with_capacity(cap); for _ in 0..cap { buf.push(None); } Self { buf, head: 0, len: 0, cap } } pub fn push(&mut self, v: T) -> bool { if self.len == self.cap { return false; } let idx = (self.head + self.len) % self.cap; self.buf[idx] = Some(v); self.len += 1; true } pub fn pop(&mut self) -> Option<T> { if self.len == 0 { return None; } let v = self.buf[self.head].take(); self.head = (self.head + 1) % self.cap; self.len -= 1; v } pub fn len(&self) -> usize { self.len } }",
         "let mut rb = RingBuf::new(2); assert!(rb.push(10)); assert!(rb.push(20)); assert!(!rb.push(30)); assert_eq!(rb.pop(), Some(10)); assert!(rb.push(30)); assert_eq!(rb.len(), 2); assert_eq!(rb.pop(), Some(20)); assert_eq!(rb.pop(), Some(30));"),
        ("mat_transpose", "Implement `pub fn transpose(m: &[Vec<i64>]) -> Vec<Vec<i64>>` transposing a rectangular matrix (empty input returns empty).",
         "pub fn transpose(m: &[Vec<i64>]) -> Vec<Vec<i64>> { if m.is_empty() || m[0].is_empty() { return vec![]; } let (r, c) = (m.len(), m[0].len()); (0..c).map(|j| (0..r).map(|i| m[i][j]).collect()).collect() }",
         "assert_eq!(transpose(&[vec![1,2,3],vec![4,5,6]]), vec![vec![1,4],vec![2,5],vec![3,6]]);"),
        ("gcd_lcm", "Implement `pub fn gcd(a: u64, b: u64) -> u64` and `pub fn lcm(a: u64, b: u64) -> u64` (with `lcm(0, _) == 0`).",
         "pub fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = a % b; a = b; b = t; } a } pub fn lcm(a: u64, b: u64) -> u64 { if a == 0 || b == 0 { 0 } else { (a / gcd(a, b)) * b } }",
         "assert_eq!(gcd(48, 18), 6); assert_eq!(lcm(12, 18), 36); assert_eq!(lcm(0, 5), 0);"),
        ("lis_length", "Implement `pub fn lis_len(nums: &[i64]) -> usize` returning the length of the longest strictly increasing subsequence in O(n log n).",
         "pub fn lis_len(nums: &[i64]) -> usize { let mut tails: Vec<i64> = vec![]; for &x in nums { match tails.binary_search(&x) { Ok(_) => {}, Err(i) => if i == tails.len() { tails.push(x); } else { tails[i] = x; } } } tails.len() }",
         "assert_eq!(lis_len(&[10,9,2,5,3,7,101,18]), 4); assert_eq!(lis_len(&[7,7,7]), 1); assert_eq!(lis_len(&[]), 0);"),
        ("word_freq_top", "Implement `pub fn top_k_words(text: &str, k: usize) -> Vec<(String, usize)>` counting ASCII-lowercased alphabetic words sorted by descending frequency then lexicographically ascending.",
         "pub fn top_k_words(text: &str, k: usize) -> Vec<(String, usize)> { use std::collections::HashMap; let mut cnt: HashMap<String, usize> = HashMap::new(); for w in text.split(|c: char| !c.is_ascii_alphabetic()).filter(|s| !s.is_empty()) { *cnt.entry(w.to_ascii_lowercase()).or_insert(0) += 1; } let mut v: Vec<_> = cnt.into_iter().collect(); v.sort_by(|a,b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))); v.truncate(k); v }",
         "assert_eq!(top_k_words(\"Rust, rust! Go? go rust.\", 2), vec![(\"rust\".to_string(),3),(\"go\".to_string(),2)]);"),
        ("two_sum_sorted", "Implement `pub fn two_sum(nums: &[i64], target: i64) -> Option<(usize, usize)>` returning indices `(i, j)` with `i < j` and `nums[i] + nums[j] == target`.",
         "pub fn two_sum(nums: &[i64], target: i64) -> Option<(usize, usize)> { use std::collections::HashMap; let mut seen = HashMap::new(); for (j, &x) in nums.iter().enumerate() { if let Some(&i) = seen.get(&(target - x)) { return Some((i, j)); } seen.insert(x, j); } None }",
         "assert_eq!(two_sum(&[2,7,11,15], 9), Some((0,1))); assert_eq!(two_sum(&[1,2,3], 99), None);"),
        ("roman_to_int", "Implement `pub fn roman_to_int(s: &str) -> i32` converting a standard Roman numeral string into an integer.",
         "pub fn roman_to_int(s: &str) -> i32 { let val = |c| match c { 'I'=>1,'V'=>5,'X'=>10,'L'=>50,'C'=>100,'D'=>500,'M'=>1000,_=>0 }; let cs: Vec<i32> = s.chars().map(val).collect(); let mut total = 0; for i in 0..cs.len() { if i+1 < cs.len() && cs[i] < cs[i+1] { total -= cs[i]; } else { total += cs[i]; } } total }",
         "assert_eq!(roman_to_int(\"MCMXCIV\"), 1994); assert_eq!(roman_to_int(\"LVIII\"), 58);"),
        ("poly_horner", "Implement `pub fn eval_poly(coeffs: &[f64], x: f64) -> f64` evaluating `coeffs[0] + coeffs[1]*x + ... + coeffs[n]*x^n` using Horner's method.",
         "pub fn eval_poly(coeffs: &[f64], x: f64) -> f64 { coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c) }",
         "assert!((eval_poly(&[1.0, 2.0, 3.0], 2.0) - 17.0).abs() < 1e-9); assert_eq!(eval_poly(&[], 5.0), 0.0);"),
        ("rot_slice", "Implement `pub fn rotate_right<T: Clone>(slice: &[T], k: usize) -> Vec<T>` returning a new vector rotated right by `k` positions.",
         "pub fn rotate_right<T: Clone>(slice: &[T], k: usize) -> Vec<T> { let mut v = slice.to_vec(); if !v.is_empty() { let s = k % v.len(); v.rotate_right(s); } v }",
         "assert_eq!(rotate_right(&[1,2,3,4,5], 2), vec![4,5,1,2,3]); assert_eq!(rotate_right::<i32>(&[], 3), vec![]);"),
        ("bit_reverse32", "Implement `pub fn popcount_and_parity(x: u64) -> (u32, bool)` returning `(number_of_1_bits, is_odd_parity)`.",
         "pub fn popcount_and_parity(x: u64) -> (u32, bool) { let c = x.count_ones(); (c, c % 2 == 1) }",
         "assert_eq!(popcount_and_parity(0b10110), (3, true)); assert_eq!(popcount_and_parity(0), (0, false));"),
        ("sliding_max", "Implement `pub fn sliding_window_max(nums: &[i64], k: usize) -> Vec<i64>` returning the maximum of each contiguous window of size `k` in O(n).",
         "pub fn sliding_window_max(nums: &[i64], k: usize) -> Vec<i64> { use std::collections::VecDeque; if k == 0 || k > nums.len() { return vec![]; } let mut dq: VecDeque<usize> = VecDeque::new(); let mut out = vec![]; for i in 0..nums.len() { while let Some(&f) = dq.front() { if f + k <= i { dq.pop_front(); } else { break; } } while let Some(&b) = dq.back() { if nums[b] <= nums[i] { dq.pop_back(); } else { break; } } dq.push_back(i); if i + 1 >= k { out.push(nums[*dq.front().unwrap()]); } } out }",
         "assert_eq!(sliding_window_max(&[1,3,-1,-3,5,3,6,7], 3), vec![3,3,5,5,6,7]);"),
        ("dsu_components", "Implement `pub fn count_components(n: usize, edges: &[(usize, usize)]) -> usize` counting connected components in an undirected graph of `n` nodes.",
         "pub fn count_components(n: usize, edges: &[(usize, usize)]) -> usize { fn find(p: &mut [usize], mut x: usize) -> usize { while p[x] != x { p[x] = p[p[x]]; x = p[x]; } x } let mut p: Vec<usize> = (0..n).collect(); let mut c = n; for &(u,v) in edges { let (ru, rv) = (find(&mut p, u), find(&mut p, v)); if ru != rv { p[ru] = rv; c -= 1; } } c }",
         "assert_eq!(count_components(5, &[(0,1),(1,2),(3,4)]), 2); assert_eq!(count_components(4, &[]), 4);"),
        ("knapsack_01", "Implement `pub fn knapsack_01(weights: &[usize], values: &[u64], capacity: usize) -> u64` solving the 0/1 knapsack problem.",
         "pub fn knapsack_01(weights: &[usize], values: &[u64], cap: usize) -> u64 { let mut dp = vec![0u64; cap + 1]; for (&w, &v) in weights.iter().zip(values.iter()) { for c in (w..=cap).rev() { dp[c] = dp[c].max(dp[c - w] + v); } } dp[cap] }",
         "assert_eq!(knapsack_01(&[2,3,4,5], &[3,4,5,6], 5), 7);"),
        ("coin_change", "Implement `pub fn min_coins(coins: &[usize], amount: usize) -> Option<usize>` returning minimum number of coins summing to `amount`, or `None` if impossible.",
         "pub fn min_coins(coins: &[usize], amount: usize) -> Option<usize> { let inf = amount + 1; let mut dp = vec![inf; amount + 1]; dp[0] = 0; for a in 1..=amount { for &c in coins { if c <= a && dp[a - c] + 1 < dp[a] { dp[a] = dp[a - c] + 1; } } } if dp[amount] == inf { None } else { Some(dp[amount]) } }",
         "assert_eq!(min_coins(&[1,3,4], 6), Some(2)); assert_eq!(min_coins(&[2], 3), None);"),
        ("rpn_eval", "Implement `pub fn eval_rpn(tokens: &[&str]) -> Option<i64>` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/`; return `None` on division by zero or invalid stack).",
         "pub fn eval_rpn(tokens: &[&str]) -> Option<i64> { let mut st: Vec<i64> = vec![]; for &t in tokens { match t { \"+\"|\"-\"|\"*\"|\"/\" => { let b = st.pop()?; let a = st.pop()?; let r = match t { \"+\" => a+b, \"-\" => a-b, \"*\" => a*b, \"/\" => if b==0 { return None; } else { a/b }, _ => unreachable!() }; st.push(r); }, _ => st.push(t.parse().ok()?), } } if st.len() == 1 { st.pop() } else { None } }",
         "assert_eq!(eval_rpn(&[\"2\",\"1\",\"+\",\"3\",\"*\"]), Some(9)); assert_eq!(eval_rpn(&[\"4\",\"0\",\"/\"]), None);"),
        ("kth_largest", "Implement `pub fn kth_largest(nums: &[i64], k: usize) -> Option<i64>` returning the 1-indexed `k`-th largest element (`k == 0` or `k > nums.len()` returns `None`).",
         "pub fn kth_largest(nums: &[i64], k: usize) -> Option<i64> { if k == 0 || k > nums.len() { return None; } let mut v = nums.to_vec(); v.sort_unstable(); Some(v[v.len() - k]) }",
         "assert_eq!(kth_largest(&[3,2,1,5,6,4], 2), Some(5)); assert_eq!(kth_largest(&[1], 0), None);"),
        ("anagram_groups", "Implement `pub fn are_anagrams(a: &str, b: &str) -> bool` checking case-insensitive ASCII anagram equivalence (ignoring whitespace).",
         "pub fn are_anagrams(a: &str, b: &str) -> bool { let norm = |s: &str| { let mut v: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).map(|c| c.to_ascii_lowercase()).collect(); v.sort_unstable(); v }; norm(a) == norm(b) }",
         "assert!(are_anagrams(\"Listen\", \"Silent \")); assert!(!are_anagrams(\"abc\", \"abd\"));"),
        ("prefix_sum_2d", "Implement `pub fn rect_sum(grid: &[Vec<i64>], r1: usize, c1: usize, r2: usize, c2: usize) -> i64` returning the inclusive sum of rows `r1..=r2`, cols `c1..=c2`.",
         "pub fn rect_sum(grid: &[Vec<i64>], r1: usize, c1: usize, r2: usize, c2: usize) -> i64 { let mut s = 0; for r in r1..=r2 { for c in c1..=c2 { s += grid[r][c]; } } s }",
         "assert_eq!(rect_sum(&[vec![1,2,3],vec![4,5,6],vec![7,8,9]], 1, 1, 2, 2), 28);"),
        ("spiral_order", "Implement `pub fn spiral_order(m: &[Vec<i64>]) -> Vec<i64>` returning all elements of a matrix in clockwise spiral order.",
         "pub fn spiral_order(m: &[Vec<i64>]) -> Vec<i64> { if m.is_empty() || m[0].is_empty() { return vec![]; } let (mut top, mut bot) = (0isize, m.len() as isize - 1); let (mut left, mut right) = (0isize, m[0].len() as isize - 1); let mut out = vec![]; while top <= bot && left <= right { for c in left..=right { out.push(m[top as usize][c as usize]); } top += 1; for r in top..=bot { out.push(m[r as usize][right as usize]); } right -= 1; if top <= bot { for c in (left..=right).rev() { out.push(m[bot as usize][c as usize]); } bot -= 1; } if left <= right { for r in (top..=bot).rev() { out.push(m[r as usize][left as usize]); } left += 1; } } out }",
         "assert_eq!(spiral_order(&[vec![1,2,3],vec![4,5,6],vec![7,8,9]]), vec![1,2,3,6,9,8,7,4,5]);"),
        ("trie_prefix", "Implement `pub fn longest_common_prefix(strs: &[&str]) -> String` returning the longest common prefix across all strings.",
         "pub fn longest_common_prefix(strs: &[&str]) -> String { if strs.is_empty() { return String::new(); } let mut p: Vec<char> = strs[0].chars().collect(); for &s in &strs[1..] { let sc: Vec<char> = s.chars().collect(); let mut i = 0; while i < p.len() && i < sc.len() && p[i] == sc[i] { i += 1; } p.truncate(i); } p.into_iter().collect() }",
         "assert_eq!(longest_common_prefix(&[\"flower\",\"flow\",\"flight\"]), \"fl\"); assert_eq!(longest_common_prefix(&[]), \"\");"),
        ("hsv_to_rgb", "Implement `pub fn hsv_to_rgb(h_deg: f64, s: f64, v: f64) -> [f64; 3]` converting HSV (`h_deg` in `[0,360)`, `s,v` in `[0,1]`) to RGB in `[0,1]`.",
         "pub fn hsv_to_rgb(h_deg: f64, s: f64, v: f64) -> [f64; 3] { let h = ((h_deg % 360.0) + 360.0) % 360.0; let c = v * s; let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs()); let m = v - c; let (r,g,b) = if h < 60.0 {(c,x,0.0)} else if h < 120.0 {(x,c,0.0)} else if h < 180.0 {(0.0,c,x)} else if h < 240.0 {(0.0,x,c)} else if h < 300.0 {(x,0.0,c)} else {(c,0.0,x)}; [r+m,g+m,b+m] }",
         "let rgb = hsv_to_rgb(120.0, 1.0, 1.0); assert!(rgb[0].abs()<1e-9 && (rgb[1]-1.0).abs()<1e-9 && rgb[2].abs()<1e-9);"),
        ("bezier_cubic", "Implement `pub fn cubic_bezier(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2]` evaluating a 2D cubic Bezier curve at parameter `t`.",
         "pub fn cubic_bezier(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] { let u = 1.0 - t; let w0=u*u*u; let w1=3.0*u*u*t; let w2=3.0*u*t*t; let w3=t*t*t; [w0*p0[0]+w1*p1[0]+w2*p2[0]+w3*p3[0], w0*p0[1]+w1*p1[1]+w2*p2[1]+w3*p3[1]] }",
         "let p = cubic_bezier([0.0,0.0],[0.0,1.0],[1.0,1.0],[1.0,0.0],0.5); assert!((p[0]-0.5).abs()<1e-9 && (p[1]-0.75).abs()<1e-9);"),
        ("convex_hull_area", "Implement `pub fn polygon_area(pts: &[[f64; 2]]) -> f64` computing the unsigned area of a simple 2D polygon using the shoelace formula.",
         "pub fn polygon_area(pts: &[[f64; 2]]) -> f64 { if pts.len() < 3 { return 0.0; } let mut s = 0.0; for i in 0..pts.len() { let j = (i + 1) % pts.len(); s += pts[i][0]*pts[j][1] - pts[j][0]*pts[i][1]; } 0.5 * s.abs() }",
         "assert!((polygon_area(&[[0.0,0.0],[4.0,0.0],[4.0,3.0],[0.0,3.0]]) - 12.0).abs() < 1e-9);"),
        ("mat4_mul", "Implement `pub fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4]` performing standard 4x4 matrix multiplication.",
         "pub fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] { let mut c = [[0.0; 4]; 4]; for i in 0..4 { for j in 0..4 { for k in 0..4 { c[i][j] += a[i][k] * b[k][j]; } } } c }",
         "let id = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]; let t = [[1.,0.,0.,3.],[0.,1.,0.,4.],[0.,0.,1.,5.],[0.,0.,0.,1.]]; assert_eq!(mat4_mul(id, t), t);"),
        ("seg_dist_2d", "Implement `pub fn point_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64` returning the Euclidean distance from 2D point `p` to closed line segment `ab`.",
         "pub fn point_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 { let ab=[b[0]-a[0],b[1]-a[1]]; let ap=[p[0]-a[0],p[1]-a[1]]; let l2=ab[0]*ab[0]+ab[1]*ab[1]; let t = if l2 < 1e-12 { 0.0 } else { ((ap[0]*ab[0]+ap[1]*ab[1])/l2).clamp(0.0,1.0) }; let q=[a[0]+t*ab[0],a[1]+t*ab[1]]; ((p[0]-q[0]).powi(2)+(p[1]-q[1]).powi(2)).sqrt() }",
         "assert!((point_segment_dist([2.0,3.0],[0.0,0.0],[4.0,0.0]) - 3.0).abs() < 1e-9); assert!((point_segment_dist([5.0,0.0],[0.0,0.0],[2.0,0.0]) - 3.0).abs() < 1e-9);"),
        ("euler_to_quat", "Implement `pub fn euler_xyz_to_quat(rx: f64, ry: f64, rz: f64) -> [f64; 4]` converting intrinsic XYZ (or `Rz * Ry * Rx` extrinsic) Euler angles in radians to unit quaternion `[w, x, y, z]`.",
         "pub fn euler_xyz_to_quat(rx: f64, ry: f64, rz: f64) -> [f64; 4] { let (cx,sx)=((rx*0.5).cos(),(rx*0.5).sin()); let (cy,sy)=((ry*0.5).cos(),(ry*0.5).sin()); let (cz,sz)=((rz*0.5).cos(),(rz*0.5).sin()); [cz*cy*cx+sz*sy*sx, cz*cy*sx-sz*sy*cx, cz*sy*cx+sz*cy*sx, sz*cy*cx-cz*sy*sx] }",
         "let q = euler_xyz_to_quat(0.0, 0.0, std::f64::consts::FRAC_PI_2); let s = std::f64::consts::FRAC_1_SQRT_2; assert!((q[0]-s).abs()<1e-9 && (q[3]-s).abs()<1e-9);"),
        ("min_heap_sort", "Implement `pub fn merge_k_sorted(lists: &[Vec<i64>]) -> Vec<i64>` merging `k` ascending sorted vectors into one ascending vector.",
         "pub fn merge_k_sorted(lists: &[Vec<i64>]) -> Vec<i64> { use std::collections::BinaryHeap; use std::cmp::Reverse; let mut h = BinaryHeap::new(); for (li, l) in lists.iter().enumerate() { if !l.is_empty() { h.push(Reverse((l[0], li, 0))); } } let mut out = vec![]; while let Some(Reverse((v, li, idx))) = h.pop() { out.push(v); if idx + 1 < lists[li].len() { h.push(Reverse((lists[li][idx+1], li, idx+1))); } } out }",
         "assert_eq!(merge_k_sorted(&[vec![1,4,5],vec![1,3,4],vec![2,6]]), vec![1,1,2,3,4,4,5,6]);"),
        ("csv_split_quoted", "Implement `pub fn parse_csv_line(line: &str) -> Vec<String>` splitting a single CSV line handling double-quoted fields containing commas.",
         "pub fn parse_csv_line(line: &str) -> Vec<String> { let mut out = vec![]; let mut cur = String::new(); let mut in_q = false; for c in line.chars() { match c { '\"' => in_q = !in_q, ',' if !in_q => { out.push(std::mem::take(&mut cur)); }, _ => cur.push(c), } } out.push(cur); out }",
         "assert_eq!(parse_csv_line(\"a,\\\"b,c\\\",d\"), vec![\"a\",\"b,c\",\"d\"]);"),
        ("lru_sim", "Implement `pub fn lru_hits(cap: usize, keys: &[i64]) -> usize` returning the number of cache hits when processing `keys` through an LRU cache of capacity `cap`.",
         "pub fn lru_hits(cap: usize, keys: &[i64]) -> usize { if cap == 0 { return 0; } let mut order: Vec<i64> = vec![]; let mut hits = 0; for &k in keys { if let Some(pos) = order.iter().position(|&x| x == k) { hits += 1; order.remove(pos); order.push(k); } else { if order.len() == cap { order.remove(0); } order.push(k); } } hits }",
         "assert_eq!(lru_hits(2, &[1,2,1,3,2,1]), 1); assert_eq!(lru_hits(3, &[1,2,3,1,2]), 2);"),
        ("histogram_area", "Implement `pub fn largest_rectangle_area(heights: &[usize]) -> usize` finding the largest rectangular area in a histogram in O(n).",
         "pub fn largest_rectangle_area(heights: &[usize]) -> usize { let mut st: Vec<usize> = vec![]; let mut best = 0; for i in 0..=heights.len() { let h = if i == heights.len() { 0 } else { heights[i] }; while let Some(&top) = st.last() { if heights[top] > h { st.pop(); let w = match st.last() { Some(&l) => i - l - 1, None => i }; best = best.max(heights[top] * w); } else { break; } } st.push(i); } best }",
         "assert_eq!(largest_rectangle_area(&[2,1,5,6,2,3]), 10); assert_eq!(largest_rectangle_area(&[2,4]), 4);"),
        ("trie_word_break", "Implement `pub fn word_break(s: &str, dict: &[&str]) -> bool` returning whether `s` can be segmented into a sequence of dictionary words.",
         "pub fn word_break(s: &str, dict: &[&str]) -> bool { use std::collections::HashSet; let set: HashSet<&str> = dict.iter().copied().collect(); let n = s.len(); let mut dp = vec![false; n + 1]; dp[0] = true; for i in 1..=n { for j in 0..i { if dp[j] && set.contains(&s[j..i]) { dp[i] = true; break; } } } dp[n] }",
         "assert!(word_break(\"breadwenfour\", &[\"bread\",\"wen\",\"four\"])); assert!(!word_break(\"catsandog\", &[\"cats\",\"dog\",\"sand\",\"and\",\"cat\"]));"),
        ("median_two_sorted", "Implement `pub fn median_two_sorted(a: &[i64], b: &[i64]) -> f64` returning the exact median of two ascending sorted slices (assume combined length >= 1).",
         "pub fn median_two_sorted(a: &[i64], b: &[i64]) -> f64 { let mut m = Vec::with_capacity(a.len()+b.len()); let (mut i, mut j) = (0, 0); while i<a.len() && j<b.len() { if a[i]<=b[j] { m.push(a[i]); i+=1; } else { m.push(b[j]); j+=1; } } m.extend_from_slice(&a[i..]); m.extend_from_slice(&b[j..]); let n = m.len(); if n%2==1 { m[n/2] as f64 } else { (m[n/2-1]+m[n/2]) as f64 / 2.0 } }",
         "assert!((median_two_sorted(&[1,3],&[2]) - 2.0).abs() < 1e-9); assert!((median_two_sorted(&[1,2],&[3,4]) - 2.5).abs() < 1e-9);"),
        ("kmp_search", "Implement `pub fn find_all_occurrences(haystack: &str, needle: &str) -> Vec<usize>` returning all byte start indices of `needle` inside `haystack` (overlapping allowed; empty needle returns empty).",
         "pub fn find_all_occurrences(hay: &str, ndl: &str) -> Vec<usize> { if ndl.is_empty() || ndl.len() > hay.len() { return vec![]; } let (hb, nb) = (hay.as_bytes(), ndl.as_bytes()); (0..=hb.len()-nb.len()).filter(|&i| &hb[i..i+nb.len()] == nb).collect() }",
         "assert_eq!(find_all_occurrences(\"ababa\", \"aba\"), vec![0, 2]); assert_eq!(find_all_occurrences(\"abc\", \"\"), vec![]);"),
        ("matrix_path_min", "Implement `pub fn min_path_sum(grid: &[Vec<u64>]) -> u64` returning the minimum sum path from top-left `(0,0)` to bottom-right moving only right or down.",
         "pub fn min_path_sum(grid: &[Vec<u64>]) -> u64 { let (r, c) = (grid.len(), grid[0].len()); let mut dp = vec![vec![0u64; c]; r]; for i in 0..r { for j in 0..c { dp[i][j] = grid[i][j] + match (i, j) { (0,0) => 0, (0,j) => dp[0][j-1], (i,0) => dp[i-1][0], (i,j) => dp[i-1][j].min(dp[i][j-1]) }; } } dp[r-1][c-1] }",
         "assert_eq!(min_path_sum(&[vec![1,3,1],vec![1,5,1],vec![4,2,1]]), 7);"),
        ("interval_rooms", "Implement `pub fn min_meeting_rooms(intervals: &[(i64, i64)]) -> usize` returning the minimum concurrent rooms needed for half-open intervals `[start, end)`.",
         "pub fn min_meeting_rooms(ivs: &[(i64, i64)]) -> usize { let mut evs = vec![]; for &(s,e) in ivs { evs.push((s, 1i32)); evs.push((e, -1i32)); } evs.sort_unstable(); let (mut cur, mut best) = (0i32, 0i32); for (_, d) in evs { cur += d; best = best.max(cur); } best as usize }",
         "assert_eq!(min_meeting_rooms(&[(0,30),(5,10),(15,20)]), 2); assert_eq!(min_meeting_rooms(&[(1,5),(5,10)]), 1);"),
        ("power_mod", "Implement `pub fn mod_pow(mut base: u128, mut exp: u128, modulus: u128) -> u128` computing `(base^exp) % modulus` safely without overflow.",
         "pub fn mod_pow(mut base: u128, mut exp: u128, m: u128) -> u128 { if m == 1 { return 0; } let mut res = 1u128; base %= m; while exp > 0 { if exp & 1 == 1 { res = (res * base) % m; } base = (base * base) % m; exp >>= 1; } res }",
         "assert_eq!(mod_pow(2, 10, 1000), 24); assert_eq!(mod_pow(3, 200, 1_000_000_007), 136318165);"),
        ("flood_islands", "Implement `pub fn count_islands(grid: &[Vec<u8>]) -> usize` counting 4-connected components of `1`s in a binary grid.",
         "pub fn count_islands(grid: &[Vec<u8>]) -> usize { if grid.is_empty() { return 0; } let (r, c) = (grid.len(), grid[0].len()); let mut vis = vec![vec![false; c]; r]; let mut cnt = 0; for i in 0..r { for j in 0..c { if grid[i][j]==1 && !vis[i][j] { cnt+=1; let mut st = vec![(i,j)]; vis[i][j]=true; while let Some((x,y)) = st.pop() { for (dx,dy) in [(!0usize,0),(1,0),(0,!0usize),(0,1)] { let (nx,ny) = (x.wrapping_add(dx), y.wrapping_add(dy)); if nx<r && ny<c && grid[nx][ny]==1 && !vis[nx][ny] { vis[nx][ny]=true; st.push((nx,ny)); } } } } } } cnt }",
         "assert_eq!(count_islands(&[vec![1,1,0],vec![1,0,0],vec![0,0,1]]), 2);"),
        ("subarray_sum_k", "Implement `pub fn subarray_sum_count(nums: &[i64], k: i64) -> usize` counting contiguous subarrays whose sum equals `k`.",
         "pub fn subarray_sum_count(nums: &[i64], k: i64) -> usize { use std::collections::HashMap; let mut freq: HashMap<i64, usize> = HashMap::new(); freq.insert(0, 1); let (mut pref, mut ans) = (0i64, 0usize); for &x in nums { pref += x; ans += freq.get(&(pref - k)).copied().unwrap_or(0); *freq.entry(pref).or_insert(0) += 1; } ans }",
         "assert_eq!(subarray_sum_count(&[1,1,1], 2), 2); assert_eq!(subarray_sum_count(&[1,-1,0], 0), 3);"),
        ("valid_bst_preorder", "Implement `pub fn is_valid_bst_inorder(vals: &[i64]) -> bool` returning whether `vals` is strictly increasing (valid strict BST inorder traversal).",
         "pub fn is_valid_bst_inorder(vals: &[i64]) -> bool { vals.windows(2).all(|w| w[0] < w[1]) }",
         "assert!(is_valid_bst_inorder(&[1,3,5,9])); assert!(!is_valid_bst_inorder(&[1,3,3,5])); assert!(is_valid_bst_inorder(&[]));"),
        ("base64_hex_encode", "Implement `pub fn to_hex_lower(bytes: &[u8]) -> String` encoding arbitrary bytes into lowercase hexadecimal.",
         "pub fn to_hex_lower(bytes: &[u8]) -> String { const HEX: &[u8; 16] = b\"0123456789abcdef\"; let mut out = String::with_capacity(bytes.len()*2); for &b in bytes { out.push(HEX[(b >> 4) as usize] as char); out.push(HEX[(b & 0x0f) as usize] as char); } out }",
         "assert_eq!(to_hex_lower(&[0xde, 0xad, 0xbe, 0xef, 0x01]), \"deadbeef01\");"),
    ]
    assert len(raw) == 60, f"Expected 60 Rust tasks, got {len(raw)}"
    verified: List[Dict[str, Any]] = []
    for slug, prompt, ref_code, test_code in raw:
        task = {
            "task_id": f"rust/{slug}",
            "source": "rust_systems",
            "domain": "rust_test",
            "reasoning_effort": "low",
            "system_prompt": RUST_SYS,
            "prompt": prompt,
            "test_code": test_code,
        }
        vr = verify_matilda_task(task, f"```rust\n{ref_code}\n```")
        assert vr.passed, f"Rust ref failed {slug}: {vr.error}"
        verified.append(task)

    rng = random.Random(502)
    rng.shuffle(verified)
    return verified[:40], verified[40:60]


# ---------------------------------------------------------------------------
# 3. 60 Train-Only Multi-Constraint IFEval Tasks (disjoint from matilda24)
# ---------------------------------------------------------------------------
def build_ifeval_train_tasks(val_prompts: Set[str]) -> List[Dict[str, Any]]:
    topics = [
        "designing a home solar battery system",
        "troubleshooting a noisy mechanical keyboard",
        "migrating a small PostgreSQL database safely",
        "planning a 3-day hiking trip in the Tatras mountains",
        "explaining why sourdough bread rises",
        "tuning a Three.js scene for 60 FPS on integrated graphics",
        "organizing a neighborhood tool lending library",
        "comparing Rust borrowing to C++ smart pointers",
        "preparing a telescope for winter stargazing",
        "writing concise bug reports for open-source maintainers",
        "building an ergonomic standing desk setup",
        "roasting specialty coffee beans at home",
        "securing a Linux VPS before exposing an API",
        "designing a compact balcony herb garden",
        "calibrating a 3D printer bed and first layer",
        "teaching binary search to a high school student",
        "packing ultralight gear for a weekend bike tour",
        "reducing memory fragmentation in real-time shaders",
        "restoring a vintage cast-iron skillet",
        "structuring an automated nightly backup routine",
    ]
    rng = random.Random(503)
    tasks: List[Dict[str, Any]] = []
    templates = [
        ("bullets_no_comma_kw", lambda tp, kw, n: (
            f"Write a practical guide about {tp}. Follow ALL constraints strictly:\n"
            f"1. Include a title wrapped in double angle brackets like <<My Title>>.\n"
            f"2. Include at least {n} markdown bullet points starting with `* `.\n"
            f"3. Do NOT use any commas anywhere in your response.\n"
            f"4. Include the word `{kw}` at least 2 times.",
            ["detectable_format:title", "detectable_format:number_bullet_lists", "punctuation:no_comma", "keywords:frequency"],
            [{}, {"num_bullets": n}, {}, {"keyword": kw, "frequency": 2, "relation": "at least"}],
        )),
        ("json_strict", lambda tp, kw, n: (
            f"Provide a structured summary about {tp}.\n"
            f"1. Your ENTIRE response must be valid JSON (either raw JSON or inside a single ```json ... ``` block).\n"
            f"2. Include the keyword `{kw}` at least once inside the JSON values.\n"
            f"3. Do not use the forbidden word `however` anywhere.",
            ["detectable_format:json_format", "keywords:existence", "keywords:forbidden_words"],
            [{}, {"keywords": [kw]}, {"forbidden_words": ["however"]}],
        )),
        ("sections_postscript", lambda tp, kw, n: (
            f"Explain {tp} clearly.\n"
            f"1. Organize your answer into at least 2 labeled sections starting with `Section 1` and `Section 2`.\n"
            f"2. Highlight at least 2 key concepts using markdown bold like **concept**.\n"
            f"3. End with a postscript starting with `P.S.`.\n"
            f"4. Write at least 75 words.",
            ["detectable_format:multiple_sections", "detectable_format:number_highlighted_sections", "detectable_content:postscript", "length_constraints:number_words"],
            [{"section_spliter": "Section", "num_sections": 2}, {"num_highlights": 2}, {"postscript_marker": "P.S."}, {"num_words": 75, "relation": "at least"}],
        )),
        ("two_responses_end", lambda tp, kw, n: (
            f"Give two distinct short perspectives on {tp}.\n"
            f"1. Separate the two responses with six asterisks `******` on its own line.\n"
            f"2. Include at least 2 bracketed placeholders like [budget] or [date].\n"
            f"3. End your entire message with the exact phrase: `Ready to proceed.`",
            ["combination:two_responses", "detectable_content:number_placeholders", "startend:end_checker"],
            [{}, {"num_placeholders": 2}, {"end_phrase": "Ready to proceed."}],
        )),
        ("lowercase_paragraphs", lambda tp, kw, n: (
            f"Write a brief reflection on {tp}.\n"
            f"1. Write your ENTIRE response in lowercase letters only (zero capital letters!).\n"
            f"2. Separate exactly 2 paragraphs using `***`.\n"
            f"3. Include the words `{kw}` and `practical`.",
            ["change_case:english_lowercase", "length_constraints:number_paragraphs", "keywords:existence"],
            [{}, {"num_paragraphs": 2}, {"keywords": [kw, "practical"]}],
        )),
        ("quoted_short_caps", lambda tp, kw, n: (
            f"Write a punchy manifesto about {tp}.\n"
            f"1. Wrap your entire response in double quotation marks (`\"...\"`).\n"
            f"2. Use fewer than 90 words.\n"
            f"3. Include at least 3 ALL-CAPS words (each at least 2 letters long).",
            ["startend:quotation", "length_constraints:number_words", "change_case:capital_word_frequency"],
            [{}, {"num_words": 90, "relation": "less than"}, {"capital_frequency": 3, "capital_relation": "at least"}],
        )),
    ]
    keywords = ["reliability", "precision", "balance", "efficiency", "clarity", "durability", "workflow", "safety", "craft", "signal"]
    idx = 0
    for tp in topics:
        for t_idx in range(3):
            t_name, t_fn = templates[(idx + t_idx) % len(templates)]
            kw = keywords[(idx * 3 + t_idx) % len(keywords)]
            n_bul = rng.choice([3, 4])
            prompt, iids, kws = t_fn(tp, kw, n_bul)
            assert _norm_prompt(prompt) not in val_prompts
            tasks.append({
                "task_id": f"ifeval_v5/{idx:03d}_{t_name}",
                "source": "ifeval_train",
                "domain": "ifeval",
                "reasoning_effort": "low",
                "system_prompt": IFEVAL_SYS,
                "prompt": prompt,
                "instruction_id_list": iids,
                "kwargs_list": kws,
            })
            idx += 1
    return tasks[:60]


# ---------------------------------------------------------------------------
# 4. 30 Long-Context Technical Retrieval & Synthesis Anchors (4k-7k chars)
# ---------------------------------------------------------------------------
def build_longctx_anchor_tasks() -> List[Dict[str, Any]]:
    rng = random.Random(504)
    tasks: List[Dict[str, Any]] = []
    subsystems = ["TelemetryBus", "ShaderCache", "MeshStreamer", "AudioMixer", "PhysicsSolver", "AssetVault", "ClusterSync", "RoutePlanner", "ThermalGuard", "IndexEngine"]
    regions = ["eu-central-1", "us-west-2", "ap-northeast-1", "eu-north-1", "us-east-1"]
    owners = ["Elena Vance", "Marek Novak", "Kenji Sato", "Priya Nair", "Tomas Dvorak", "Sofia Morales", "Liam O'Connor"]

    for i in range(30):
        n_sections = 14
        target_sec = rng.randint(2, n_sections - 2)
        target_sub = subsystems[i % len(subsystems)]
        code_tok = f"K{rng.randint(100,999)}-{chr(65 + (i % 26))}{rng.randint(10,99)}"
        base_ms = rng.randint(12, 48)
        delta_ms = rng.randint(5, 19)
        target_sum = base_ms + delta_ms
        target_region = rng.choice(regions)
        target_owner = rng.choice(owners)

        doc_parts = []
        for s in range(1, n_sections + 1):
            sub = target_sub if s == target_sec else f"{subsystems[(i + s) % len(subsystems)]}-Aux{s}"
            reg = target_region if s == target_sec else rng.choice(regions)
            own = target_owner if s == target_sec else rng.choice(owners)
            b_lat = base_ms if s == target_sec else rng.randint(10, 90)
            d_lat = delta_ms if s == target_sec else rng.randint(2, 30)
            tok = code_tok if s == target_sec else f"X{rng.randint(100,999)}-Z{rng.randint(10,99)}"
            doc_parts.append(
                f"## Module Report {s:02d}: {sub}\n"
                f"Deployment Region: {reg} | On-call Lead: {own} | Build Digest: {tok}\n"
                f"Operational Notes: During the quarterly load validation of {sub}, steady-state p95 latency measured "
                f"{b_lat} ms under nominal traffic and increased by exactly {d_lat} ms during cold-cache failover replay. "
                f"Memory headroom remained within budget after enabling ring-buffer compaction and arena recycling across "
                f"all worker shards. Automated health probes verified zero dropped frames and consistent checksums.\n"
            )
        doc = "\n".join(doc_parts)
        if i % 2 == 0:
            q = (
                f"Read the full architecture log below and find the exact **Build Digest** assigned to module `{target_sub}` "
                f"(deployed in `{target_region}`). Put ONLY the Build Digest inside `\\boxed{{...}}`.\n\n{doc}"
            )
            gt = code_tok
        else:
            q = (
                f"Read the full architecture log below for module `{target_sub}` (on-call lead: `{target_owner}`). "
                f"Compute its total p95 latency in ms during cold-cache failover replay (steady-state + failover increase). "
                f"Put ONLY the integer number inside `\\boxed{{...}}`.\n\n{doc}"
            )
            gt = str(target_sum)

        task = {
            "task_id": f"longctx_v5/{i:03d}_{target_sub}",
            "source": "longctx_anchor",
            "domain": "exact_boxed",
            "reasoning_effort": "low",
            "system_prompt": LONGCTX_SYS,
            "prompt": q,
            "ground_truth": gt,
        }
        assert verify_matilda_task(task, f"The answer is \\boxed{{{gt}}}.").passed
        tasks.append(task)
    return tasks


# ---------------------------------------------------------------------------
# 5. Curated HF Creative Writing (Apache 2.0) + Concise 3D Procedural SFT Slice
# ---------------------------------------------------------------------------
def build_hf_sft_slices(max_creative: int = 350, max_3d: int = 100) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    rows: List[Dict[str, Any]] = []

    # 5a. Anti-slop Creative Writing slice
    print("[v5-data] Streaming stindardlogic/creative-writing-sft-50k (anti-slop filtered)...", flush=True)
    ds_cw = load_dataset("stindardlogic/creative-writing-sft-50k", split="train", streaming=True)
    cw_kept = 0
    seen_cw = 0
    for ex in ds_cw:
        seen_cw += 1
        if seen_cw > 8000 or cw_kept >= max_creative:
            break
        conv = ex.get("conversations") or []
        if len(conv) < 2:
            continue
        # Keep clean single-turn human -> gpt pairs
        u = str(conv[0].get("value", "")).strip()
        a = str(conv[1].get("value", "")).strip()
        if not u or not a:
            continue
        if len(u) < 20 or len(u) > 1200 or len(a) < 350 or len(a) > 5200:
            continue
        if _SLOP_RE.search(a):
            continue
        rows.append({
            "task_id": f"cw_v5/{ex.get('id', cw_kept)}",
            "source": "creative_writing",
            "domain": "creative_writing",
            "reasoning_effort": "off",
            "system_prompt": CREATIVE_SYS,
            "prompt": u,
            "completion": a,
        })
        cw_kept += 1
    print(f"[v5-data] Kept {cw_kept} anti-slop creative writing rows (scanned {seen_cw})", flush=True)

    # 5b. Concise 3D procedural slice from 3dcodeverse/3dcodeverse-2m
    print("[v5-data] Streaming 3dcodeverse/3dcodeverse-2m (concise <= 1800 tok)...", flush=True)
    ds_3d = load_dataset("3dcodeverse/3dcodeverse-2m", split="text", streaming=True)
    c3_kept = 0
    seen_3d = 0
    seen_ids: Set[str] = set()
    for ex in ds_3d:
        seen_3d += 1
        if seen_3d > 25000 or c3_kept >= max_3d:
            break
        if not ex.get("text_only", True):
            continue
        if ex.get("compiles") is False:
            continue
        ntok = ex.get("n_tokens")
        if ntok is not None and int(ntok) > 1750:
            continue
        eid = str(ex.get("id", seen_3d))
        if eid in seen_ids:
            continue
        conv = ex.get("conversations") or []
        if len(conv) < 2:
            continue
        u = str(conv[0].get("value", "")).strip()
        a = str(conv[1].get("value", "")).strip()
        if not u or not a or len(u) > 1600 or len(a) < 200 or len(a) > 6500:
            continue
        sys_p = str(ex.get("system") or "You are an expert in procedural 3D modeling and graphics programming.").strip()
        seen_ids.add(eid)
        rows.append({
            "task_id": f"3dcv_v5/{c3_kept:04d}",
            "source": "threejs_rich",
            "domain": "procedural_3d",
            "reasoning_effort": "off",
            "system_prompt": sys_p,
            "prompt": u,
            "completion": a,
        })
        c3_kept += 1
    print(f"[v5-data] Kept {c3_kept} concise procedural 3D rows (scanned {seen_3d})", flush=True)
    return rows


def main() -> None:
    val_ids, val_prompts = _load_val_leakage_sets()
    print(f"[v5-data] Loaded leakage shield: {len(val_ids)} val task_ids, {len(val_prompts)} val prompts", flush=True)

    glsl_train, glsl_val = build_glsl_tasks()
    print(f"[v5-data] Built & glslangValidator-verified {len(glsl_train)} train / {len(glsl_val)} val GLSL shaders", flush=True)

    rust_train, rust_val = build_rust_tasks()
    print(f"[v5-data] Built & rustc-verified {len(rust_train)} train / {len(rust_val)} val Rust tasks", flush=True)

    ifeval_train = build_ifeval_train_tasks(val_prompts)
    print(f"[v5-data] Built {len(ifeval_train)} train-only multi-constraint IFEval tasks", flush=True)

    longctx_train = build_longctx_anchor_tasks()
    print(f"[v5-data] Built & verified {len(longctx_train)} long-context retrieval anchor tasks", flush=True)

    new_train = glsl_train + rust_train + ifeval_train + longctx_train
    suite5_val = glsl_val + rust_val

    # Zero-leakage assertion across all new train tasks
    for t in new_train:
        assert t["task_id"] not in val_ids, f"Leakage on task_id: {t['task_id']}"
        assert _norm_prompt(t["prompt"]) not in val_prompts, f"Leakage on prompt: {t['task_id']}"
    # Also ensure zero overlap between new_train and suite5_val
    val5_ids = {t["task_id"] for t in suite5_val}
    assert not ({t["task_id"] for t in new_train} & val5_ids)

    # Write new train tasks (for Basalt distillation) and Suite-5 val
    p_new = _REPO_ROOT / "data/v5_new_train_tasks.jsonl"
    p_val5 = _REPO_ROOT / "data/tasks_val_v5_extra.jsonl"
    with open(p_new, "w", encoding="utf-8") as f:
        for t in new_train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(p_val5, "w", encoding="utf-8") as f:
        for t in suite5_val:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Build combined GRPO training set: existing clean v4 train + all 170 new train tasks (filtering any val overlap)
    with open(_REPO_ROOT / "data/tasks_train_v4.jsonl", "r", encoding="utf-8") as f:
        v4_train = [json.loads(l) for l in f if l.strip()]
    kept_v4 = [
        t for t in v4_train
        if t.get("task_id") not in val_ids and _norm_prompt(str(t.get("prompt", ""))) not in val_prompts
    ]
    dropped_overlap = len(v4_train) - len(kept_v4)
    all_grpo_train = kept_v4 + new_train
    p_grpo = _REPO_ROOT / "data/tasks_train_v5.jsonl"
    with open(p_grpo, "w", encoding="utf-8") as f:
        for t in all_grpo_train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(
        f"[v5-data] Wrote {p_grpo.name}: {len(all_grpo_train)} tasks "
        f"(v4 kept={len(kept_v4)}, dropped_val_overlap={dropped_overlap}, new_v5={len(new_train)})",
        flush=True,
    )

    # Stream & save HF creative writing + concise 3D procedural SFT slice
    hf_rows = build_hf_sft_slices(max_creative=350, max_3d=100)
    p_hf = _REPO_ROOT / "data/v5_hf_sft_slice.jsonl"
    with open(p_hf, "w", encoding="utf-8") as f:
        for r in hf_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v5-data] DONE! Wrote {len(hf_rows)} HF SFT rows -> {p_hf.name}", flush=True)


if __name__ == "__main__":
    main()
