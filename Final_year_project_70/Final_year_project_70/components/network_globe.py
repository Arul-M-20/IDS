"""Lightweight offline 3D digital network globe & animated hub component.

Design & performance guarantees:
- Pure HTML5 Canvas 3D perspective projection — ZERO external CDN dependencies,
  so it renders reliably offline with zero browser console errors.
- Uses requestAnimationFrame cleanly and pauses automatically when hidden or
  offscreen (document.visibilitychange + IntersectionObserver).
- Respects prefers-reduced-motion accessibility settings.
- Includes a static inline SVG fallback if Canvas 2D is unavailable.
- Clearly labeled as a decorative network topology visualization (never claims
  geographical attack origins or invented live packet streams).
"""

from __future__ import annotations

import streamlit.components.v1 as components


def render_network_globe(
    benign_count: int = 0,
    attack_count: int = 0,
    height: int = 330,
) -> None:
    """Render an isolated, responsive 3D rotating network globe & hub widget."""
    total = max(0, int(benign_count) + int(attack_count))
    if total > 0:
        attack_ratio = min(0.75, max(0.08, float(attack_count) / total))
        caption_right = f"Scaled to dataset ratio ({int(benign_count):,} benign / {int(attack_count):,} attack)"
    else:
        attack_ratio = 0.28
        caption_right = "Decorative visualization — awaiting dataset"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%;
    background: transparent;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #F8FAFC;
  }}
  .wrap {{
    position: relative;
    width: 100%;
    height: {height - 4}px;
    background: radial-gradient(circle at 50% 48%, rgba(34, 211, 238, 0.09) 0%, rgba(17, 28, 46, 0.90) 56%, rgba(11, 18, 32, 0.96) 100%);
    border: 1px solid #26364D;
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .hdr {{
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 11px 16px 0 16px;
    gap: 8px;
  }}
  .title {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #F8FAFC;
  }}
  .tag {{
    font-size: 10.5px;
    color: #22D3EE;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.30);
    border-radius: 999px;
    padding: 2px 9px;
    white-space: nowrap;
  }}
  canvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }}
  .ftr {{
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 0 16px 11px 16px;
    font-size: 11px;
    color: #94A3B8;
  }}
  .legend {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .lg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .dot {{
    width: 7px; height: 7px; border-radius: 50%; display: inline-block;
  }}
  .fallback {{
    display: none;
    position: absolute;
    inset: 0;
    align-items: center;
    justify-content: center;
  }}
</style>
</head>
<body>
<div class="wrap" id="globe-wrap">
  <div class="hdr">
    <span class="title">JARVIS Network Topology Sphere</span>
    <span class="tag">Decorative 3D View</span>
  </div>

  <canvas id="globe-canvas" aria-label="Decorative 3D network sphere"></canvas>

  <!-- Static SVG fallback if Canvas 2D context is unavailable -->
  <div class="fallback" id="svg-fallback">
    <svg width="180" height="180" viewBox="0 0 180 180" fill="none">
      <circle cx="90" cy="90" r="66" stroke="#22D3EE" stroke-opacity="0.35" stroke-width="1.2"/>
      <ellipse cx="90" cy="90" rx="66" ry="26" stroke="#3B82F6" stroke-opacity="0.4" stroke-width="1"/>
      <ellipse cx="90" cy="90" rx="28" ry="66" stroke="#22D3EE" stroke-opacity="0.35" stroke-width="1"/>
      <circle cx="90" cy="90" r="6" fill="#22D3EE"/>
      <circle cx="48" cy="68" r="4" fill="#22C55E"/>
      <circle cx="132" cy="72" r="4" fill="#EF4444"/>
      <circle cx="122" cy="126" r="4" fill="#22C55E"/>
      <line x1="90" y1="90" x2="48" y2="68" stroke="#22D3EE" stroke-opacity="0.5"/>
      <line x1="90" y1="90" x2="132" y2="72" stroke="#EF4444" stroke-opacity="0.5"/>
    </svg>
  </div>

  <div class="ftr">
    <div class="legend">
      <span class="lg-item"><span class="dot" style="background:#22D3EE;"></span>JARVIS Hub</span>
      <span class="lg-item"><span class="dot" style="background:#22C55E;"></span>Benign</span>
      <span class="lg-item"><span class="dot" style="background:#EF4444;"></span>Attack</span>
    </div>
    <span>{caption_right}</span>
  </div>
</div>

<script>
(function() {{
  const canvas = document.getElementById("globe-canvas");
  const fallback = document.getElementById("svg-fallback");
  const wrap = document.getElementById("globe-wrap");
  if (!canvas || !canvas.getContext) {{
    if (fallback) fallback.style.display = "flex";
    return;
  }}
  const ctx = canvas.getContext("2d");
  if (!ctx) {{
    if (fallback) fallback.style.display = "flex";
    return;
  }}

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const attackRatio = {attack_ratio:.4f};

  let W = 400, H = 320, dpr = Math.min(window.devicePixelRatio || 1, 2);
  function resize() {{
    const rect = wrap.getBoundingClientRect();
    W = Math.max(220, rect.width);
    H = Math.max(200, rect.height);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  resize();
  window.addEventListener("resize", resize);

  // Build lightweight Fibonacci-sphere network nodes
  const NODE_COUNT = 26;
  const nodes = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < NODE_COUNT; i++) {{
    const y = 1 - (i / (NODE_COUNT - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    // Deterministic distribution matching real dataset attack ratio when available
    const isAttack = ((i * 7 + 3) % NODE_COUNT) / NODE_COUNT < attackRatio;
    const isHubLink = i % 2 === 0;
    nodes.push({{ x, y, z, isAttack, isHubLink, phase: (i * 0.43) % 1 }});
  }}

  // Curved connection arcs between nodes (pairs)
  const arcs = [];
  for (let i = 0; i < NODE_COUNT; i++) {{
    if (nodes[i].isHubLink) {{
      arcs.push({{ from: i, to: -1, speed: 0.16 + (i % 5) * 0.03, offset: (i * 0.19) % 1, isAttack: nodes[i].isAttack }});
    }}
    const j = (i + 5) % NODE_COUNT;
    if (i % 3 === 0) {{
      arcs.push({{ from: i, to: j, speed: 0.11 + (i % 4) * 0.025, offset: (i * 0.31) % 1, isAttack: nodes[i].isAttack && nodes[j].isAttack }});
    }}
  }}

  function rotY(p, a) {{
    const c = Math.cos(a), s = Math.sin(a);
    return {{ x: p.x * c + p.z * s, y: p.y, z: -p.x * s + p.z * c }};
  }}
  function rotX(p, a) {{
    const c = Math.cos(a), s = Math.sin(a);
    return {{ x: p.x, y: p.y * c - p.z * s, z: p.y * s + p.z * c }};
  }}
  function project(p, radius, cx, cy) {{
    const fov = 3.1;
    const scale = fov / (fov + p.z * 0.9);
    return {{ x: cx + p.x * radius * scale, y: cy + p.y * radius * scale, z: p.z, s: scale }};
  }}

  let angle = 0.45;
  let lastT = performance.now();
  let running = true;
  let rafId = null;

  function drawFrame(now) {{
    const dt = Math.min(0.05, (now - lastT) / 1000);
    lastT = now;
    if (!reducedMotion) angle += dt * 0.22;

    ctx.clearRect(0, 0, W, H);
    const cx = W * 0.5;
    const cy = H * 0.50;
    const radius = Math.min(W * 0.34, H * 0.35);

    // Subtle atmospheric halo behind sphere
    const halo = ctx.createRadialGradient(cx, cy, radius * 0.1, cx, cy, radius * 1.35);
    halo.addColorStop(0, "rgba(34, 211, 238, 0.10)");
    halo.addColorStop(0.55, "rgba(59, 130, 246, 0.05)");
    halo.addColorStop(1, "rgba(11, 18, 32, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 1.35, 0, Math.PI * 2);
    ctx.fill();

    // Tilted orbital ring
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-0.22);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.20)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(0, 0, radius * 1.24, radius * 0.34, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Lightweight latitude wireframe rings
    const tilt = 0.32;
    ctx.lineWidth = 0.85;
    for (let lat = -2; lat <= 2; lat++) {{
      const yLat = lat * 0.38;
      const rLat = Math.sqrt(Math.max(0.05, 1 - yLat * yLat));
      ctx.beginPath();
      for (let k = 0; k <= 40; k++) {{
        const th = (k / 40) * Math.PI * 2;
        const p = rotX(rotY({{ x: Math.cos(th) * rLat, y: yLat, z: Math.sin(th) * rLat }}, angle), tilt);
        const pr = project(p, radius, cx, cy);
        if (k === 0) ctx.moveTo(pr.x, pr.y);
        else ctx.lineTo(pr.x, pr.y);
      }}
      ctx.strokeStyle = "rgba(59, 130, 246, 0.20)";
      ctx.stroke();
    }}

    // Lightweight longitude wireframe meridians
    for (let m = 0; m < 6; m++) {{
      const phi = (m / 6) * Math.PI;
      ctx.beginPath();
      for (let k = 0; k <= 40; k++) {{
        const th = (k / 40) * Math.PI * 2;
        const p0 = {{ x: Math.cos(th) * Math.cos(phi), y: Math.sin(th), z: Math.cos(th) * Math.sin(phi) }};
        const pr = project(rotX(rotY(p0, angle), tilt), radius, cx, cy);
        if (k === 0) ctx.moveTo(pr.x, pr.y);
        else ctx.lineTo(pr.x, pr.y);
      }}
      ctx.strokeStyle = "rgba(34, 211, 238, 0.14)";
      ctx.stroke();
    }}

    // Transform nodes
    const tNodes = nodes.map(n => {{
      const p = rotX(rotY(n, angle), tilt);
      return {{ ...project(p, radius, cx, cy), isAttack: n.isAttack }};
    }});

    // Connection arcs & moving particles
    const tSec = now * 0.001;
    arcs.forEach(a => {{
      const p1 = tNodes[a.from];
      const p2 = a.to === -1 ? {{ x: cx, y: cy, z: 0, s: 1 }} : tNodes[a.to];
      const midX = (p1.x + p2.x) * 0.5;
      const midY = (p1.y + p2.y) * 0.5 - (a.to === -1 ? 8 : 18);
      const baseColor = a.isAttack ? "239, 68, 68" : "34, 211, 238";
      const alpha = Math.max(0.08, 0.26 - (p1.z * 0.1));

      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.quadraticCurveTo(midX, midY, p2.x, p2.y);
      ctx.strokeStyle = `rgba(${{baseColor}}, ${{alpha.toFixed(2)}})`;
      ctx.lineWidth = 0.9;
      ctx.stroke();

      if (!reducedMotion) {{
        const u = (tSec * a.speed + a.offset) % 1;
        const inv = 1 - u;
        const px = inv * inv * p1.x + 2 * inv * u * midX + u * u * p2.x;
        const py = inv * inv * p1.y + 2 * inv * u * midY + u * u * p2.y;
        ctx.beginPath();
        ctx.arc(px, py, 2.1, 0, Math.PI * 2);
        ctx.fillStyle = a.isAttack ? "#EF4444" : "#22D3EE";
        ctx.fill();
      }}
    }});

    // Central network hub glow
    const hubGrad = ctx.createRadialGradient(cx, cy, 1, cx, cy, 18);
    hubGrad.addColorStop(0, "rgba(34, 211, 238, 0.95)");
    hubGrad.addColorStop(0.45, "rgba(34, 211, 238, 0.30)");
    hubGrad.addColorStop(1, "rgba(34, 211, 238, 0)");
    ctx.fillStyle = hubGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#F8FAFC";
    ctx.fill();

    // Depth-sorted nodes (back to front)
    const sorted = tNodes.slice().sort((a, b) => b.z - a.z);
    sorted.forEach(n => {{
      const depthAlpha = Math.max(0.28, Math.min(1, 0.68 - n.z * 0.42));
      const r = (n.isAttack ? 3.4 : 2.9) * n.s;
      const color = n.isAttack ? `rgba(239, 68, 68, ${{depthAlpha.toFixed(2)}})` : `rgba(34, 197, 94, ${{depthAlpha.toFixed(2)}})`;

      ctx.beginPath();
      ctx.arc(n.x, n.y, r * 2.1, 0, Math.PI * 2);
      ctx.fillStyle = n.isAttack ? `rgba(239, 68, 68, ${{(depthAlpha * 0.18).toFixed(2)}})` : `rgba(34, 197, 94, ${{(depthAlpha * 0.16).toFixed(2)}})`;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }});

    if (running && !reducedMotion) {{
      rafId = requestAnimationFrame(drawFrame);
    }}
  }}

  function start() {{
    if (!running) {{
      running = true;
      lastT = performance.now();
    }}
    if (!reducedMotion && !rafId) {{
      rafId = requestAnimationFrame(drawFrame);
    }}
  }}
  function stop() {{
    running = false;
    if (rafId) {{
      cancelAnimationFrame(rafId);
      rafId = null;
    }}
  }}

  // Render first frame immediately; loop only when visible
  drawFrame(performance.now());
  document.addEventListener("visibilitychange", () => {{
    if (document.hidden) stop();
    else start();
  }});
  if ("IntersectionObserver" in window) {{
    const io = new IntersectionObserver(entries => {{
      entries.forEach(e => {{ if (e.isIntersecting) start(); else stop(); }});
    }}, {{ threshold: 0.05 }});
    io.observe(wrap);
  }}
}})();
</script>
</body>
</html>
"""
    components.html(html_doc, height=height, scrolling=False)
