"""Generate publication-grade SVG benchmark & optimization trajectory charts for qwen-rdna3-exp."""
from pathlib import Path
import html

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def build_benchmark_showcase() -> str:
    W, H = 1240, 660

    prefill_rows = [
        ("128K Context (pp512)", 781, 2544, "3.26×", "cyan"),
        ("200K Context (pp512)", 622, 2242, "3.61×", "cyan"),
        ("53K Sparse (ub=512)", 1880, 2865, "+52.4%", "orange"),
        ("53K Sparse (ub=1024)", 1880, 3272, "+74.0%", "orange"),
        ("1M q4_0 (ncmoe=0)", 1147, 2802, "2.44×", "green"),
        ("1M Q8_0 (ncmoe=0)", None, 2491, "Q8 KV", "teal"),
    ]

    decode_rows = [
        ("0K Base (tg128)", 123.9, 154.7, "+24.9%", "orange"),
        ("128K Base (tg128)", 95.0, 129.7, "+36.5%", "orange"),
        ("256K Q8_0 (ncmoe=0)", 85.7, 113.5, "+32.4%", "cyan"),
        ("512K q4_0 (ncmoe=0)", 80.3, 117.3, "+46.0%", "cyan"),
        ("1M q4 / Q8 (Mirror)", 49.6, 120.2, "Q8 118.4", "green"),
        ("Code Fused MTP-1 (t=1)", 126.3, 184.0, "+45.7%", "purple"),
        ("Built-in MTP-3* (0026)", 141.7, 286.2, "220 t=1!", "cyan"),
        ("Code Edit (D-MTP n=7)", 141.7, 395.5, "2.79×!", "teal"),
    ]

    grad_map = {
        "orange": ("url(#gOrange)", "#fb923c", "#431407"),
        "cyan": ("url(#gCyan)", "#38bdf8", "#082f49"),
        "green": ("url(#gGreen)", "#34d399", "#052e16"),
        "teal": ("url(#gTeal)", "#2dd4bf", "#042f2e"),
        "purple": ("url(#gPurple)", "#c084fc", "#2e1065"),
    }

    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070b14"/>
      <stop offset="55%" stop-color="#0d1424"/>
      <stop offset="100%" stop-color="#0b1120"/>
    </linearGradient>
    <radialGradient id="glowL" cx="18%" cy="12%" r="48%">
      <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#0ea5e9" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowR" cx="84%" cy="18%" r="46%">
      <stop offset="0%" stop-color="#f97316" stop-opacity="0.11"/>
      <stop offset="100%" stop-color="#f97316" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="gOrange" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ea580c"/><stop offset="100%" stop-color="#fb923c"/>
    </linearGradient>
    <linearGradient id="gCyan" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="gGreen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#2dd4bf"/>
    </linearGradient>
    <linearGradient id="gPurple" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#9333ea"/><stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="cardBg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#111b2e" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#0c1322" stop-opacity="0.95"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" rx="18" fill="url(#glowL)"/>
  <rect width="{W}" height="{H}" rx="18" fill="url(#glowR)"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="25" font-weight="700" letter-spacing="-0.3">Qwen4-35B-A3B · AMD RX 7900 XTX (RDNA 3 Vulkan)</text>
  <text x="36" y="72" fill="#94a3b8" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="13">Patches 0001–0028 · UD-IQ4_XS + Q8_0 PLE · *Dec 7 Official MTP Weights + Compact QSA Idx (-2.1 GiB) + Fast MTP-3 · 0.0000% PPL</text>
  <rect x="980" y="25" width="224" height="34" rx="17" fill="#0c223d" stroke="#38bdf8" stroke-opacity="0.65" stroke-width="1.2"/>
  <text x="1092" y="47" text-anchor="middle" fill="#7dd3fc" font-family="Consolas, monospace" font-size="12.5" font-weight="700">1,168 dispatches/tok (-660)</text>
''']

    # KPI Row
    kpis = [
        ("53K / 1M PREFILL", "3,272 / 2,802", "0027 ub=1024 (1.74×) · 1M q4 2.44×", "#38bdf8", "#0c253d"),
        ("1M DECODE (q4 / Q8)", "120.2 / 118.4", "2.42× pre-0005 · Q8 = 98.5% of q4!", "#34d399", "#062a20"),
        ("WORK 512K LOOP T=3 (2×)", "159.1 / 117.2", "0028: +45% 2s / +52% 1s · 20.7 GiB!", "#fb923c", "#30170a"),
        ("MTP-3* / D-MTP / NGRAM", "286 / 396 / 568", "MTP-3* 220 t=1 · D-MTP 396 · Ngram 568", "#c084fc", "#23103a"),
    ]
    kx = 36
    kw = 278
    gap = 18.67
    for idx, (title, val, sub, color, pill) in enumerate(kpis):
        x = kx + idx * (kw + gap)
        parts.append(f'''  <g transform="translate({x:.1f}, 94)">
    <rect width="{kw}" height="86" rx="12" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
    <rect x="0" y="0" width="4" height="86" rx="2" fill="{color}"/>
    <text x="18" y="25" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700" letter-spacing="0.5">{esc(title)}</text>
    <text x="18" y="57" fill="{color}" font-family="Consolas, monospace" font-size="26" font-weight="700">{esc(val)}</text>
    <text x="18" y="75" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="11">{esc(sub)}</text>
  </g>''')

    # LEFT PANEL: PROMPT PREFILL (BEFORE DECODE!)
    px, py, pw, ph = 36, 200, 574, 434
    parts.append(f'''
  <!-- Left Panel: Prompt Prefill (First!) -->
  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{px+22}" y="{py+32}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">Prompt Prefill Throughput (tok/s · Higher is Better)</text>
  <text x="{px+22}" y="{py+51}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">CM1 WMMA Indexer (4.7×) + W32 Q5_K/Q8_0 Prefill (0027) + --qsa-kv-host</text>''')

    # Legend inside prefill panel
    parts.append(f'''  <rect x="{px+22}" y="{py+64}" width="12" height="7" rx="2" fill="#475569"/>
  <text x="{px+39}" y="{py+71}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Stock / Pre-0005</text>
  <rect x="{px+142}" y="{py+64}" width="12" height="7" rx="2" fill="url(#gCyan)"/>
  <text x="{px+159}" y="{py+71}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Custom RDNA 3 (Patches 0001–0028)</text>''')

    # Prefill gridlines: bar_x = px+186, max_w = 246 (for 3500 tok/s)
    pbar_x = px + 186
    pmax_w = 246.0
    pmax_v = 3500.0
    for tick in [0, 1000, 2000, 3000]:
        tx = pbar_x + (tick / pmax_v) * pmax_w
        parts.append(f'  <line x1="{tx:.1f}" y1="{py+82}" x2="{tx:.1f}" y2="{py+402}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{py+418}" text-anchor="middle" fill="#64748b" font-family="Consolas, monospace" font-size="10">{tick:,}</text>')

    row_y0 = py + 104
    row_step = 51
    for i, (label, base, opt, badge, col) in enumerate(prefill_rows):
        y = row_y0 + i * row_step
        grad, fg, bg_pill = grad_map[col]
        parts.append(f'  <text x="{px+22}" y="{y+14}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600">{esc(label)}</text>')
        if base is not None:
            bw = (base / pmax_v) * pmax_w
            parts.append(f'  <rect x="{pbar_x}" y="{y-2}" width="{bw:.1f}" height="10" rx="4" fill="#334155"/>')
            parts.append(f'  <text x="{pbar_x+bw+6:.1f}" y="{y+7}" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.5">{base:,}</text>')
            ow = (opt / pmax_v) * pmax_w
            parts.append(f'  <rect x="{pbar_x}" y="{y+11}" width="{ow:.1f}" height="14" rx="4" fill="{grad}"/>')
            parts.append(f'  <text x="{pbar_x+ow+7:.1f}" y="{y+22}" fill="{fg}" font-family="Consolas, monospace" font-size="12" font-weight="700">{opt:,}</text>')
        else:
            ow = (opt / pmax_v) * pmax_w
            parts.append(f'  <rect x="{pbar_x}" y="{y+5}" width="{ow:.1f}" height="15" rx="4" fill="{grad}"/>')
            parts.append(f'  <text x="{pbar_x+ow+7:.1f}" y="{y+17}" fill="{fg}" font-family="Consolas, monospace" font-size="12" font-weight="700">{opt:,}</text>')
        # Right-aligned gain pill
        bx = px + pw - 80
        parts.append(f'  <rect x="{bx}" y="{y+2}" width="64" height="21" rx="10.5" fill="{bg_pill}" stroke="{fg}" stroke-opacity="0.55" stroke-width="1"/>')
        parts.append(f'  <text x="{bx+32}" y="{y+16}" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(badge)}</text>')

    # RIGHT PANEL: DECODE THROUGHPUT (SECOND!)
    dx, dy, dw, dh = 630, 200, 574, 434
    parts.append(f'''
  <!-- Right Panel: Decode Throughput (Second!) -->
  <rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="14" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{dx+22}" y="{dy+32}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">Decode Throughput (tok/s · Higher is Better)</text>
  <text x="{dx+22}" y="{dy+51}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">Kernel Fusions (-660 disp) + Fast MTP-3 (0026) + N=2..8 (*Dec7 MTP weights)</text>''')

    parts.append(f'''  <rect x="{dx+22}" y="{dy+64}" width="12" height="7" rx="2" fill="#475569"/>
  <text x="{dx+39}" y="{dy+71}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Stock / Pre-0005</text>
  <rect x="{dx+142}" y="{dy+64}" width="12" height="7" rx="2" fill="url(#gOrange)"/>
  <text x="{dx+159}" y="{dy+71}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Custom RDNA 3 (Patches 0001–0028)</text>''')

    dbar_x = dx + 186
    dmax_w = 240.0
    dmax_v = 400.0
    for tick in [0, 100, 200, 300, 400]:
        tx = dbar_x + (tick / dmax_v) * dmax_w
        parts.append(f'  <line x1="{tx:.1f}" y1="{dy+82}" x2="{tx:.1f}" y2="{dy+402}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'  <text x="{tx:.1f}" y="{dy+418}" text-anchor="middle" fill="#64748b" font-family="Consolas, monospace" font-size="10">{tick}</text>')

    drow_y0 = dy + 91
    drow_step = 39.5
    for i, (label, base, opt, badge, col) in enumerate(decode_rows):
        y = drow_y0 + i * drow_step
        grad, fg, bg_pill = grad_map[col]
        parts.append(f'  <text x="{dx+22}" y="{y+13}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600">{esc(label)}</text>')
        if base is not None:
            bw = (base / dmax_v) * dmax_w
            parts.append(f'  <rect x="{dbar_x}" y="{y-2}" width="{bw:.1f}" height="9" rx="3.5" fill="#334155"/>')
            parts.append(f'  <text x="{dbar_x+bw+6:.1f}" y="{y+6.5}" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">{base:.1f}</text>')
            ow = (opt / dmax_v) * dmax_w
            parts.append(f'  <rect x="{dbar_x}" y="{y+10}" width="{ow:.1f}" height="13" rx="4" fill="{grad}"/>')
            parts.append(f'  <text x="{dbar_x+ow+7:.1f}" y="{y+20.5}" fill="{fg}" font-family="Consolas, monospace" font-size="11.5" font-weight="700">{opt:.1f}</text>')
        else:
            ow = (opt / dmax_v) * dmax_w
            parts.append(f'  <rect x="{dbar_x}" y="{y+5}" width="{ow:.1f}" height="14" rx="4" fill="{grad}"/>')
            parts.append(f'  <text x="{dbar_x+ow+7:.1f}" y="{y+16}" fill="{fg}" font-family="Consolas, monospace" font-size="11.5" font-weight="700">{opt:.1f}</text>')
        bx = dx + dw - 84
        parts.append(f'  <rect x="{bx}" y="{y+2}" width="68" height="20" rx="10" fill="{bg_pill}" stroke="{fg}" stroke-opacity="0.55" stroke-width="1"/>')
        parts.append(f'  <text x="{bx+34}" y="{y+15.5}" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10" font-weight="700">{esc(badge)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_optimization_trajectory() -> str:
    W, H = 1240, 1534

    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070b14"/>
      <stop offset="60%" stop-color="#0d1424"/>
      <stop offset="100%" stop-color="#0b1120"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="50%" cy="0%" r="60%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cardGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#111b2e" stop-opacity="0.96"/>
      <stop offset="100%" stop-color="#0b1322" stop-opacity="0.96"/>
    </linearGradient>
    <linearGradient id="areaCyan" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.20"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="areaGreen" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#34d399" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#34d399" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="dispBarBlue" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="dispBarGreen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" rx="18" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{H}" rx="18" fill="url(#topGlow)"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Header -->
  <text x="36" y="46" fill="#f8fafc" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="23" font-weight="700" letter-spacing="-0.3">Patch-by-Patch Optimization Trajectory (Stock 0570c97 → Patch 0028)</text>
  <text x="36" y="68" fill="#94a3b8" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="12.5">RX 7900 XTX (gfx1100, Vulkan, Windows 11) · Qwen4-35B-A3B UD-IQ4_XS · *Dec 7 Official MTP Weights Marked Separately · 0.0000% PPL &amp; 0 Spills</text>
''']

    # =========================================================================
    # PANEL 1 (TOP LEFT): PROMPT PREFILL PROGRESSION (FIRST!)
    # =========================================================================
    p1x, p1y, p1w, p1h = 36, 88, 574, 342
    parts.append(f'''
  <!-- PANEL 1: PREFILL (LEFT / FIRST) -->
  <rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p1x+20}" y="{p1y+30}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">1. Prompt Prefill Progression (tok/s)</text>
  <g font-family="Segoe UI, Arial, sans-serif" font-size="11">
    <circle cx="{p1x+26}" cy="{p1y+50}" r="4" fill="#fb923c"/><text x="{p1x+36}" y="{p1y+54}" fill="#cbd5e1">256K (53K)</text>
    <circle cx="{p1x+124}" cy="{p1y+50}" r="4" fill="#34d399"/><text x="{p1x+134}" y="{p1y+54}" fill="#cbd5e1">1M q4_0 (53K)</text>
    <circle cx="{p1x+238}" cy="{p1y+50}" r="4" fill="#38bdf8"/><text x="{p1x+248}" y="{p1y+54}" fill="#cbd5e1">128K (pp512)</text>
    <circle cx="{p1x+348}" cy="{p1y+50}" r="4" fill="#2dd4bf"/><text x="{p1x+358}" y="{p1y+54}" fill="#cbd5e1">1M Q8_0 (53K)</text>
  </g>''')

    px0, px1 = p1x + 58, p1x + p1w - 26
    py0, py1 = p1y + 72, p1y + 286  # 500 .. 3100
    p_vmin, p_vmax = 500.0, 3100.0

    def p_fy(v):
        return py1 - (v - p_vmin) / (p_vmax - p_vmin) * (py1 - py0)

    for v in [500, 1000, 1500, 2000, 2500, 3000]:
        yy = p_fy(v)
        dash = "" if v == 500 else ' stroke-dasharray="3,4"'
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{v:,}</text>')

    p_labels = [
        ("Stock", ""),
        ("01-02", "Sparse"),
        ("03-04", "Fusions"),
        ("05-06", "TopK"),
        ("07-08", "WMMA"),
        ("10-11", "SysKV"),
        ("12-16", "Fuse"),
        ("0017", "FixK"),
        ("0018", "Mirr"),
        ("0027", "CM1"),
    ]
    n_p = len(p_labels)
    p_xs = [px0 + i * (px1 - px0) / (n_p - 1) for i in range(n_p)]
    for x, (top, bot) in zip(p_xs, p_labels):
        parts.append(f'  <text x="{x:.1f}" y="{py1+19}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.0">{top}</text>')
        if bot:
            parts.append(f'  <text x="{x:.1f}" y="{py1+33}" text-anchor="middle" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="8.2">{bot}</text>')

    s_256k = [1880, 2350, 2380, 2380, 2780, 2780, 2780, 2780, 2824, 2865]
    s_128k = [781, 2180, 2310, 2310, 2544, 2544, 2544, 2544, 2544, 2580]
    s_1m_q4 = [1147, 1147, 1147, 1267, 1381, 2626, 2621, 2781, 2802, 2840]
    # 1M Q8_0 introduced in 0010-11 (index 5)
    s_1m_q8 = [(5, 2313), (6, 2263), (7, 2491), (8, 2491), (9, 2525)]

    # Soft area under 1M q4
    area_pts = " ".join(f"{x:.1f},{p_fy(v):.1f}" for x, v in zip(p_xs, s_1m_q4))
    parts.append(f'  <polygon points="{p_xs[0]:.1f},{py1} {area_pts} {p_xs[-1]:.1f},{py1}" fill="url(#areaGreen)"/>')

    for series, color, w_stroke in [(s_256k, "#fb923c", 2.2), (s_128k, "#38bdf8", 2.2), (s_1m_q4, "#34d399", 2.8)]:
        pts = " ".join(f"{x:.1f},{p_fy(v):.1f}" for x, v in zip(p_xs, series))
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{w_stroke}" stroke-linejoin="round" points="{pts}"/>')
        for i, (x, v) in enumerate(zip(p_xs, series)):
            r = 4.2 if i in (0, n_p - 1) or (series is s_1m_q4 and i in (5, 7)) else 2.8
            parts.append(f'  <circle cx="{x:.1f}" cy="{p_fy(v):.1f}" r="{r}" fill="{color}" stroke="#0b1322" stroke-width="1"/>')

    # 1M Q8_0 dashed teal line from 0010-11 onward
    q8_pts = " ".join(f"{p_xs[i]:.1f},{p_fy(v):.1f}" for i, v in s_1m_q8)
    parts.append(f'  <polyline fill="none" stroke="#2dd4bf" stroke-width="2.2" stroke-dasharray="5,3" points="{q8_pts}"/>')
    for i, v in s_1m_q8:
        parts.append(f'  <circle cx="{p_xs[i]:.1f}" cy="{p_fy(v):.1f}" r="3.4" fill="#2dd4bf" stroke="#0b1322" stroke-width="1"/>')

    # Clean non-overlapping callouts Panel 1
    parts.append(f'  <text x="{p_xs[0]+4:.1f}" y="{p_fy(1880)-9:.1f}" fill="#fb923c" font-family="Consolas, monospace" font-size="10">1,880</text>')
    parts.append(f'  <text x="{p_xs[4]-6:.1f}" y="{p_fy(2780)-11:.1f}" text-anchor="middle" fill="#fb923c" font-family="Consolas, monospace" font-size="9.5" font-weight="700">2,780 (+400)</text>')
    parts.append(f'  <text x="{p_xs[0]+6:.1f}" y="{p_fy(781)+14:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="10">781</text>')
    parts.append(f'  <text x="{p_xs[1]+4:.1f}" y="{p_fy(2180)+16:.1f}" text-anchor="middle" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.5">2,180</text>')
    parts.append(f'  <text x="{p_xs[3]:.1f}" y="{p_fy(2310)-9:.1f}" text-anchor="middle" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.5">2,310</text>')
    parts.append(f'  <text x="{p_xs[2]:.1f}" y="{p_fy(1147)+15:.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.5">1,147 (ncmoe=20)</text>')
    parts.append(f'  <text x="{p_xs[5]+4:.1f}" y="{p_fy(2020):.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.5" font-weight="700">0010: +1,245!</text>')
    parts.append(f'  <text x="{p_xs[-1]:.1f}" y="{p_fy(2865)-11:.1f}" text-anchor="end" fill="#fb923c" font-family="Consolas, monospace" font-size="9.8" font-weight="700">53K: 2,865 (3,272 @ ub1024!)</text>')
    parts.append(f'  <text x="{p_xs[-1]:.1f}" y="{p_fy(2120):.1f}" text-anchor="end" fill="#34d399" font-family="Consolas, monospace" font-size="9.5" font-weight="700">1M q4: 2,802+ (2.44×)</text>')
    parts.append(f'  <text x="{p_xs[-1]:.1f}" y="{p_fy(1940):.1f}" text-anchor="end" fill="#2dd4bf" font-family="Consolas, monospace" font-size="9.5" font-weight="700">1M Q8: 2,491+</text>')

    # =========================================================================
    # PANEL 2 (TOP RIGHT): DECODE THROUGHPUT PROGRESSION (INDIVIDUAL RECENT PATCHES!)
    # =========================================================================
    p2x, p2y, p2w, p2h = 630, 88, 574, 342
    parts.append(f'''
  <!-- PANEL 2: DECODE (RIGHT / SECOND, PER-PATCH 0012..0022!) -->
  <rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p2x+20}" y="{p2y+30}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">2. Decode Throughput Progression (Individual Patches 0012→0026)</text>
  <g font-family="Segoe UI, Arial, sans-serif" font-size="10.5">
    <circle cx="{p2x+24}" cy="{p2y+50}" r="3.8" fill="#c084fc"/><text x="{p2x+33}" y="{p2y+53.5}" fill="#cbd5e1">Code MTP/SL</text>
    <circle cx="{p2x+122}" cy="{p2y+50}" r="3.8" fill="#fb923c"/><text x="{p2x+131}" y="{p2y+53.5}" fill="#cbd5e1">0K Base</text>
    <circle cx="{p2x+196}" cy="{p2y+50}" r="3.8" fill="#38bdf8"/><text x="{p2x+205}" y="{p2y+53.5}" fill="#cbd5e1">128K Base</text>
    <circle cx="{p2x+278}" cy="{p2y+50}" r="3.8" fill="#34d399"/><text x="{p2x+287}" y="{p2y+53.5}" fill="#cbd5e1">1M q4_0</text>
    <circle cx="{p2x+352}" cy="{p2y+50}" r="3.8" fill="#2dd4bf"/><text x="{p2x+361}" y="{p2y+53.5}" fill="#cbd5e1">1M Q8_0</text>
  </g>''')

    dx0, dx1 = p2x + 52, p2x + p2w - 26
    dy0, dy1 = p2y + 72, p2y + 286  # 40 .. 240
    d_vmin, d_vmax = 40.0, 240.0

    def d_fy(v):
        return dy1 - (v - d_vmin) / (d_vmax - d_vmin) * (dy1 - dy0)

    for v in [40, 80, 120, 160, 200, 240]:
        yy = d_fy(v)
        dash = "" if v == 40 else ' stroke-dasharray="3,4"'
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{dx0-8}" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{v}</text>')

    d_labels = [
        ("Stock", ""),
        ("01-02", "W32"),
        ("03-04", "Fuse"),
        ("05-06", "MoE"),
        ("10-11", "SysKV"),
        ("0012", "GDN"),
        ("0013", "GLU"),
        ("0014", "HC"),
        ("0015", "Pipe"),
        ("0016", "TopK"),
        ("0017", "FixK"),
        ("0018", "Mirr"),
        ("0019", "MTP1"),
        ("0022", "SL8K"),
        ("24-25", "t1+N8*"),
        ("0026", "MTP3+"),
    ]
    n_d = len(d_labels)
    d_xs = [dx0 + i * (dx1 - dx0) / (n_d - 1) for i in range(n_d)]
    # Subtle highlight band for individual recent patches 0012..0026
    parts.append(f'  <rect x="{d_xs[5]-10:.1f}" y="{dy0}" width="{d_xs[-1]-d_xs[5]+20:.1f}" height="{dy1-dy0}" rx="6" fill="#38bdf8" fill-opacity="0.05"/>')
    parts.append(f'  <line x1="{(d_xs[-3]+d_xs[-2])/2:.1f}" y1="{dy0}" x2="{(d_xs[-3]+d_xs[-2])/2:.1f}" y2="{dy1}" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="3,3" stroke-opacity="0.8"/>')
    parts.append(f'  <text x="{(d_xs[-3]+d_xs[-2])/2-5:.1f}" y="{d_fy(196):.1f}" text-anchor="end" fill="#fbbf24" font-family="Consolas, monospace" font-size="8.0" font-weight="700">*Dec7 MTP wts →</text>')
    parts.append(f'  <text x="{(d_xs[5]+d_xs[-1])/2:.1f}" y="{dy1-9}" text-anchor="middle" fill="#7dd3fc" fill-opacity="0.75" font-family="Segoe UI, Arial, sans-serif" font-size="8.5" font-weight="700" letter-spacing="0.2">PER-PATCH GAINS (0012→0026 · D-MTP: 395.5 · MTP-3*: 219.8 t=1 / 286 edit!)</text>')

    for x, (top, bot) in zip(d_xs, d_labels):
        parts.append(f'  <text x="{x:.1f}" y="{dy1+19}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="7.6">{top}</text>')
        if bot:
            parts.append(f'  <text x="{x:.1f}" y="{dy1+33}" text-anchor="middle" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="7.1">{bot}</text>')

    d_mtp = [141.7, 152.0, 157.5, 157.5, 164.4, 164.4, 164.4, 164.4, 164.4, 164.4, 164.4, 164.4, 181.1, 183.1, 198.5, 219.8]
    d_0k = [123.9, 125.5, 136.7, 136.7, 136.7, 139.8, 143.2, 145.4, 151.1, 154.7, 154.2, 154.2, 154.2, 154.2, 154.2, 154.2]
    d_128k = [95.0, 101.2, 112.0, 112.0, 112.0, 119.1, 121.5, 122.3, 127.8, 129.7, 129.0, 129.0, 129.0, 129.0, 129.0, 129.0]
    d_1m_q4 = [49.6, 49.6, 49.6, 67.9, 108.4, 110.5, 113.9, 114.2, 117.8, 117.8, 119.4, 120.2, 120.2, 120.2, 120.2, 120.2]
    d_1m_q8 = [(4, 100.9), (6, 105.8), (10, 113.9), (11, 118.4), (15, 118.4)]

    # Area under 1M q4
    d_area = " ".join(f"{x:.1f},{d_fy(v):.1f}" for x, v in zip(d_xs, d_1m_q4))
    parts.append(f'  <polygon points="{d_xs[0]:.1f},{dy1} {d_area} {d_xs[-1]:.1f},{dy1}" fill="url(#areaGreen)"/>')

    for series, color, w_stroke in [(d_mtp, "#c084fc", 2.4), (d_0k, "#fb923c", 2.2), (d_128k, "#38bdf8", 2.1), (d_1m_q4, "#34d399", 2.6)]:
        pts = " ".join(f"{x:.1f},{d_fy(v):.1f}" for x, v in zip(d_xs, series))
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{w_stroke}" stroke-linejoin="round" points="{pts}"/>')
        for i, (x, v) in enumerate(zip(d_xs, series)):
            r = 4.2 if i in (0, n_d - 1) or (series is d_0k and i in (2, 9)) or (series is d_1m_q4 and i in (3, 4)) else 2.4
            parts.append(f'  <circle cx="{x:.1f}" cy="{d_fy(v):.1f}" r="{r}" fill="{color}" stroke="#0b1322" stroke-width="1"/>')

    # 1M Q8_0 dashed teal line
    dq8_pts = " ".join(f"{d_xs[i]:.1f},{d_fy(v):.1f}" for i, v in d_1m_q8)
    parts.append(f'  <polyline fill="none" stroke="#2dd4bf" stroke-width="2.1" stroke-dasharray="5,3" points="{dq8_pts}"/>')
    for i, v in d_1m_q8:
        parts.append(f'  <circle cx="{d_xs[i]:.1f}" cy="{d_fy(v):.1f}" r="3.2" fill="#2dd4bf" stroke="#0b1322" stroke-width="1"/>')

    # Clean non-overlapping callouts Panel 2
    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(141.7)-8:.1f}" fill="#c084fc" font-family="Consolas, monospace" font-size="9.5">141.7</text>')
    parts.append(f'  <text x="{d_xs[-1]-8:.1f}" y="{dy0+10:.1f}" text-anchor="end" fill="#c084fc" font-family="Consolas, monospace" font-size="9.5" font-weight="700">MTP-3* t=1: 219.8 (286 edit)</text>')
    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(123.9)+13:.1f}" fill="#fb923c" font-family="Consolas, monospace" font-size="9.5">123.9</text>')
    parts.append(f'  <text x="{d_xs[9]:.1f}" y="{d_fy(154.7)+15:.1f}" text-anchor="middle" fill="#fb923c" font-family="Consolas, monospace" font-size="9.5" font-weight="700">0K: 154.7</text>')
    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(95.0)-8:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.5">95.0</text>')
    parts.append(f'  <text x="{d_xs[9]:.1f}" y="{d_fy(129.7)-7:.1f}" text-anchor="middle" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.5" font-weight="700">128K: 129.7</text>')
    parts.append(f'  <text x="{d_xs[1]:.1f}" y="{d_fy(49.6)-8:.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.5">49.6 (ncmoe=20)</text>')
    parts.append(f'  <text x="{d_xs[3]+3:.1f}" y="{d_fy(67.9)+14:.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.5">67.9</text>')
    parts.append(f'  <text x="{d_xs[-1]+4:.1f}" y="{d_fy(95.0):.1f}" text-anchor="end" fill="#34d399" font-family="Consolas, monospace" font-size="10" font-weight="700">1M q4: 120.2 (2.42×)</text>')
    parts.append(f'  <text x="{d_xs[-1]+4:.1f}" y="{d_fy(81.0):.1f}" text-anchor="end" fill="#2dd4bf" font-family="Consolas, monospace" font-size="10" font-weight="700">1M Q8: 118.4 (+12.6!)</text>')

    # =========================================================================
    # PANEL 3 (BOTTOM FULL WIDTH): WHAT EACH PATCH GAINED + DISPATCH COLLAPSE
    # =========================================================================
    p3x, p3y, p3w, p3h = 36, 450, 1168, 1062
    parts.append(f'''
  <!-- PANEL 3: WHAT EACH PATCH GAINED + DISPATCH COLLAPSE -->
  <rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p3x+22}" y="{p3y+31}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15.5" font-weight="700">3. What Each Patch Gained — Attribution Breakdown &amp; Dispatch Collapse</text>
  <text x="{p3x+22}" y="{p3y+50}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">Grouped only where tightly coupled (0001–11); individual per-patch gains shown for every recent optimization (0012 → 0028 + *Dec 7 MTP Weights)</text>''')

    # 2 columns of crisp patch cards (6 left = 0001..0011, 7 right = 0012..0018)
    left_cards = [
        ("0001–02", "Sparse QSA Prefill + W32 Q6_K", "+1,399 pp 128K", "#38bdf8", "#082f49", "Top-2051 sparse prefill, direct q8_0 indexer, half-wave Q6_K"),
        ("0003–04", "5 Kernel Fusions + W32 Q4_K", "+11.2 t/s · -418 disp", "#fb923c", "#431407", "HC_POST_SIGMOID, MUL_MAT_SCALE, GDN in-place (-30 CPYs)"),
        ("0005–06", "Zero-Stall MoE + TOP_K_CELLS", "+18.3 t/s 1M · -939 MiB", "#34d399", "#052e16", "Pinned host maps/scales; kills 1 GiB dense f16 QSA mask"),
        ("0007–08", "CM1 WMMA Indexer + MTP #33778", "4.7× Idx · 164.4 MTP", "#c084fc", "#2e1065", "Indexer 18.8→4.0 ms (+400 pp @ 256K); full-width MTP"),
        ("0009", "Opt-In Looped-Qwen4 v4 (T=2/3)", "77–121 t/s · 0 CPU split", "#f472b6", "#4a044e", "Middle-16 recurrent depth sidecar (+18.3 pp LCBv6), 0 cost off"),
        ("0010–11", "--qsa-kv-host + kpool Fix", "+40.5 t/s 1M · ncmoe=0!", "#34d399", "#052e16", "DDR5 sparse QSA KV + -2.7 GiB @ 4× agents (322/300 t/s)"),
    ]

    right_cards = [
        ("0012", "Fused Q6_K HC_PRE + GDN Pre-Ops", "+3.1 0K · +7.1 128K · -290 d", "#38bdf8", "#082f49", "Wave32 HC_PRE (684→407 µs) + GDN pre-ops (775→244 µs)"),
        ("0013", "Fused Routed MoE IQ4_XS GLU", "+3.4 0K · +5.5 1M · -111 d", "#fb923c", "#431407", "124→40 VGPRs (31%→100% Wave64 occ) + SIGMOID_MUL_ADD"),
        ("0014", "HC_POST+RMS & F32 ShExp GLU", "+2.2 0K · -189 disp", "#fb923c", "#431407", "Dual-out HC_POST (658→288 µs) + zero-barrier F32 Q8_0 GLU"),
        ("0015", "Dual-Tile GLU + Ramp Submit", "+5.7 0K · +5.5 128K · +3.6 1M", "#f59e0b", "#451a03", "Load-overlapped IQ4_XS (790→701 µs) + 32→160→400 submit"),
        ("0016", "Fused MoE Router+TopK + Fast CPU", "+3.6 0K · +1.9 128K · -40 d", "#38bdf8", "#082f49", "MUL_MAT_TOPK_MOE (483→337 µs, 51 VGPRs) + fast record/elide"),
        ("0017", "Fixed-K GEMVs + Hoisted QSA", "+155 pp 1M · +1.6 tg · -30 d", "#34d399", "#052e16", "0-spill Q5_K(43)/Q4_K(53)/IQ4_XS(30) + MTP-2 201 t/s edit"),
        ("0018", "VRAM QSA Row Mirror (43 MiB)", "+12.6 t/s 1M Q8 · 120.2 q4!", "#2dd4bf", "#042f2e", "1M Q8 FA 1,098→801 µs (1.37×): Q8 now 98.5% of q4 speed!"),
        ("0019", "One-Sync Fused MTP-1 + argmax_wide", "181.1 fresh · 191.0 edit!", "#c084fc", "#2e1065", "blk.40 in target KV (0 ctx_dft) + 22-VGPR argmax (+23.4 t/s!)"),
        ("0020", "Loop4-HC v3.0 (Depth-AttnRes+Split)", "81.0 tg · 2,451 pp (1.5×!)", "#f472b6", "#4a044e", "--qwen4-loop-decode-only: 53K needle @ 19.5 GiB, 1.5× prefill"),
        ("0021", "D-MTP Block-Diffusion (n=3/5/7)", "372.9 edit · 172.5 fresh!", "#2dd4bf", "#042f2e", "111-tensor 359M D-MTP + post_next_hc_mix taps + fused (T1,h_MTP)"),
        ("0022", "Hot-Vocab Shortlist + Q8 N≥5 Fix", "+10 MTP edit · +63 D-MTP!", "#34d399", "#052e16", "8K Q6_K shortlist (201.2 edit) + Q8_0 rows=2 (+20% D-MTP n=7!)"),
        ("0023", "D-MTP Hot-Vocab Shortlist (16K)", "183 fresh · 381.9 edit!", "#2dd4bf", "#042f2e", "Draft lm_head 744→24 µs (31×), TOP_K 391→12 µs; +22% n=7 fresh!"),
        ("0024", "GPU temp/top-k/top-p in Fused MTP-1", "116→190 t/s t=1 (+64%!)", "#c084fc", "#2e1065", "sample_top_k.comp (15 VGPRs, 0 spills): 1 graph/step at temp=1.0!"),
        ("0025", "Multi-Token N=2..8 HC_PRE+HC_POST", "395.5 D-MTP · 198.5 MTP3*", "#34d399", "#052e16", "Dual T=1 210.8 (+3.5%), Dual Loop3 117.0 (+3.5%), 49 RGA 0-spill!"),
        ("0026", "Fast GPU MTP-2..4 + 32K Shortlist", "219.8 t=1 · 286 edit · 225@53K!", "#c084fc", "#2e1065", "GPU ctx_dft rows + 32K SL + Ngram+MTP3* 568 edit + multi-stream Loop split"),
        ("0027", "RDNA 3 W32 CM1 Prefill (Q5+Q8LM)", "3,272 pp @ 53K (+1.65%!)", "#38bdf8", "#082f49", "Q8_0 low-M (-19.6%) + Q5_K (-7.0%) W32 CM1: 0 spills, 2,865/3,272 @ 53K"),
        ("0028", "Compact QSA Idx + Lean MTP ctx_dft", "-2.6 GiB · Work +45–111%!", "#fb923c", "#431407", "Raw idx->SysMem, 1/8 compact kpool (2448→306 MiB): Work 512K 2× Loop T=3 159 t/s!"),
    ]

    # Render Left Column (Foundations 0001..0011) + Dispatch Collapse Mini-Bar at bottom-left
    lx, ly0, lw, lh = p3x + 22, p3y + 82, 548, 49
    parts.append(f'  <text x="{lx}" y="{ly0-6}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.6">ARCHITECTURE &amp; MEMORY MILESTONES (0001 → 0011)</text>')
    for idx, (pid, title, gain, fg, bgp, desc) in enumerate(left_cards):
        cy = ly0 + 4 + idx * (lh + 7)
        parts.append(f'''  <g transform="translate({lx}, {cy})">
    <rect width="{lw}" height="{lh}" rx="8" fill="#0e1729" stroke="#1e293b"/>
    <rect x="8" y="8" width="58" height="20" rx="5" fill="{bgp}" stroke="{fg}" stroke-opacity="0.5"/>
    <text x="37" y="21.5" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(pid)}</text>
    <text x="76" y="21" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">{esc(title)}</text>
    <text x="{lw-10}" y="21" text-anchor="end" fill="{fg}" font-family="Consolas, monospace" font-size="11" font-weight="700">{esc(gain)}</text>
    <text x="76" y="39" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">{esc(desc)}</text>
  </g>''')

    # Dispatch collapse bar underneath left column
    dy_bar = ly0 + 4 + 6 * (lh + 7) + 6
    parts.append(f'''  <g transform="translate({lx}, {dy_bar})">
    <rect width="{lw}" height="52" rx="8" fill="#071e17" stroke="#10b981" stroke-opacity="0.55"/>
    <text x="12" y="19" fill="#6ee7b7" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">VULKAN DISPATCH COLLAPSE (MEASURED VIA GGML_VK_PERF_LOGGER=1)</text>
    <text x="12" y="39" fill="#34d399" font-family="Consolas, monospace" font-size="12.5" font-weight="700">Short-ctx: 1,974 → ~878 (-55.5%)  ·  1M: 1,828 → 1,168 (-36.1%)</text>
  </g>''')

    # Speculative & Launcher Summary card underneath dispatch collapse
    dy_spec = dy_bar + 62
    parts.append(f'''  <g transform="translate({lx}, {dy_spec})">
    <rect width="{lw}" height="146" rx="8" fill="#0b172a" stroke="#2dd4bf" stroke-opacity="0.45"/>
    <text x="14" y="21" fill="#5eead4" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.5">SPECULATIVE &amp; RECURRENT PROFILES (128K–512K --qsa-kv-host, ncmoe=0)</text>
    <text x="14" y="42" fill="#e2e8f0" font-family="Consolas, monospace" font-size="11.0">-Profile balanced   : Fused MTP-1 + GPU t=1 → 184 t=1 / 187 f0 / 211 edit</text>
    <text x="14" y="61" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.0">-MtpDraftMax 3*     : 0026 Fast MTP-3 + 32K → 220 t=1 / 214 f0 / 286 edit</text>
    <text x="14" y="80" fill="#fb923c" font-family="Consolas, monospace" font-size="11.0">ngram-mod,draft-mtp*: 0026 + 32K SL (n=3)   → 219 t=1 / 568 edit (289/289)</text>
    <text x="14" y="99" fill="#34d399" font-family="Consolas, monospace" font-size="11.0">-Dmtp -DmtpDraftMax 7: D-MTP + 16K + N=8    → 395.5 edit (20.6 GiB VRAM)</text>
    <text x="14" y="118" fill="#f472b6" font-family="Consolas, monospace" font-size="11.0">start_qwen4_work*   : 512K Q8+Idx, 2× Loop T=3+MTP3 → 159 2s / 117 1s (20.7G!)</text>
    <text x="14" y="137" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.4">53K Sparse Needle + MTP-3* (0026): 224.7 tok/s decode · 3,272 pp (ub=1024)</text>
  </g>''')

    # Model-Weights Attribution Box (Benchmark Hygiene: Dec 7 Official MTP Update)
    dy_wt = dy_spec + 156
    parts.append(f'''  <g transform="translate({lx}, {dy_wt})">
    <rect width="{lw}" height="82" rx="8" fill="#1c1507" stroke="#fbbf24" stroke-opacity="0.55"/>
    <text x="14" y="21" fill="#fcd34d" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.4">*MODEL WEIGHTS NOTE: DEC 7 OFFICIAL QWEN4 MTP UPDATE (e45bb95)</text>
    <text x="14" y="40" fill="#fde68a" font-family="Segoe UI, Arial, sans-serif" font-size="10.8">Grafted via Unsloth MTP/graft_mtp.py (0.59 GB blk.40, SHA-256 verified).</text>
    <text x="14" y="57" fill="#d6c592" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Raises MTP-3 acceptance 87/49/16% → 85/68/54% (mean 2.51 → 3.07 tok/step).</text>
    <text x="14" y="73" fill="#d6c592" font-family="Segoe UI, Arial, sans-serif" font-size="10.2">Kept separate from code gains: 0024–0028 A/Bs ran on identical weights!</text>
  </g>''')

    # Render Right Column (Individual Recent Patches 0012..0028)
    rx, ry0, rw, rh = p3x + 592, p3y + 82, 554, 51
    parts.append(f'  <text x="{rx}" y="{ry0-6}" fill="#7dd3fc" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.6">INDIVIDUAL KERNEL, SPECULATIVE &amp; LOOP PATCHES (0012 → 0028)</text>')
    for idx, (pid, title, gain, fg, bgp, desc) in enumerate(right_cards):
        cy = ry0 + 4 + idx * (rh + 6)
        parts.append(f'''  <g transform="translate({rx}, {cy})">
    <rect width="{rw}" height="{rh}" rx="8" fill="#0e1729" stroke="#1e293b"/>
    <rect x="0" y="0" width="3.5" height="{rh}" rx="2" fill="{fg}"/>
    <rect x="10" y="8" width="44" height="20" rx="5" fill="{bgp}" stroke="{fg}" stroke-opacity="0.55"/>
    <text x="32" y="21.5" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(pid)}</text>
    <text x="64" y="21" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">{esc(title)}</text>
    <text x="{rw-10}" y="21" text-anchor="end" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(gain)}</text>
    <text x="64" y="40" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">{esc(desc)}</text>
  </g>''')

    parts.append("</svg>")
    return "\n".join(parts)


def main():
    (ASSETS / "benchmark-showcase.svg").write_text(build_benchmark_showcase(), encoding="utf-8")
    (ASSETS / "optimization-trajectory.svg").write_text(build_optimization_trajectory(), encoding="utf-8")
    print("Generated assets/benchmark-showcase.svg and assets/optimization-trajectory.svg")


if __name__ == "__main__":
    main()
