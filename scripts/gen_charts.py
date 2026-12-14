"""Generate publication-grade SVG benchmark, trajectory, and multi-agent charts for qwen-rdna3-exp."""
from pathlib import Path
import html

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def build_benchmark_showcase() -> str:
    W, H = 1240, 660

    prefill_rows = [
        ("pp2048 (ub=2048, 0033)", 3431, 4862, "+41.7%*", "orange"),
        ("53K Sparse (ub=2048)", 1880, 3479, "1.85×", "orange"),
        ("128K Context (pp512)", 781, 2544, "3.26×", "cyan"),
        ("200K Context (pp512)", 622, 2242, "3.61×", "cyan"),
        ("1M q4_0 (ncmoe=0)", 1147, 2802, "2.44×", "green"),
        ("1M Q8_0 (ncmoe=0)", None, 2491, "Q8 KV", "teal"),
    ]

    decode_rows = [
        ("0K Base (tg128, 0031)", 123.9, 166.9, "+34.7%", "orange"),
        ("128K Base (tg128)", 95.0, 129.7, "+36.5%", "orange"),
        ("1M q4 / Q8 (Mirror)", 49.6, 120.2, "Q8 118.4", "green"),
        ("512K Work Loop T=3 (1s)", 77.2, 133.4, "+72.8%", "cyan"),
        ("512K Work Loop T=3 (2s)", 109.8, 206.2, "+87.8%!", "cyan"),
        ("512K Swift Work (1s t=1)", 175.2, 212.8, "270 edit", "purple"),
        ("Built-in MTP-3* (0034)", 141.7, 293.6, "249 t=1!", "cyan"),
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
  <text x="36" y="72" fill="#94a3b8" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="13">Patches 0001–0034 · UD-IQ4_XS + Q8_0 PLE · Prefill CM1 Stack (0033) + N=1..4 Megakernels (0031/0034) + One-Sync MTP-3* · 0 Spills</text>
  <rect x="970" y="25" width="234" height="34" rx="17" fill="#0c223d" stroke="#38bdf8" stroke-opacity="0.65" stroke-width="1.2"/>
  <text x="1087" y="47" text-anchor="middle" fill="#7dd3fc" font-family="Consolas, monospace" font-size="12.5" font-weight="700">~428 dispatches/tok (-78.3%)</text>
''']

    kpis = [
        ("53K / pp2048 PREFILL", "3,479 / 4,862", "0033: 1.85× stock 53K · +41.7% pp2048", "#38bdf8"),
        ("0K / 1M DECODE (ncmoe=0)", "166.9 / 120.2", "0031: +34.7% 0K · 1M Q8 118.4 (2.42×)", "#34d399"),
        ("WORK 512K (LOOP / SWIFT)", "206.2 / 232.4", "0034 2s mix · 133/213 1s · <21 GiB!", "#fb923c"),
        ("MTP-3* / D-MTP / NGRAM", "294 / 396 / 568", "MTP-3* 249 t=1 · D-MTP 396 · Ngram 568", "#c084fc"),
    ]
    kx = 36
    kw = 278
    gap = 18.67
    for idx, (title, val, sub, color) in enumerate(kpis):
        x = kx + idx * (kw + gap)
        parts.append(f'''  <g transform="translate({x:.1f}, 94)">
    <rect width="{kw}" height="86" rx="12" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
    <rect x="0" y="0" width="4" height="86" rx="2" fill="{color}"/>
    <text x="18" y="25" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700" letter-spacing="0.5">{esc(title)}</text>
    <text x="18" y="57" fill="{color}" font-family="Consolas, monospace" font-size="26" font-weight="700">{esc(val)}</text>
    <text x="18" y="75" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="11">{esc(sub)}</text>
  </g>''')

    # LEFT PANEL: PROMPT PREFILL
    px, py, pw, ph = 36, 200, 574, 434
    parts.append(f'''
  <!-- Left Panel: Prompt Prefill -->
  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{px+22}" y="{py+32}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">Prompt Prefill Throughput (tok/s · Higher is Better)</text>
  <text x="{px+22}" y="{py+51}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">F16 CM1 GDN (1.91×) + BF16→F16 WMMA + IQ4_XS GLU + PLE dwconv (37×)</text>''')

    parts.append(f'''  <rect x="{px+22}" y="{py+64}" width="12" height="7" rx="2" fill="#475569"/>
  <text x="{px+39}" y="{py+71}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Stock / Pre-Opt (*0032 ub512)</text>
  <rect x="{px+192}" y="{py+64}" width="12" height="7" rx="2" fill="url(#gCyan)"/>
  <text x="{px+209}" y="{py+71}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Custom RDNA 3 (Patches 0001–0034)</text>''')

    pbar_x = px + 186
    pmax_w = 242.0
    pmax_v = 5000.0
    for tick in [0, 1000, 2000, 3000, 4000, 5000]:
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
        bx = px + pw - 80
        parts.append(f'  <rect x="{bx}" y="{y+2}" width="64" height="21" rx="10.5" fill="{bg_pill}" stroke="{fg}" stroke-opacity="0.55" stroke-width="1"/>')
        parts.append(f'  <text x="{bx+32}" y="{y+16}" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(badge)}</text>')

    # RIGHT PANEL: DECODE THROUGHPUT
    dx, dy, dw, dh = 630, 200, 574, 434
    parts.append(f'''
  <!-- Right Panel: Decode Throughput -->
  <rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="14" fill="url(#cardBg)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{dx+22}" y="{dy+32}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">Decode Throughput (tok/s · Higher is Better)</text>
  <text x="{dx+22}" y="{dy+51}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">N=1..4 Megakernels (-78% disp) + One-Sync MTP-3 (0032) + sdot MoE (0034)</text>''')

    parts.append(f'''  <rect x="{dx+22}" y="{dy+64}" width="12" height="7" rx="2" fill="#475569"/>
  <text x="{dx+39}" y="{dy+71}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Stock / Pre-Opt</text>
  <rect x="{dx+142}" y="{dy+64}" width="12" height="7" rx="2" fill="url(#gOrange)"/>
  <text x="{dx+159}" y="{dy+71}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Custom RDNA 3 (Patches 0001–0034)</text>''')

    dbar_x = dx + 190
    dmax_w = 236.0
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
        parts.append(f'  <text x="{dx+22}" y="{y+13}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11.8" font-weight="600">{esc(label)}</text>')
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
    W, H = 1240, 1340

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
  </defs>

  <rect width="{W}" height="{H}" rx="18" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{H}" rx="18" fill="url(#topGlow)"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Header -->
  <text x="36" y="46" fill="#f8fafc" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="23" font-weight="700" letter-spacing="-0.3">Patch-by-Patch Optimization Trajectory (Stock 0570c97 → Patch 0034)</text>
  <text x="36" y="68" fill="#94a3b8" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="12.5">RX 7900 XTX (gfx1100, Vulkan, Windows 11) · Qwen4-35B-A3B UD-IQ4_XS · *Dec 7 Official MTP Weights Marked Separately · 0 VGPR Spills</text>
''']

    # =========================================================================
    # PANEL 1 (TOP LEFT): PROMPT PREFILL PROGRESSION (Stock -> 0033)
    # =========================================================================
    p1x, p1y, p1w, p1h = 36, 88, 574, 342
    parts.append(f'''
  <!-- PANEL 1: PREFILL -->
  <rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p1x+20}" y="{p1y+30}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">1. Prompt Prefill Progression (tok/s, Stock → 0033)</text>
  <g font-family="Segoe UI, Arial, sans-serif" font-size="11">
    <circle cx="{p1x+26}" cy="{p1y+50}" r="4" fill="#fb923c"/><text x="{p1x+36}" y="{p1y+54}" fill="#cbd5e1">53K Sparse</text>
    <circle cx="{p1x+120}" cy="{p1y+50}" r="4" fill="#34d399"/><text x="{p1x+130}" y="{p1y+54}" fill="#cbd5e1">1M q4_0 (53K)</text>
    <circle cx="{p1x+234}" cy="{p1y+50}" r="4" fill="#38bdf8"/><text x="{p1x+244}" y="{p1y+54}" fill="#cbd5e1">128K (pp512)</text>
    <circle cx="{p1x+344}" cy="{p1y+50}" r="4" fill="#2dd4bf"/><text x="{p1x+354}" y="{p1y+54}" fill="#cbd5e1">1M Q8_0 (53K)</text>
  </g>''')

    px0, px1 = p1x + 58, p1x + p1w - 26
    py0, py1 = p1y + 72, p1y + 286  # 500 .. 3700
    p_vmin, p_vmax = 500.0, 3700.0

    def p_fy(v):
        return py1 - (v - p_vmin) / (p_vmax - p_vmin) * (py1 - py0)

    for v in [500, 1000, 1500, 2000, 2500, 3000, 3500]:
        yy = p_fy(v)
        dash = "" if v == 500 else ' stroke-dasharray="3,4"'
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{v:,}</text>')

    p_labels = [
        ("Stock", ""),
        ("01-02", "Sparse"),
        ("03-04", "Fuse"),
        ("05-06", "TopK"),
        ("07-08", "WMMA"),
        ("10-11", "SysKV"),
        ("12-17", "FixK"),
        ("0018", "Mirr"),
        ("0027", "W32"),
        ("0033", "CM1+"),
    ]
    n_p = len(p_labels)
    p_xs = [px0 + i * (px1 - px0) / (n_p - 1) for i in range(n_p)]
    for x, (top, bot) in zip(p_xs, p_labels):
        parts.append(f'  <text x="{x:.1f}" y="{py1+19}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="8.8">{top}</text>')
        if bot:
            parts.append(f'  <text x="{x:.1f}" y="{py1+33}" text-anchor="middle" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="8.0">{bot}</text>')

    s_53k = [1880, 2350, 2380, 2380, 2780, 2780, 2780, 2824, 3272, 3479]
    s_128k = [781, 2180, 2310, 2310, 2544, 2544, 2544, 2544, 2544, 2544]
    s_1m_q4 = [1147, 1147, 1147, 1267, 1381, 2626, 2781, 2802, 2802, 2802]
    s_1m_q8 = [(5, 2313), (6, 2491), (7, 2491), (8, 2491), (9, 2491)]

    area_pts = " ".join(f"{x:.1f},{p_fy(v):.1f}" for x, v in zip(p_xs, s_53k))
    parts.append(f'  <polygon points="{p_xs[0]:.1f},{py1} {area_pts} {p_xs[-1]:.1f},{py1}" fill="url(#areaCyan)"/>')

    for series, color, w_stroke in [(s_128k, "#38bdf8", 2.1), (s_1m_q4, "#34d399", 2.5), (s_53k, "#fb923c", 2.8)]:
        pts = " ".join(f"{x:.1f},{p_fy(v):.1f}" for x, v in zip(p_xs, series))
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{w_stroke}" stroke-linejoin="round" points="{pts}"/>')
        for i, (x, v) in enumerate(zip(p_xs, series)):
            r = 4.2 if i in (0, n_p - 1) or (series is s_1m_q4 and i == 5) else 2.6
            parts.append(f'  <circle cx="{x:.1f}" cy="{p_fy(v):.1f}" r="{r}" fill="{color}" stroke="#0b1322" stroke-width="1"/>')

    q8_pts = " ".join(f"{p_xs[i]:.1f},{p_fy(v):.1f}" for i, v in s_1m_q8)
    parts.append(f'  <polyline fill="none" stroke="#2dd4bf" stroke-width="2.0" stroke-dasharray="5,3" points="{q8_pts}"/>')
    for i, v in s_1m_q8:
        parts.append(f'  <circle cx="{p_xs[i]:.1f}" cy="{p_fy(v):.1f}" r="3.2" fill="#2dd4bf" stroke="#0b1322" stroke-width="1"/>')

    parts.append(f'  <text x="{p_xs[0]+4:.1f}" y="{p_fy(1880)-9:.1f}" fill="#fb923c" font-family="Consolas, monospace" font-size="9.5">1,880</text>')
    parts.append(f'  <text x="{p_xs[4]:.1f}" y="{p_fy(2780)-10:.1f}" text-anchor="middle" fill="#fb923c" font-family="Consolas, monospace" font-size="9.2" font-weight="700">2,780</text>')
    parts.append(f'  <text x="{p_xs[0]+6:.1f}" y="{p_fy(781)+14:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.5">781</text>')
    parts.append(f'  <text x="{p_xs[2]:.1f}" y="{p_fy(1147)+15:.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.2">1,147 (ncmoe=20)</text>')
    parts.append(f'  <text x="{p_xs[5]+4:.1f}" y="{p_fy(1960):.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.2" font-weight="700">0010: +1,245!</text>')
    parts.append(f'  <text x="{p_xs[-1]:.1f}" y="{p_fy(3479)-10:.1f}" text-anchor="end" fill="#fb923c" font-family="Consolas, monospace" font-size="9.8" font-weight="700">53K: 3,479 (1.85×) · pp2048: 4,862!</text>')
    parts.append(f'  <text x="{p_xs[-1]-4:.1f}" y="{p_fy(2802)-9:.1f}" text-anchor="end" fill="#34d399" font-family="Consolas, monospace" font-size="9.2" font-weight="700">1M q4: 2,802 (2.44×)</text>')
    parts.append(f'  <text x="{p_xs[-1]-4:.1f}" y="{p_fy(2491)+16:.1f}" text-anchor="end" fill="#2dd4bf" font-family="Consolas, monospace" font-size="9.2" font-weight="700">1M Q8: 2,491 · 128K: 2,544</text>')

    # =========================================================================
    # PANEL 2 (TOP RIGHT): DECODE THROUGHPUT PROGRESSION (Stock -> 0034)
    # =========================================================================
    p2x, p2y, p2w, p2h = 630, 88, 574, 342
    parts.append(f'''
  <!-- PANEL 2: DECODE -->
  <rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p2x+20}" y="{p2y+30}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">2. Decode Throughput Progression (Stock → Patch 0034)</text>
  <g font-family="Segoe UI, Arial, sans-serif" font-size="10.5">
    <circle cx="{p2x+24}" cy="{p2y+50}" r="3.8" fill="#c084fc"/><text x="{p2x+33}" y="{p2y+53.5}" fill="#cbd5e1">MTP t=1</text>
    <circle cx="{p2x+102}" cy="{p2y+50}" r="3.8" fill="#fb923c"/><text x="{p2x+111}" y="{p2y+53.5}" fill="#cbd5e1">0K Base</text>
    <circle cx="{p2x+176}" cy="{p2y+50}" r="3.8" fill="#38bdf8"/><text x="{p2x+185}" y="{p2y+53.5}" fill="#cbd5e1">128K Base</text>
    <circle cx="{p2x+258}" cy="{p2y+50}" r="3.8" fill="#f472b6"/><text x="{p2x+267}" y="{p2y+53.5}" fill="#cbd5e1">Work 2s*</text>
    <circle cx="{p2x+336}" cy="{p2y+50}" r="3.8" fill="#34d399"/><text x="{p2x+345}" y="{p2y+53.5}" fill="#cbd5e1">1M q4_0</text>
  </g>''')

    dx0, dx1 = p2x + 52, p2x + p2w - 26
    dy0, dy1 = p2y + 72, p2y + 286  # 40 .. 270
    d_vmin, d_vmax = 40.0, 270.0

    def d_fy(v):
        return dy1 - (v - d_vmin) / (d_vmax - d_vmin) * (dy1 - dy0)

    for v in [40, 80, 120, 160, 200, 240]:
        yy = d_fy(v)
        dash = "" if v == 40 else ' stroke-dasharray="3,4"'
        parts.append(f'  <line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{dx0-8}" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{v}</text>')

    d_labels = [
        ("Stock", ""),
        ("03-04", "Fuse"),
        ("05-06", "MoE"),
        ("10-11", "SysKV"),
        ("12-14", "GDN+"),
        ("15-16", "TopK"),
        ("17-18", "Mirr"),
        ("19-22", "MTP1"),
        ("24-25", "t1*"),
        ("0026", "MTP3"),
        ("0028", "Work"),
        ("0031", "Mega"),
        ("0032", "1Sync"),
        ("0034", "N1-4"),
    ]
    n_d = len(d_labels)
    d_xs = [dx0 + i * (dx1 - dx0) / (n_d - 1) for i in range(n_d)]

    # Highlight band for recent megakernel + one-sync era (0028..0034)
    parts.append(f'  <rect x="{d_xs[10]-8:.1f}" y="{dy0}" width="{d_xs[-1]-d_xs[10]+16:.1f}" height="{dy1-dy0}" rx="6" fill="#38bdf8" fill-opacity="0.07"/>')
    parts.append(f'  <line x1="{(d_xs[7]+d_xs[8])/2:.1f}" y1="{dy0}" x2="{(d_xs[7]+d_xs[8])/2:.1f}" y2="{dy1}" stroke="#fbbf24" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.75"/>')
    parts.append(f'  <text x="{(d_xs[7]+d_xs[8])/2-5:.1f}" y="{d_fy(218):.1f}" text-anchor="end" fill="#fbbf24" font-family="Consolas, monospace" font-size="7.8" font-weight="700">*Dec7 MTP wts →</text>')
    parts.append(f'  <text x="{(d_xs[4]+d_xs[-1])/2:.1f}" y="{dy1-9}" text-anchor="middle" fill="#7dd3fc" fill-opacity="0.78" font-family="Segoe UI, Arial, sans-serif" font-size="8.3" font-weight="700">0031–0034: 0K 166.9 · MTP-3* 249 t=1 / 294 edit · Work 2s 206.2!</text>')

    for x, (top, bot) in zip(d_xs, d_labels):
        parts.append(f'  <text x="{x:.1f}" y="{dy1+19}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="7.8">{top}</text>')
        if bot:
            parts.append(f'  <text x="{x:.1f}" y="{dy1+33}" text-anchor="middle" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="7.3">{bot}</text>')

    d_mtp   = [141.7, 157.5, 157.5, 164.4, 164.4, 164.4, 164.4, 183.1, 198.5, 219.8, 219.8, 219.8, 249.1, 249.1]
    d_0k    = [123.9, 136.7, 136.7, 136.7, 145.4, 154.7, 154.2, 154.2, 154.2, 154.2, 154.2, 166.9, 166.9, 166.9]
    d_128k  = [95.0,  112.0, 112.0, 112.0, 122.3, 129.7, 129.7, 129.7, 129.7, 129.7, 129.7, 129.7, 129.7, 129.7]
    d_1m_q4 = [49.6,  49.6,  67.9,  108.4, 114.2, 117.8, 120.2, 120.2, 120.2, 120.2, 120.2, 120.2, 120.2, 120.2]
    # Work 512K Loop T=3 2s mix trajectory (pre-0028 -> 0028 -> 0032 -> 0034)
    d_work2s = [(9, 109.8), (10, 159.1), (12, 160.7), (13, 206.2)]

    d_area = " ".join(f"{x:.1f},{d_fy(v):.1f}" for x, v in zip(d_xs, d_1m_q4))
    parts.append(f'  <polygon points="{d_xs[0]:.1f},{dy1} {d_area} {d_xs[-1]:.1f},{dy1}" fill="url(#areaGreen)"/>')

    for series, color, w_stroke in [(d_mtp, "#c084fc", 2.5), (d_0k, "#fb923c", 2.3), (d_128k, "#38bdf8", 2.0), (d_1m_q4, "#34d399", 2.3)]:
        pts = " ".join(f"{x:.1f},{d_fy(v):.1f}" for x, v in zip(d_xs, series))
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{w_stroke}" stroke-linejoin="round" points="{pts}"/>')
        for i, (x, v) in enumerate(zip(d_xs, series)):
            r = 4.0 if i in (0, n_d - 1) or (series is d_0k and i == 11) or (series is d_mtp and i == 12) else 2.3
            parts.append(f'  <circle cx="{x:.1f}" cy="{d_fy(v):.1f}" r="{r}" fill="{color}" stroke="#0b1322" stroke-width="1"/>')

    # Work 2s pink trajectory
    w2_pts = " ".join(f"{d_xs[i]:.1f},{d_fy(v):.1f}" for i, v in d_work2s)
    parts.append(f'  <polyline fill="none" stroke="#f472b6" stroke-width="2.4" stroke-dasharray="5,3" points="{w2_pts}"/>')
    for i, v in d_work2s:
        parts.append(f'  <circle cx="{d_xs[i]:.1f}" cy="{d_fy(v):.1f}" r="3.6" fill="#f472b6" stroke="#0b1322" stroke-width="1"/>')

    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(141.7)-8:.1f}" fill="#c084fc" font-family="Consolas, monospace" font-size="9.3">141.7</text>')
    parts.append(f'  <text x="{d_xs[-1]-2:.1f}" y="{d_fy(249.1)-9:.1f}" text-anchor="end" fill="#c084fc" font-family="Consolas, monospace" font-size="9.5" font-weight="700">MTP-3* t=1: 249.1 (293.6 edit)</text>')
    parts.append(f'  <text x="{d_xs[-1]-6:.1f}" y="{d_fy(191.0):.1f}" text-anchor="end" fill="#f472b6" font-family="Consolas, monospace" font-size="9.3" font-weight="700">Work 2s: 206.2 (+28%)</text>')
    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(123.9)+13:.1f}" fill="#fb923c" font-family="Consolas, monospace" font-size="9.3">123.9</text>')
    parts.append(f'  <text x="{d_xs[11]-4:.1f}" y="{d_fy(166.9)-10:.1f}" text-anchor="middle" fill="#fb923c" font-family="Consolas, monospace" font-size="9.3" font-weight="700">0K: 166.9</text>')
    parts.append(f'  <text x="{d_xs[0]+4:.1f}" y="{d_fy(95.0)-7:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.3">95.0</text>')
    parts.append(f'  <text x="{d_xs[1]:.1f}" y="{d_fy(49.6)-7:.1f}" text-anchor="middle" fill="#34d399" font-family="Consolas, monospace" font-size="9.2">49.6 (ncmoe=20)</text>')
    parts.append(f'  <text x="{d_xs[-1]-2:.1f}" y="{d_fy(103.0):.1f}" text-anchor="end" fill="#34d399" font-family="Consolas, monospace" font-size="9.3" font-weight="700">1M q4/Q8: 120.2 / 118.4</text>')

    # =========================================================================
    # PANEL 3 (BOTTOM FULL WIDTH): BALANCED 2-COLUMN ATTRIBUTION (0001 -> 0034)
    # =========================================================================
    p3x, p3y, p3w, p3h = 36, 450, 1168, 868
    parts.append(f'''
  <!-- PANEL 3: ATTRIBUTION BREAKDOWN & DISPATCH COLLAPSE -->
  <rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="14" fill="url(#cardGrad)" stroke="#1e293b" stroke-width="1.2"/>
  <text x="{p3x+22}" y="{p3y+31}" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="15.5" font-weight="700">3. What Each Patch Gained — Attribution Breakdown (0001 → 0034) &amp; Dispatch Collapse</text>
  <text x="{p3x+22}" y="{p3y+50}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11.5">Left: Foundations &amp; Decode Fusions (0001–0020) + Summary · Right: Speculative, Prefill CM1 &amp; Megakernel Era (0021–0034)</text>''')

    left_cards = [
        ("0001–02", "Sparse QSA Prefill + W32 Q6_K", "+1,399 pp 128K", "#38bdf8", "#082f49", "Top-2051 sparse prefill, direct q8_0 indexer, half-wave Q6_K"),
        ("0003–04", "5 Kernel Fusions + W32 Q4_K", "+11.2 t/s · -418 disp", "#fb923c", "#431407", "HC_POST_SIGMOID, MUL_MAT_SCALE, GDN in-place (-30 CPYs)"),
        ("0005–06", "Zero-Stall MoE + TOP_K_CELLS", "+18.3 t/s 1M · -939 MiB", "#34d399", "#052e16", "Pinned host maps/scales; kills 1 GiB dense f16 QSA mask"),
        ("0007–08", "CM1 WMMA Indexer + MTP #33778", "4.7× Idx · 164.4 MTP", "#c084fc", "#2e1065", "Indexer 18.8→4.0 ms (+400 pp @ 256K); full-width MTP"),
        ("0009–11", "Loop v4 + --qsa-kv-host + kpool", "+40.5 t/s 1M · ncmoe=0!", "#34d399", "#052e16", "DDR5 sparse QSA KV + -2.7 GiB @ 4× agents (322/300 t/s)"),
        ("0012–14", "HC_PRE + GDN + MoE GLU + HC_POST", "+8.7 0K · -590 disp", "#38bdf8", "#082f49", "Routed IQ4_XS 31%→100% occ, dual-out HC_POST, F32 ShExp GLU"),
        ("0015–17", "Ramp Submit + Router+TopK + FixK", "+9.3 0K · +155 pp 1M", "#f59e0b", "#451a03", "MUL_MAT_TOPK_MOE + 0-spill Q5_K/Q4_K/IQ4_XS + hoisted FILL"),
        ("0018–20", "VRAM Mirror + Fused MTP-1 + Loop v3", "+12.6 1M Q8 · 191 edit", "#2dd4bf", "#042f2e", "1M Q8=98.5% of q4 · blk.40 in target KV · Loop v3 1.5× prefill"),
    ]

    right_cards = [
        ("0021", "D-MTP Block-Diffusion (n=3/5/7)", "372.9 edit · 172.5 fresh", "#2dd4bf", "#042f2e", "111-tensor 359M D-MTP + post_next_hc_mix taps + fused (T1,h_MTP)"),
        ("0022–23", "Hot-Vocab Shortlist + Q8 N≥5 Fix", "381.9 edit · 201 MTP1", "#34d399", "#052e16", "8K/16K Q6_K shortlist (lm_head 31× faster) + Q8_0 rows=2 fix"),
        ("0024", "GPU temp/top-k/top-p in Fused MTP-1", "116→190 t/s t=1 (+64%!)", "#c084fc", "#2e1065", "sample_top_k.comp (15 VGPRs, 0 spills): 1 graph/step at temp=1.0!"),
        ("0025", "Multi-Token N=2..8 HC_PRE+HC_POST", "395.5 D-MTP · 210.8 2×", "#34d399", "#052e16", "Dual T=1 210.8 (+3.5%), Dual Loop3 117.0 (+3.5%), 49 RGA 0-spill!"),
        ("0026", "Fast GPU MTP-2..4 + 32K Shortlist", "219.8 t=1 · 568 Ngram*", "#c084fc", "#2e1065", "GPU ctx_dft rows + 32K SL + Ngram+MTP3* 568 edit + multi-stream split"),
        ("0027", "RDNA 3 W32 CM1 Prefill (Q5+Q8LM)", "3,272 pp @ 53K (+1.65%)", "#38bdf8", "#082f49", "Q8_0 low-M (-19.6%) + Q5_K (-7.0%) W32 CM1: 0 spills, 2,865/3,272"),
        ("0028", "Compact QSA Idx + Lean MTP ctx_dft", "-2.6 GiB · Work +45–111%", "#fb923c", "#431407", "Raw idx->SysMem, 1/8 compact kpool (2448→306 MiB): Work 20.7 GiB!"),
        ("0029–30", "Oracle Tensor Dumper Tooling", "FNV-1a parity oracle", "#94a3b8", "#1e293b", "llama-dump-tensors qx-oracle-v1 with graph src/view_src links"),
        ("0031", "3 RDNA 3 Decode Megakernels", "166.9 0K (+10.7%) · -740 d", "#fb923c", "#431407", "moe_down_shared (W32) + gdn_mega (W64) + qsa_qkv_prep: ~428 disp/tok!"),
        ("0032", "True One-Sync MTP-2..4 + KV Catch-Up", "249 t=1 · Swift +21.5%!", "#c084fc", "#2e1065", "Folds catch-up + K=2..4 draft into 1 graph/sync: Swift 213 1s / 270 edit!"),
        ("0033", "RDNA 3 Prefill Stack (7 CM1 Kernels)", "4,862 pp · 3,479 53K!", "#38bdf8", "#082f49", "F16 CM1 GDN (1.91×) + BF16→F16 WMMA (12×) + IQ4_XS GLU + PLE dwconv (37×)"),
        ("0034", "N=1..4 Megakernels + sdot MoE Down", "Work 2s +28.3% (206.2)!", "#34d399", "#052e16", "v_dot4_i32_i8 MoE (55 VGPRs) + N=2..4 GDN/QSA/GLU: 133 1s · 176 ed · 294 MTP3*"),
    ]

    # Left Column (8 cards + Dispatch Collapse + Profile Summary + Weights Note)
    lx, ly0, lw, lh = p3x + 22, p3y + 82, 548, 50
    parts.append(f'  <text x="{lx}" y="{ly0-6}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.6">FOUNDATIONS, MEMORY &amp; FUSION MILESTONES (0001 → 0020)</text>')
    for idx, (pid, title, gain, fg, bgp, desc) in enumerate(left_cards):
        cy = ly0 + 4 + idx * (lh + 7)
        parts.append(f'''  <g transform="translate({lx}, {cy})">
    <rect width="{lw}" height="{lh}" rx="8" fill="#0e1729" stroke="#1e293b"/>
    <rect x="8" y="8" width="58" height="20" rx="5" fill="{bgp}" stroke="{fg}" stroke-opacity="0.5"/>
    <text x="37" y="21.5" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(pid)}</text>
    <text x="76" y="21" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="700">{esc(title)}</text>
    <text x="{lw-10}" y="21" text-anchor="end" fill="{fg}" font-family="Consolas, monospace" font-size="10.8" font-weight="700">{esc(gain)}</text>
    <text x="76" y="39" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">{esc(desc)}</text>
  </g>''')

    dy_bar = ly0 + 4 + len(left_cards) * (lh + 7) + 8
    parts.append(f'''  <g transform="translate({lx}, {dy_bar})">
    <rect width="{lw}" height="54" rx="8" fill="#071e17" stroke="#10b981" stroke-opacity="0.55"/>
    <text x="12" y="19" fill="#6ee7b7" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700">VULKAN DISPATCH COLLAPSE (MEASURED VIA GGML_VK_PERF_LOGGER=1)</text>
    <text x="12" y="40" fill="#34d399" font-family="Consolas, monospace" font-size="12.2" font-weight="700">0K N=1: 1,974 → ~428 (-78.3%!)  ·  N=4 MTP-3 Verify: -63% disp!</text>
  </g>''')

    dy_spec = dy_bar + 64
    parts.append(f'''  <g transform="translate({lx}, {dy_spec})">
    <rect width="{lw}" height="150" rx="8" fill="#0b172a" stroke="#2dd4bf" stroke-opacity="0.45"/>
    <text x="14" y="20" fill="#5eead4" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.5">VERIFIED LIVE PROFILES (PATCHES 0001–0034, ncmoe=0, 0 SPILL)</text>
    <text x="14" y="41" fill="#38bdf8" font-family="Consolas, monospace" font-size="10.8">Base 128K MTP-3*    : 249 t=1 · 293.6 edit · 3,479 53K pp (ub2048)</text>
    <text x="14" y="60" fill="#fb923c" font-family="Consolas, monospace" font-size="10.8">Base 512K Loop Work*: 133.4 1s · 175.6 edit · 206.2 2s mix (20.9G)</text>
    <text x="14" y="79" fill="#c084fc" font-family="Consolas, monospace" font-size="10.8">Swift 512K Q8 Work  : 212.8 1s · 270.0 edit · 232.4 2s · 211@53K</text>
    <text x="14" y="98" fill="#34d399" font-family="Consolas, monospace" font-size="10.8">ngram-mod,draft-mtp*: 219.3 t=1 · 568.1 edit (289/289) · 0 extra GB</text>
    <text x="14" y="117" fill="#2dd4bf" font-family="Consolas, monospace" font-size="10.8">D-MTP n=7 + 16K SL  : 395.5 edit · 183.5 fresh (n=5) · 20.6 GiB</text>
    <text x="14" y="136" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.4">Parity: 0033 -0.09% PPL · 0034 +0.22% ub=4 PPL · 3/3 53K needle exact</text>
  </g>''')

    dy_wt = dy_spec + 160
    parts.append(f'''  <g transform="translate({lx}, {dy_wt})">
    <rect width="{lw}" height="74" rx="8" fill="#1c1507" stroke="#fbbf24" stroke-opacity="0.55"/>
    <text x="14" y="20" fill="#fcd34d" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.4">*BENCHMARK HYGIENE: DEC 7 OFFICIAL QWEN4 MTP WEIGHTS (e45bb95)</text>
    <text x="14" y="39" fill="#fde68a" font-family="Segoe UI, Arial, sans-serif" font-size="10.6">Grafted via Unsloth MTP/graft_mtp.py (0.59 GB blk.40, 2.51 → 3.07 mean acc).</text>
    <text x="14" y="57" fill="#d6c592" font-family="Segoe UI, Arial, sans-serif" font-size="10.4">All Patch 0024–0034 A/Bs ran on identical weights — zero weight conflation!</text>
  </g>''')

    # Right Column (12 cards: 0021 -> 0034)
    rx, ry0, rw, rh = p3x + 592, p3y + 82, 554, 57
    parts.append(f'  <text x="{rx}" y="{ry0-6}" fill="#7dd3fc" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="0.6">SPECULATIVE, PREFILL CM1 STACK &amp; MEGAKERNEL ERA (0021 → 0034)</text>')
    for idx, (pid, title, gain, fg, bgp, desc) in enumerate(right_cards):
        cy = ry0 + 4 + idx * (rh + 6)
        parts.append(f'''  <g transform="translate({rx}, {cy})">
    <rect width="{rw}" height="{rh}" rx="8" fill="#0e1729" stroke="#1e293b"/>
    <rect x="0" y="0" width="3.5" height="{rh}" rx="2" fill="{fg}"/>
    <rect x="10" y="9" width="52" height="20" rx="5" fill="{bgp}" stroke="{fg}" stroke-opacity="0.55"/>
    <text x="36" y="22.5" text-anchor="middle" fill="{fg}" font-family="Consolas, monospace" font-size="10.2" font-weight="700">{esc(pid)}</text>
    <text x="72" y="22" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="11.8" font-weight="700">{esc(title)}</text>
    <text x="{rw-10}" y="22" text-anchor="end" fill="{fg}" font-family="Consolas, monospace" font-size="10.5" font-weight="700">{esc(gain)}</text>
    <text x="72" y="43" fill="#7c8ea6" font-family="Segoe UI, Arial, sans-serif" font-size="10.4">{esc(desc)}</text>
  </g>''')

    parts.append("</svg>")
    return "\n".join(parts)


def build_multi_agent_showcase() -> str:
    W, H = 1240, 468
    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <linearGradient id="bg2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070b14"/>
      <stop offset="55%" stop-color="#0d1424"/>
      <stop offset="100%" stop-color="#0b1120"/>
    </linearGradient>
    <linearGradient id="gGreen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="gPurple" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="gOrange" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ea580c"/><stop offset="100%" stop-color="#fb923c"/>
    </linearGradient>
    <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#2dd4bf"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" rx="18" fill="url(#bg2)"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <text x="36" y="46" fill="#f8fafc" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="22" font-weight="700">Multi-Agent Concurrency (-np 2 / -np 4) &amp; Loop4-HC v3.0 Work Profiles</text>
  <text x="36" y="68" fill="#94a3b8" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="13">RX 7900 XTX 24 GiB WDDM (~23.1 GiB ceiling) · All 2×/4× &amp; Loop Profiles 100% GPU MoE (ncmoe=0) via Patches 0009–0034</text>

  <!-- Left: Multi-Agent & Dual-Stream Work -->
  <rect x="36" y="92" width="574" height="346" rx="14" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>
  <text x="56" y="122" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">Parallel Streams &amp; 512K Work Profiles (Unified KV, ncmoe=0)</text>
  <text x="56" y="140" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11">Aggregate Decode tok/s · Compact kpool (0028) + N=1..4 Megakernels (0034)</text>

  <g font-family="Segoe UI, Arial, sans-serif" font-size="12">
    <text x="56" y="178" fill="#cbd5e1" font-weight="600">Solo Base (T=1, 0031)</text>
    <rect x="235" y="165" width="160" height="17" rx="4" fill="#334155"/>
    <text x="403" y="178" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5">166.9 tok/s · 19.4 GiB</text>

    <text x="56" y="226" fill="#cbd5e1" font-weight="600">2× Work Loop T=3 (512K)</text>
    <rect x="235" y="213" width="198" height="18" rx="4" fill="url(#gOrange)"/>
    <text x="243" y="226" fill="#431407" font-family="Consolas, monospace" font-size="11.5" font-weight="700">206.2 tok/s agg (+28%!)</text>
    <text x="235" y="245" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">20.94 GiB VRAM · Q8_0/Q8_0 + Q8 Idx + One-Sync MTP-3*</text>

    <text x="56" y="278" fill="#cbd5e1" font-weight="600">2× Swift Work (512K Q8)</text>
    <rect x="235" y="265" width="223" height="18" rx="4" fill="url(#gTeal)"/>
    <text x="243" y="278" fill="#042f2e" font-family="Consolas, monospace" font-size="11.5" font-weight="700">232.4 tok/s agg (211@53K)</text>
    <text x="235" y="297" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">20.46 GiB VRAM · -50.5% think tokens · One-Sync MTP-3</text>

    <text x="56" y="330" fill="#cbd5e1" font-weight="600">4× Agents · 256K / 512K</text>
    <rect x="235" y="317" width="310" height="18" rx="4" fill="url(#gGreen)"/>
    <text x="243" y="330" fill="#022c22" font-family="Consolas, monospace" font-size="11.5" font-weight="700">322.2 / 317.9 tok/s agg (80 ea)</text>
    <text x="235" y="349" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">19.34 / 19.92 GiB VRAM (~52 MiB/extra slot via 0011)</text>

    <text x="56" y="382" fill="#cbd5e1" font-weight="600">4× Agents · 1M Unified!</text>
    <rect x="235" y="369" width="288" height="18" rx="4" fill="url(#gBlue)"/>
    <text x="243" y="382" fill="#082f49" font-family="Consolas, monospace" font-size="11.5" font-weight="700">300.2 tok/s agg (75.1 ea)</text>
    <text x="235" y="401" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">21.04 GiB VRAM · 1,048,576 shared unified context</text>
  </g>

  <!-- Right: Loop4-HC v3.0 & Recurrent Depth -->
  <rect x="630" y="92" width="574" height="346" rx="14" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>
  <text x="650" y="122" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="700">Loop4-HC v3.0 Recurrent Depth + One-Sync MTP-3 (0009–0034)</text>
  <text x="650" y="140" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11">Middle-16 recurrence (72 eff. layers) · Depth-AttnRes + Prompt-Split (1.50× pp)</text>

  <g font-family="Segoe UI, Arial, sans-serif" font-size="11.8">
    <text x="650" y="178" fill="#cbd5e1" font-weight="600">Loop v3.0 T=3 (128K Base)</text>
    <rect x="854" y="165" width="102" height="18" rx="4" fill="url(#gPurple)"/>
    <text x="964" y="178" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.5" font-weight="700">81.0 tg · 2,451 pp (1.5×)</text>

    <text x="650" y="226" fill="#cbd5e1" font-weight="600">Loop v4 T=2 (56 eff. layers)</text>
    <rect x="854" y="213" width="122" height="18" rx="4" fill="url(#gPurple)"/>
    <text x="984" y="226" fill="#d8b4fe" font-family="Consolas, monospace" font-size="11.5" font-weight="700">97.0 tok/s (128K)</text>

    <text x="650" y="274" fill="#cbd5e1" font-weight="600">512K Loop T=3 + MTP-3* (t=1)</text>
    <rect x="854" y="261" width="168" height="18" rx="4" fill="url(#gBlue)"/>
    <text x="1030" y="274" fill="#38bdf8" font-family="Consolas, monospace" font-size="11.5" font-weight="700">133.4 t/s (136.9@53K)</text>

    <text x="650" y="322" fill="#cbd5e1" font-weight="600">512K Loop T=3 + MTP-3* (edit)</text>
    <rect x="854" y="309" width="221" height="18" rx="4" fill="url(#gGreen)"/>
    <text x="1083" y="322" fill="#34d399" font-family="Consolas, monospace" font-size="11.5" font-weight="700">175.6 t/s</text>
    <text x="854" y="341" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">+127% vs pre-0028 · 100% draft acc · 20.94 GiB</text>

    <text x="650" y="382" fill="#cbd5e1" font-weight="600">512K Loop T=3 + MTP-3* (2s)</text>
    <rect x="854" y="369" width="260" height="18" rx="4" fill="url(#gOrange)"/>
    <text x="862" y="382" fill="#431407" font-family="Consolas, monospace" font-size="11.5" font-weight="700">206.2 tok/s agg (+28.3% vs 0032!)</text>
    <text x="854" y="401" fill="#64748b" font-family="Consolas, monospace" font-size="10.5">Patch 0034 N=1..4 megakernels + sdot MoE down</text>
  </g>
</svg>'''
    ]
    return "\n".join(parts)


def main():
    (ASSETS / "benchmark-showcase.svg").write_text(build_benchmark_showcase(), encoding="utf-8")
    (ASSETS / "optimization-trajectory.svg").write_text(build_optimization_trajectory(), encoding="utf-8")
    (ASSETS / "multi-agent-showcase.svg").write_text(build_multi_agent_showcase(), encoding="utf-8")
    print("Generated all 3 SVGs: benchmark-showcase.svg, optimization-trajectory.svg, multi-agent-showcase.svg")


if __name__ == "__main__":
    main()
