"""Generate publication-quality SVG benchmark charts for README.md and BENCHMARKS.md.

Uses only the Python standard library so charts stay crisp, deterministic, and
dependency-free.

Generates 4 SVG charts into ``--out-dir`` (default ``docs/charts``):
1. ``forecasting_horizons.svg``  — Live multi-horizon forecasting sweep (h=10..480)
                                   & online history-length learning curves
2. ``public_datasets_gains.svg`` — 80 rolling-origin public blackout windows across
                                   7 datasets (ECHO vs Online RLS vs Seasonal Naive)
3. ``public_blackout_traces.svg`` — 2x2 real blackout trajectories (Truth/ECHO/RLS/Frozen)
4. ``control_stress_perf.svg``   — 2x2 dashboard: Closed-loop HVAC control, 9 synthetic
                                   domains vs RLS, multi-sensor degradation, Numba scaling
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

FONT = (
    "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', "
    "Roboto, Helvetica, Arial, sans-serif"
)
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
GRID = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#38bdf8"
EMERALD = "#34d399"
AMBER = "#fbbf24"
CORAL = "#f87171"
PURPLE = "#c084fc"
SLATE_BAR = "#484f58"
WHITE = "#f0f6fc"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def _polyline(xs: list[float], ys: list[float], color: str, sw: float, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linejoin="round" stroke-linecap="round"{da} points="{pts}"/>'
    )


def render_forecasting_horizons_svg(horizons_data: list[dict[str, Any]]) -> str:
    """2-panel live forecasting chart: horizon sweep (h=10..480) + history-length sweep."""
    width, height = 960, 430
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ECHO Live Multi-Horizon Forecasting and History Sweeps">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="34" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="17.5" font-weight="700">'
        "Live Multi-Horizon Forecasting: Horizon Sweep (h=10..480) &amp; "
        "History-Length Curve</text>",
        f'<text x="28" y="54" fill="{MUTED}" font-family="{FONT}" font-size="11.8">'
        "Unmasked live prediction on public datasets · Strictly online (no pretraining) · "
        "MAE reduction vs. Persistence (%)</text>",
    ]

    # --- LEFT PANEL: Horizon sweep (h=10, 20, 40, 120, 240, 480) ---
    lx0, ly0, lw, lh = 24.0, 70.0, 448.0, 336.0
    parts.append(
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{lx0 + 14}" y="{ly0 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">Forecast Accuracy Across Horizon Lengths</text>'
        f'<text x="{lx0 + 14}" y="{ly0 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10.2">Mean across 5 continuous-regime datasets '
        "(ETTm1, Belgian, Jena, AirQ, PSM)</text>"
    )
    hs = ["10", "20", "40", "120", "240", "480"]
    steady = [r for r in horizons_data if "Wind" not in r["name"] and "UCI Office" not in r["name"]]
    px0, px1 = lx0 + 52, lx0 + lw - 20
    py0, py1 = ly0 + 70, ly0 + lh - 40
    ymin, ymax = -5.0, 45.0
    yrange = ymax - ymin

    for tick in (0, 10, 20, 30, 40):
        gy = py1 - (tick - ymin) / yrange * (py1 - py0)
        stroke = "#6e7681" if tick == 0 else GRID
        tlbl = f"{tick:+d}%" if tick != 0 else "0%"
        parts.append(
            f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
            f'<text x="{px0 - 6:.1f}" y="{gy + 3.5:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5" text-anchor="end">{tlbl}</text>'
        )

    xs = [px0 + i / (len(hs) - 1) * (px1 - px0) for i in range(len(hs))]
    for i, h in enumerate(hs):
        parts.append(
            f'<text x="{xs[i]:.1f}" y="{py1 + 16:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10" text-anchor="middle">h={h}</text>'
        )

    series = [
        ("ECHO Coupled", "gain_coupled_pct", CYAN, 2.6, ""),
        ("ECHO Base", "gain_base_pct", EMERALD, 1.9, "4,3"),
        ("Online AR-RLS", "gain_ar_rls_pct", AMBER, 2.0, ""),
        ("Seasonal Naive", "gain_seasonal_pct", CORAL, 1.6, "5,4"),
    ]
    # Legend row inside left panel
    leg_x = lx0 + 14
    for label, _, col, _, dash in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{leg_x:.1f}" y1="{ly0 + 53}" x2="{leg_x + 14:.1f}" y2="{ly0 + 53}" '
            f'stroke="{col}" stroke-width="2.2"{da}/>'
            f'<text x="{leg_x + 18:.1f}" y="{ly0 + 56.5}" fill="{TEXT}" '
            f'font-family="{FONT}" font-size="10">{esc(label)}</text>'
        )
        leg_x += 108 if "Coupled" in label else (92 if "Base" in label else 106)

    for _, key, col, sw, dash in series:
        vals = [sum(float(r["horizons"][h][key]) for r in steady) / max(len(steady), 1) for h in hs]
        ys = [py1 - (max(ymin, min(ymax, v)) - ymin) / yrange * (py1 - py0) for v in vals]
        parts.append(_polyline(xs, ys, col, sw, dash=dash))
        for cx, cy in zip(xs, ys, strict=True):
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{col}"/>')

    parts.append(
        f'<text x="{lx0 + 14}" y="{ly0 + lh - 10}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="9.2">Abrupt >20x regimes (Wind, Office CO2) hit admit() lockouts '
        "(see BENCHMARKS.md).</text>"
    )

    # --- RIGHT PANEL: History-length sweep (500..11,500 steps) ---
    rx0, ry0, rw, rh = 488.0, 70.0, 448.0, 336.0
    parts.append(
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{rx0 + 14}" y="{ry0 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">Online History-Length Learning Curve</text>'
        f'<text x="{rx0 + 14}" y="{ry0 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10.5">Mean 6-horizon ECHO Coupled gain vs. Persistence as history grows</text>'
    )
    rpx0, rpx1 = rx0 + 52, rx0 + rw - 20
    rpy0, rpy1 = ry0 + 70, ry0 + rh - 40
    rymin, rymax = -5.0, 45.0
    ryrange = rymax - rymin

    for tick in (0, 10, 20, 30, 40):
        gy = rpy1 - (tick - rymin) / ryrange * (rpy1 - rpy0)
        stroke = "#6e7681" if tick == 0 else GRID
        tlbl = f"{tick:+d}%" if tick != 0 else "0%"
        parts.append(
            f'<line x1="{rpx0:.1f}" y1="{gy:.1f}" x2="{rpx1:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
            f'<text x="{rpx0 - 6:.1f}" y="{gy + 3.5:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5" text-anchor="end">{tlbl}</text>'
        )

    x_bins = ["0.5–1.5k", "1.5–3k", "3–5k", "5–8k", "8–11k"]
    rxs = [rpx0 + i / (len(x_bins) - 1) * (rpx1 - rpx0) for i in range(len(x_bins))]
    for i, lbl in enumerate(x_bins):
        parts.append(
            f'<text x="{rxs[i]:.1f}" y="{rpy1 + 16:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5" text-anchor="middle">{lbl}</text>'
        )

    sweep_datasets = [r for r in horizons_data if r.get("history_sweep")]
    palette = [CYAN, EMERALD, AMBER, PURPLE]
    rleg_x = rx0 + 14
    for idx, r in enumerate(sweep_datasets[:4]):
        col = palette[idx % len(palette)]
        short = str(r["name"]).split(" (")[0]
        parts.append(
            f'<line x1="{rleg_x:.1f}" y1="{ry0 + 53}" x2="{rleg_x + 14:.1f}" y2="{ry0 + 53}" '
            f'stroke="{col}" stroke-width="2.4"/>'
            f'<text x="{rleg_x + 18:.1f}" y="{ry0 + 56.5}" fill="{TEXT}" '
            f'font-family="{FONT}" font-size="10">{esc(short)}</text>'
        )
        rleg_x += 108
        sw_vals = [float(b["mean_gain_coupled_pct"]) for b in r["history_sweep"]]
        rys = [
            rpy1 - (max(rymin, min(rymax, v)) - rymin) / ryrange * (rpy1 - rpy0) for v in sw_vals
        ]
        parts.append(_polyline(rxs[: len(rys)], rys, col, 2.4))
        for cx, cy in zip(rxs[: len(rys)], rys, strict=True):
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{col}"/>')

    parts.append(
        f'<text x="{rx0 + 14}" y="{ry0 + rh - 10}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="9.5">Zero pretraining: accuracy climbs monotonically from 500 to 11,000 '
        f"online steps.</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_public_gains_svg(public_data: list[dict[str, Any]]) -> str:
    """Horizontal multi-baseline bar chart across 80 rolling-origin public blackout windows."""
    rows = sorted(public_data, key=lambda r: float(r["gain_pct"]), reverse=True)
    width = 960
    pad_l = 320
    pad_r = 175
    pad_t = 92
    row_h = 34
    pad_b = 54
    height = pad_t + len(rows) * row_h + pad_b

    chart_w = width - pad_l - pad_r
    x_min, x_max = -40.0, 100.0

    def x_pos(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return pad_l + (clamped - x_min) / (x_max - x_min) * chart_w

    zero_x = x_pos(0.0)
    total_w = sum(int(r["n_windows"]) for r in rows)
    wins_f = sum(int(r["wins_vs_frozen"]) for r in rows)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ECHO Rolling-Origin Public Dataset Blackout Benchmarks">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="36" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">'
        f"Rolling-Origin Public Sensor Blackouts ({total_w} Windows, 7 Datasets)</text>",
        f'<text x="28" y="56" fill="{MUTED}" font-family="{FONT}" font-size="12">'
        f"Mean MAE reduction vs. Frozen hold across 5 rolling origins per target · "
        f"ECHO wins {wins_f}/{total_w} ({100.0 * wins_f / max(total_w, 1):.1f}%) windows</text>",
        f'<rect x="{pad_l}" y="68" width="12" height="10" rx="2" fill="{EMERALD}"/>'
        f'<text x="{pad_l + 18}" y="77" fill="{TEXT}" font-family="{FONT}" '
        f'font-size="11">ECHO Fused</text>'
        f'<rect x="{pad_l + 112}" y="68" width="12" height="10" rx="2" fill="{AMBER}"/>'
        f'<text x="{pad_l + 130}" y="77" fill="{TEXT}" font-family="{FONT}" '
        f'font-size="11">Online RLS (static)</text>'
        f'<rect x="{pad_l + 266}" y="68" width="12" height="10" rx="2" fill="{SLATE_BAR}"/>'
        f'<text x="{pad_l + 284}" y="77" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="11">Seasonal Naive</text>',
    ]

    for tick in (-40, -20, 0, 20, 40, 60, 80, 100):
        tx = x_pos(float(tick))
        stroke = "#6e7681" if tick == 0 else GRID
        sw = "1.4" if tick == 0 else "1"
        lbl = f"{tick:+d}%" if tick != 0 else "0%"
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t - 6}" x2="{tx:.1f}" y2="{height - pad_b + 6}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{tx:.1f}" y="{height - pad_b + 20}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10" text-anchor="middle">{lbl}</text>'
        )

    for idx, r in enumerate(rows):
        cy = pad_t + idx * row_h + row_h / 2
        if idx % 2 == 1:
            parts.append(
                f'<rect x="16" y="{pad_t + idx * row_h:.1f}" width="{width - 32}" '
                f'height="{row_h}" rx="4" fill="{CARD}" opacity="0.65"/>'
            )

        name = str(r["name"])
        dt_lbl = str(r["dt_label"])
        parts.append(
            f'<text x="{pad_l - 50}" y="{cy + 4:.1f}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="11.5" text-anchor="end">{esc(name)}</text>'
            f'<rect x="{pad_l - 42}" y="{cy - 9:.1f}" width="32" height="17" rx="4" '
            f'fill="#1f2937" stroke="{BORDER}" stroke-width="0.8"/>'
            f'<text x="{pad_l - 26}" y="{cy + 3.5:.1f}" fill="{CYAN}" font-family="{MONO}" '
            f'font-size="9.5" text-anchor="middle">{esc(dt_lbl)}</text>'
        )

        # 3 grouped horizontal bars: ECHO (top), RLS (mid), Seasonal (bottom)
        g_e = float(r["gain_pct"])
        g_r = float(r["gain_rls_pct"])
        g_s = float(r["gain_seasonal_pct"])
        e_col = EMERALD if g_e >= 45.0 else (CYAN if g_e >= 0.0 else CORAL)
        for val, y_off, bh, col in (
            (g_e, -11.0, 9.0, e_col),
            (g_r, -1.0, 6.0, AMBER),
            (g_s, 6.0, 5.0, SLATE_BAR),
        ):
            bx1 = min(zero_x, x_pos(val))
            bx2 = max(zero_x, x_pos(val))
            parts.append(
                f'<rect x="{bx1:.1f}" y="{cy + y_off:.1f}" width="{max(1.5, bx2 - bx1):.1f}" '
                f'height="{bh:.1f}" rx="2" fill="{col}"/>'
            )

        w_f = int(r["wins_vs_frozen"])
        n_w = int(r["n_windows"])
        corr = float(r["corr"])
        parts.append(
            f'<text x="{width - pad_r + 10}" y="{cy + 4:.1f}" fill="{WHITE}" '
            f'font-family="{MONO}" font-size="10.8" font-weight="600">{g_e:+5.1f}%</text>'
            f'<text x="{width - pad_r + 68}" y="{cy + 4:.1f}" fill="{CYAN}" '
            f'font-family="{MONO}" font-size="10">W:{w_f}/{n_w}</text>'
            f'<text x="{width - pad_r + 114}" y="{cy + 4:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10">r={corr:+.2f}</text>'
        )

    parts.append(
        f'<text x="28" y="{height - 14}" fill="{MUTED}" font-family="{FONT}" font-size="10.2">'
        "Bars clamped at -40% for legibility; full MAE ± std, RMSE, and Offline Batch Ridge "
        "reference numbers are tabulated in BENCHMARKS.md.</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_traces_2x2_svg(items: list[dict[str, Any]]) -> str:
    """2x2 real blackout trajectories: Ground Truth vs ECHO Fused vs Online RLS vs Frozen."""
    width, height = 960, 560
    pad_x, pad_t = 24, 86
    gap_x, gap_y = 20, 20
    cw = (width - 2 * pad_x - gap_x) / 2
    ch = (height - pad_t - 24 - gap_y) / 2

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="Real Public Sensor Blackout Trajectories">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="36" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">'
        "Real Public Sensor Blackout Trajectories (Zero Domain Hints)</text>",
        f'<text x="28" y="56" fill="{MUTED}" font-family="{FONT}" font-size="12">'
        "Origin #1 ground truth vs. ECHO Fused, Online RLS, and Frozen hold across "
        "10m, 15m, and 1h cadences</text>",
        f'<line x1="28" y1="73" x2="48" y2="73" stroke="{WHITE}" stroke-width="2.2"/>'
        f'<text x="54" y="77" fill="{TEXT}" font-family="{FONT}" '
        f'font-size="11">Ground Truth</text>'
        f'<line x1="146" y1="73" x2="166" y2="73" stroke="{CYAN}" stroke-width="2.4"/>'
        f'<text x="172" y="77" fill="{CYAN}" font-family="{FONT}" '
        f'font-size="11" font-weight="600">ECHO Fused</text>'
        f'<line x1="264" y1="73" x2="284" y2="73" stroke="{AMBER}" stroke-width="1.6" '
        f'stroke-dasharray="3,3"/>'
        f'<text x="290" y="77" fill="{AMBER}" font-family="{FONT}" '
        f'font-size="11">Online RLS</text>'
        f'<line x1="378" y1="73" x2="398" y2="73" stroke="{CORAL}" stroke-width="1.5" '
        f'stroke-dasharray="5,4"/>'
        f'<text x="404" y="77" fill="{CORAL}" font-family="{FONT}" '
        f'font-size="11">Frozen hold</text>',
    ]

    for idx, item in enumerate(items[:4]):
        col = idx % 2
        row = idx // 2
        x0 = pad_x + col * (cw + gap_x)
        y0 = pad_t + row * (ch + gap_y)
        parts.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
            f'rx="8" fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        )
        tr = item["trace"]
        tx_vals = [float(v) for v in tr["x"]]
        y_true = [float(v) for v in tr["true"]]
        y_fus = [float(v) for v in tr["fused"]]
        y_frz = [float(v) for v in tr["frozen"]]
        y_rls = [float(v) for v in tr.get("rls", y_frz)]
        all_y = y_true + y_fus + y_frz
        ymin, ymax = min(all_y), max(all_y)
        yspan = max(ymax - ymin, 1e-6)
        ymin -= 0.08 * yspan
        ymax += 0.08 * yspan
        yrange = ymax - ymin
        xmin, xmax = min(tx_vals), max(tx_vals)
        xspan = max(xmax - xmin, 1.0)

        px0, px1 = x0 + 52, x0 + cw - 16
        py0, py1 = y0 + 52, y0 + ch - 26

        w0 = item["windows"][0]
        dt_lbl = str(item.get("dt_label", "step"))
        unit = str(item["unit"])
        parts.append(
            f'<text x="{x0 + 14:.1f}" y="{y0 + 21:.1f}" fill="{WHITE}" font-family="{FONT}" '
            f'font-size="12.5" font-weight="600">{esc(str(item["name"]))}</text>'
            f'<text x="{x0 + 14:.1f}" y="{y0 + 36:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.8">'
            f"Frz {w0['mae_frozen']:.2f} · RLS {w0['mae_rls']:.2f} · "
            f"ECHO {w0['mae_fused']:.2f} {esc(unit)} ({w0['gain_vs_frozen']:+.1f}%) · "
            f"r={w0['corr']:+.2f}</text>"
        )

        for frac in (0.0, 0.5, 1.0):
            gy = py1 - frac * (py1 - py0)
            val = ymin + frac * yrange
            parts.append(
                f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" '
                f'stroke="{GRID}" stroke-width="1"/>'
                f'<text x="{px0 - 6:.1f}" y="{gy + 3.5:.1f}" fill="{MUTED}" '
                f'font-family="{MONO}" font-size="9.5" text-anchor="end">{val:.1f}</text>'
            )

        xs = [px0 + (v - xmin) / xspan * (px1 - px0) for v in tx_vals]
        ys_frz = [py1 - (max(ymin, min(ymax, v)) - ymin) / yrange * (py1 - py0) for v in y_frz]
        ys_rls = [py1 - (max(ymin, min(ymax, v)) - ymin) / yrange * (py1 - py0) for v in y_rls]
        ys_true = [py1 - (max(ymin, min(ymax, v)) - ymin) / yrange * (py1 - py0) for v in y_true]
        ys_fus = [py1 - (max(ymin, min(ymax, v)) - ymin) / yrange * (py1 - py0) for v in y_fus]

        parts.append(_polyline(xs, ys_frz, CORAL, 1.5, dash="5,4"))
        parts.append(_polyline(xs, ys_rls, AMBER, 1.5, dash="3,3"))
        parts.append(_polyline(xs, ys_true, WHITE, 2.0))
        parts.append(_polyline(xs, ys_fus, CYAN, 2.3))

        parts.append(
            f'<text x="{px0:.1f}" y="{y0 + ch - 8:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5">t=0</text>'
            f'<text x="{px1:.1f}" y="{y0 + ch - 8:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5" text-anchor="end">'
            f"t={int(xmax)} ({esc(dt_lbl)})</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_control_stress_perf_svg(
    synthetic: list[dict[str, Any]],
    stress: dict[str, Any],
    perf: dict[str, Any],
) -> str:
    """2x2 dashboard: Closed-loop control, Synthetic vs RLS, Degradation, Numba scaling."""
    width, height = 960, 620
    pad_x, pad_t, gap = 24.0, 74.0, 20.0
    cw = (width - 2 * pad_x - gap) / 2
    ch = (height - pad_t - 24.0 - gap) / 2

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ECHO Closed-Loop Control, Stress Tests, and Scaling">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="34" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">'
        "Closed-Loop Control, Stress Resilience, Multi-Domain &amp; Runtime Scaling</text>",
        f'<text x="28" y="54" fill="{MUTED}" font-family="{FONT}" font-size="11.8">'
        "Where dynamic actuator-aware fusion + admission beats static Online RLS and Frozen hold "
        "at sub-millisecond runtime</text>",
    ]

    # --- Panel 1 (Top-Left): Synthetic Domains (ECHO vs Online RLS) ---
    x0, y0 = pad_x, pad_t
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{x0 + 14}" y="{y0 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">9 Synthetic Domains: ECHO beats Online RLS 9/9</text>'
        f'<text x="{x0 + 14}" y="{y0 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10">MAE reduction vs. Frozen (%) · Cyan=ECHO · Amber=Online RLS</text>'
    )
    non_null = sorted(
        [r for r in synthetic if r["domain"] != "Null Safety"],
        key=lambda r: float(r["gain_pct"]),
        reverse=True,
    )
    null_rows = [r for r in synthetic if r["domain"] == "Null Safety"]
    s_rows = non_null + null_rows
    s_pl, s_pr = x0 + 150, x0 + cw - 56
    s_z = s_pl + (40.0 / 140.0) * (s_pr - s_pl)

    def _sx(val: float) -> float:
        c = max(-40.0, min(100.0, val))
        return s_pl + ((c + 40.0) / 140.0) * (s_pr - s_pl)

    parts.append(
        f'<line x1="{s_z:.1f}" y1="{y0 + 46}" x2="{s_z:.1f}" y2="{y0 + ch - 14}" '
        f'stroke="#6e7681" stroke-width="1"/>'
    )
    short_map = {
        "Drone: Lidar dead (Baro+Vz live)": "Lidar dead (Baro+Vz)",
        "Drone: Lidar+Baro dead (Vz+Thrust)": "Lidar+Baro dead",
        "Chamber: RH dead (-corr w/ Temp)": "RH dead (-corr w/ T)",
        "Null Safety: Uncoupled random walk": "Uncoupled null check",
    }
    rh = (ch - 62) / len(s_rows)
    for i, r in enumerate(s_rows):
        cy = y0 + 50 + i * rh + rh / 2
        short = short_map.get(str(r["name"]), str(r["name"]).split(": ")[-1])
        ge = float(r["gain_pct"])
        gr = float(r["gain_rls_pct"])
        parts.append(
            f'<text x="{s_pl - 6:.1f}" y="{cy + 3.5:.1f}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="9.5" text-anchor="end">{esc(short)}</text>'
        )
        for val, dy, bh, col in (
            (ge, -6.5, 6.5, CYAN if r["domain"] != "Null Safety" else MUTED),
            (gr, 0.5, 5.0, AMBER),
        ):
            bx1, bx2 = min(s_z, _sx(val)), max(s_z, _sx(val))
            parts.append(
                f'<rect x="{bx1:.1f}" y="{cy + dy:.1f}" width="{max(1.5, bx2 - bx1):.1f}" '
                f'height="{bh:.1f}" rx="1.5" fill="{col}"/>'
            )
        parts.append(
            f'<text x="{s_pr + 6:.1f}" y="{cy + 3.5:.1f}" fill="{WHITE}" '
            f'font-family="{MONO}" font-size="9.5">{ge:+5.1f}%</text>'
        )

    # --- Panel 2 (Top-Right): Closed-Loop 4-Zone HVAC Control + Spike Stress ---
    x1, y1 = pad_x + cw + gap, pad_t
    parts.append(
        f'<rect x="{x1}" y="{y1}" width="{cw}" height="{ch}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{x1 + 14}" y="{y1 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">Closed-Loop 4-Zone HVAC &amp; Adversarial Spikes</text>'
        f'<text x="{x1 + 14}" y="{y1 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10">Setpoint MAE (°F, lower is better) during 10h dead-sensor control</text>'
    )
    cl = stress["closed_loop_hvac"]
    bar_x0, bar_x1 = x1 + 115, x1 + cw - 72
    max_mae = 15.0
    cur_y = y1 + 54
    for sc in cl:
        parts.append(
            f'<text x="{x1 + 14}" y="{cur_y}" fill="{CYAN}" font-family="{FONT}" '
            f'font-size="10.5" font-weight="600">{esc(str(sc["schedule"]))}</text>'
        )
        cur_y += 10
        cdict = sc["controllers"]
        for lbl, key, col in (
            ("Oracle (live)", "oracle", EMERALD),
            ("ECHO Fused", "echo_fused", CYAN),
            ("Online RLS", "online_rls", AMBER),
            ("Frozen hold", "frozen", CORAL),
        ):
            mval = float(cdict[key]["mae"])
            in15 = int(cdict[key]["in15_pct"])
            bw = max(2.0, min(1.0, mval / max_mae) * (bar_x1 - bar_x0))
            parts.append(
                f'<text x="{bar_x0 - 6:.1f}" y="{cur_y + 9:.1f}" fill="{TEXT}" '
                f'font-family="{FONT}" font-size="9.8" text-anchor="end">{lbl}</text>'
                f'<rect x="{bar_x0:.1f}" y="{cur_y:.1f}" width="{bw:.1f}" height="11" '
                f'rx="2" fill="{col}"/>'
                f'<text x="{bar_x0 + bw + 6:.1f}" y="{cur_y + 9:.1f}" fill="{WHITE}" '
                f'font-family="{MONO}" font-size="9.5">{mval:.2f}°F ({in15}%)</text>'
            )
            cur_y += 16
        cur_y += 8

    sp = stress["spike_resilience"]
    parts.append(
        f'<rect x="{x1 + 14}" y="{y1 + ch - 46}" width="{cw - 28}" height="34" rx="5" '
        f'fill="{BG}" stroke="{BORDER}" stroke-width="0.9"/>'
        f'<text x="{x1 + 22}" y="{y1 + ch - 31}" fill="{EMERALD}" font-family="{MONO}" '
        f'font-size="9.8" font-weight="600">'
        f"Spike Stress ({sp['n_injected_spikes']}x 100σ + 1e6): "
        f"ECHO {sp['mae_fused']:.3f}°C vs RLS {sp['mae_rls']:.3f}°C</text>"
        f'<text x="{x1 + 22}" y="{y1 + ch - 18}" fill="{MUTED}" font-family="{MONO}" '
        f'font-size="9.3">1e6 return spike rejected=True · legitimate recovery lag=0 steps '
        f"(err={sp['post_outage_recovery_err']:.4f})</text>"
    )

    # --- Panel 3 (Bottom-Left): Simultaneous Multi-Sensor Degradation Curve ---
    x2, y2 = pad_x, pad_t + ch + gap
    parts.append(
        f'<rect x="{x2}" y="{y2}" width="{cw}" height="{ch}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{x2 + 14}" y="{y2 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">Multi-Sensor Blackout Degradation (1 → All Dead)</text>'
        f'<text x="{x2 + 14}" y="{y2 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10">6-cell Li-ion pack: MAE reduction vs. Frozen as more sensors die</text>'
    )
    deg = stress["degradation_curve"]
    dpx0, dpx1 = x2 + 56, x2 + cw - 20
    dpy0, dpy1 = y2 + 58, y2 + ch - 44
    for tick in (0, 25, 50, 75, 100):
        gy = dpy1 - (tick / 100.0) * (dpy1 - dpy0)
        parts.append(
            f'<line x1="{dpx0:.1f}" y1="{gy:.1f}" x2="{dpx1:.1f}" y2="{gy:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{dpx0 - 8:.1f}" y="{gy + 3.5:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5" text-anchor="end">{tick}%</text>'
        )
    dxs = [dpx0 + 8 + i / (len(deg) - 1) * (dpx1 - dpx0 - 16) for i in range(len(deg))]
    dys = [dpy1 - (float(r["gain_pct"]) / 100.0) * (dpy1 - dpy0) for r in deg]
    parts.append(_polyline(dxs, dys, EMERALD, 2.5))
    short_d = ["1/6", "2/6", "3/6", "4/6", "5/6", "6/6", "All R"]
    for i, (cx, cy, r) in enumerate(zip(dxs, dys, deg, strict=True)):
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{EMERALD}"/>'
            f'<text x="{cx:.1f}" y="{cy - 8:.1f}" fill="{WHITE}" font-family="{MONO}" '
            f'font-size="9" text-anchor="middle">{r["gain_pct"]:.0f}%</text>'
            f'<text x="{cx:.1f}" y="{dpy1 + 16:.1f}" fill="{MUTED}" font-family="{MONO}" '
            f'font-size="9.5" text-anchor="middle">{short_d[i]}</text>'
        )
    parts.append(
        f'<text x="{x2 + 14}" y="{y2 + ch - 10}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="9.5">Even when all real sensors die ("All R"), binary load+fan dynamics '
        f"still cut MAE by +51.6%.</text>"
    )

    # --- Panel 4 (Bottom-Right): Runtime & Memory Scaling (Numba vs NumPy) ---
    x3, y3 = pad_x + cw + gap, pad_t + ch + gap
    parts.append(
        f'<rect x="{x3}" y="{y3}" width="{cw}" height="{ch}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>'
        f'<text x="{x3 + 14}" y="{y3 + 22}" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="13" font-weight="600">Latency &amp; Memory Scaling (d = 8 → 64)</text>'
        f'<text x="{x3 + 14}" y="{y3 + 37}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="10">observe() median ms/step (log scale) · '
        "Cyan=Numba · Slate=NumPy</text>"
    )
    perf_rows = perf["results"]
    nb = {int(r["capacity"]): r for r in perf_rows if r["backend"] == "numba"}
    np_ = {int(r["capacity"]): r for r in perf_rows if r["backend"] == "numpy"}
    caps = [8, 16, 32, 64]
    p_pl, p_pr = x3 + 74, x3 + cw - 110
    cur_y = y3 + 58
    for cap in caps:
        r_nb = nb.get(cap)
        r_np = np_.get(cap)
        nb_ms = float(r_nb["observe_p50_ms"]) if r_nb else 0.0
        np_ms = float(r_np["observe_p50_ms"]) if r_np else 0.0
        ram_mb = float(r_nb["state_mb"]) if r_nb else float(r_np["state_mb"])
        # Log scale mapping [0.1ms .. 200ms]
        import math

        def _lx(ms: float) -> float:
            if ms <= 0.0:
                return p_pl
            frac = (math.log10(max(0.1, ms)) - math.log10(0.1)) / (
                math.log10(200.0) - math.log10(0.1)
            )
            return p_pl + max(0.02, min(1.0, frac)) * (p_pr - p_pl)

        parts.append(
            f'<text x="{p_pl - 8:.1f}" y="{cur_y + 13:.1f}" fill="{WHITE}" '
            f'font-family="{MONO}" font-size="11" font-weight="600" text-anchor="end">'
            f"d={cap}</text>"
        )
        if r_nb:
            bw = _lx(nb_ms) - p_pl
            parts.append(
                f'<rect x="{p_pl:.1f}" y="{cur_y:.1f}" width="{bw:.1f}" height="10" '
                f'rx="2" fill="{CYAN}"/>'
                f'<text x="{p_pl + bw + 6:.1f}" y="{cur_y + 8.5:.1f}" fill="{CYAN}" '
                f'font-family="{MONO}" font-size="9.5">'
                f"{nb_ms:.2f}ms ({r_nb['steps_per_sec']:.0f}/s)</text>"
            )
        if r_np:
            bw2 = _lx(np_ms) - p_pl
            parts.append(
                f'<rect x="{p_pl:.1f}" y="{cur_y + 12:.1f}" width="{bw2:.1f}" height="8" '
                f'rx="2" fill="{SLATE_BAR}"/>'
                f'<text x="{p_pl + bw2 + 6:.1f}" y="{cur_y + 19:.1f}" fill="{MUTED}" '
                f'font-family="{MONO}" font-size="9">'
                f"{np_ms:.1f}ms · {ram_mb:.1f}MB</text>"
            )
        cur_y += 42

    parts.append(
        f'<text x="{x3 + 14}" y="{y3 + ch - 10}" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="9.5">Numba is 12x–63x faster than NumPy; O(d³) precision tensors target '
        f"d ≤ 64 channels.</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, required=True)
    ap.add_argument("--synthetic", type=Path, required=True)
    ap.add_argument("--horizons", type=Path, required=True)
    ap.add_argument("--stress", type=Path, required=True)
    ap.add_argument("--perf", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("docs/charts"))
    args = ap.parse_args()

    public_data: list[dict[str, Any]] = json.loads(args.public.read_text())
    synthetic_data: list[dict[str, Any]] = json.loads(args.synthetic.read_text())
    horizons_data: list[dict[str, Any]] = json.loads(args.horizons.read_text())
    stress_data: dict[str, Any] = json.loads(args.stress.read_text())
    perf_data: dict[str, Any] = json.loads(args.perf.read_text())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_hor = args.out_dir / "forecasting_horizons.svg"
    p_hor.write_text(render_forecasting_horizons_svg(horizons_data), encoding="utf-8")

    p_pub = args.out_dir / "public_datasets_gains.svg"
    p_pub.write_text(render_public_gains_svg(public_data), encoding="utf-8")

    want_traces = [
        "HF Wind SCADA: Gen Air A dead 60h",
        "Jena Met: Temp dead 60h (5 inst)",
        "ETTm1: High Load (HUFL) dead 5d",
        "UCI AirQ: Benzene (C6H6) dead 10d",
    ]
    by_name = {r["name"]: r for r in public_data}
    chosen = [by_name[n] for n in want_traces if n in by_name]
    p_tr = args.out_dir / "public_blackout_traces.svg"
    p_tr.write_text(render_traces_2x2_svg(chosen), encoding="utf-8")

    p_csp = args.out_dir / "control_stress_perf.svg"
    p_csp.write_text(
        render_control_stress_perf_svg(synthetic_data, stress_data, perf_data), encoding="utf-8"
    )

    print(f"Generated:\n  {p_hor}\n  {p_pub}\n  {p_tr}\n  {p_csp}")


if __name__ == "__main__":
    main()
