"""Generate publication-quality SVG benchmark charts for README.md and BENCHMARKS.md.

Uses only the Python standard library so charts stay crisp, deterministic, and
dependency-free.

Usage:
    uv run python benchmarks/generate_charts.py \
        --public benchmarks/.cache/public.json \
        --synthetic benchmarks/.cache/synthetic.json \
        --out-dir docs/charts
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

# High-contrast dark slate card palette that reads cleanly on both GitHub light & dark themes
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
SLATE_BAR = "#484f58"
WHITE = "#f0f6fc"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_public_gains_svg(
    public_new: list[dict[str, Any]],
    public_old: list[dict[str, Any]] | None = None,
) -> str:
    """Horizontal bar chart of MAE reduction vs Frozen (%) across all 16 public blackouts."""
    old_map = {r["name"]: r for r in (public_old or [])}
    rows = sorted(public_new, key=lambda r: float(r["gain_pct"]), reverse=True)

    width = 960
    pad_l = 325
    pad_r = 165
    pad_t = 92
    row_h = 34
    pad_b = 58
    height = pad_t + len(rows) * row_h + pad_b

    chart_w = width - pad_l - pad_r
    x_min, x_max = -60.0, 100.0

    def x_pos(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return pad_l + (clamped - x_min) / (x_max - x_min) * chart_w

    zero_x = x_pos(0.0)
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ECHO Sensor Fusion Public Dataset Benchmarks">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="36" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">'
        "Real-World Public Multi-Sensor Blackouts (7 Datasets, 16 Tests)</text>",
        f'<text x="28" y="57" fill="{MUTED}" font-family="{FONT}" font-size="12.5">'
        "MAE reduction vs. Frozen hold · Zero domain hints · Zero per-dataset tuning · "
        "1m / 10m / 15m / 1h cadences</text>",
    ]

    leg_y = 78
    if public_old:
        parts.append(
            f'<rect x="{pad_l}" y="{leg_y - 10}" width="12" height="10" rx="2" fill="{EMERALD}"/>'
            f'<text x="{pad_l + 18}" y="{leg_y - 1}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="11.5">ECHO Fused (adaptive cadence &amp; bounds)</text>'
            f'<rect x="{pad_l + 275}" y="{leg_y - 10}" width="12" height="10" '
            f'rx="2" fill="{SLATE_BAR}"/>'
            f'<text x="{pad_l + 293}" y="{leg_y - 1}" fill="{MUTED}" font-family="{FONT}" '
            f'font-size="11.5">Fixed-cadence baseline</text>'
        )
    else:
        parts.append(
            f'<rect x="{pad_l}" y="{leg_y - 10}" width="12" height="10" rx="2" fill="{EMERALD}"/>'
            f'<text x="{pad_l + 18}" y="{leg_y - 1}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="11.5">ECHO Fused MAE reduction vs Frozen (%)</text>'
        )

    for tick in (-50, -25, 0, 25, 50, 75, 100):
        tx = x_pos(float(tick))
        stroke = "#6e7681" if tick == 0 else GRID
        sw = "1.4" if tick == 0 else "1"
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t - 6}" x2="{tx:.1f}" y2="{height - pad_b + 6}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )
        lbl = f"{tick:+d}%" if tick != 0 else "0%"
        parts.append(
            f'<text x="{tx:.1f}" y="{height - pad_b + 22}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10.5" text-anchor="middle">{lbl}</text>'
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
            f'<text x="{pad_l - 52}" y="{cy + 4:.1f}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="11.8" text-anchor="end">{esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{pad_l - 44}" y="{cy - 9:.1f}" width="32" height="17" rx="4" '
            f'fill="#1f2937" stroke="{BORDER}" stroke-width="0.8"/>'
            f'<text x="{pad_l - 28}" y="{cy + 3.5:.1f}" fill="{CYAN}" font-family="{MONO}" '
            f'font-size="9.5" text-anchor="middle">{esc(dt_lbl)}</text>'
        )

        gain = float(r["gain_pct"])
        old_r = old_map.get(name)
        if old_r is not None:
            og = float(old_r["gain_pct"])
            ox1 = min(zero_x, x_pos(og))
            ox2 = max(zero_x, x_pos(og))
            parts.append(
                f'<rect x="{ox1:.1f}" y="{cy + 2:.1f}" width="{max(1.5, ox2 - ox1):.1f}" '
                f'height="7" rx="2" fill="{SLATE_BAR}"/>'
            )
            bar_y = cy - 10.5
            bar_h = 11.0
        else:
            bar_y = cy - 7.5
            bar_h = 15.0

        nx1 = min(zero_x, x_pos(gain))
        nx2 = max(zero_x, x_pos(gain))
        color = EMERALD if gain >= 50.0 else (CYAN if gain >= 0.0 else AMBER)
        parts.append(
            f'<rect x="{nx1:.1f}" y="{bar_y:.1f}" width="{max(2.0, nx2 - nx1):.1f}" '
            f'height="{bar_h:.1f}" rx="3" fill="{color}"/>'
        )

        corr = float(r["corr"])
        corr_col = EMERALD if corr >= 0.85 else (CYAN if corr >= 0.5 else MUTED)
        if old_r is not None and float(old_r["gain_pct"]) < -100.0:
            note = f"{gain:+.1f}% (was {float(old_r['gain_pct']):+.0f}%)"
            parts.append(
                f'<text x="{width - pad_r + 12}" y="{cy + 4:.1f}" fill="{AMBER}" '
                f'font-family="{MONO}" font-size="10.5">{esc(note)}</text>'
            )
        else:
            parts.append(
                f'<text x="{width - pad_r + 12}" y="{cy + 4:.1f}" fill="{WHITE}" '
                f'font-family="{MONO}" font-size="11" font-weight="600">{gain:+5.1f}%</text>'
                f'<text x="{width - pad_r + 74}" y="{cy + 4:.1f}" fill="{corr_col}" '
                f'font-family="{MONO}" font-size="10.5">r={corr:+.2f}</text>'
            )

    parts.append(
        f'<text x="28" y="{height - 16}" fill="{MUTED}" font-family="{FONT}" font-size="10.5">'
        "UCI Office CO2 (empty weekend near ~416 ppm floor): asymmetric bounds cut MAE 5.2x "
        "(152.2 → 29.5 ppm, holding at 415.2 ppm).</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _polyline(xs: list[float], ys: list[float], color: str, sw: float, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linejoin="round" stroke-linecap="round"{da} points="{pts}"/>'
    )


def render_traces_2x2_svg(
    items: list[dict[str, Any]],
    title: str,
    subtitle: str,
) -> str:
    """2x2 small-multiples trajectory chart: Ground Truth vs ECHO Fused vs Frozen."""
    width, height = 960, 560
    pad_x, pad_t = 24, 86
    gap_x, gap_y = 20, 20
    cw = (width - 2 * pad_x - gap_x) / 2
    ch = (height - pad_t - 24 - gap_y) / 2

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="36" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">{esc(title)}</text>',
        f'<text x="28" y="56" fill="{MUTED}" font-family="{FONT}" '
        f'font-size="12">{esc(subtitle)}</text>',
        f'<line x1="28" y1="73" x2="48" y2="73" stroke="{WHITE}" stroke-width="2.2"/>'
        f'<text x="54" y="77" fill="{TEXT}" font-family="{FONT}" '
        f'font-size="11.5">Ground Truth (masked sensor)</text>'
        f'<line x1="238" y1="73" x2="258" y2="73" stroke="{CYAN}" stroke-width="2.4"/>'
        f'<text x="264" y="77" fill="{CYAN}" font-family="{FONT}" '
        f'font-size="11.5" font-weight="600">ECHO Fused</text>'
        f'<line x1="362" y1="73" x2="382" y2="73" stroke="{CORAL}" '
        f'stroke-width="1.6" stroke-dasharray="5,4"/>'
        f'<text x="388" y="77" fill="{CORAL}" font-family="{FONT}" '
        f'font-size="11.5">Frozen hold</text>',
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

        gain = float(item["gain_pct"])
        corr = float(item["corr"])
        dt_lbl = str(item.get("dt_label", "step"))
        unit = str(item["unit"])
        parts.append(
            f'<text x="{x0 + 14:.1f}" y="{y0 + 21:.1f}" fill="{WHITE}" font-family="{FONT}" '
            f'font-size="12.5" font-weight="600">{esc(str(item["name"]))}</text>'
            f'<text x="{x0 + 14:.1f}" y="{y0 + 36:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10">'
            f"Frz {item['mae_frozen']:.2f} → Fus {item['mae_fused']:.2f} {esc(unit)} "
            f"({gain:+.1f}%) · r={corr:+.2f} · {esc(dt_lbl)}</text>"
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
        ys_frz = [py1 - (v - ymin) / yrange * (py1 - py0) for v in y_frz]
        ys_true = [py1 - (v - ymin) / yrange * (py1 - py0) for v in y_true]
        ys_fus = [py1 - (v - ymin) / yrange * (py1 - py0) for v in y_fus]
        parts.append(_polyline(xs, ys_frz, CORAL, 1.6, dash="5,4"))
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


def render_synthetic_svg(synthetic: list[dict[str, Any]]) -> str:
    """Horizontal bar chart for the 9 synthetic multi-domain benchmarks + Null Safety."""
    non_null = sorted(
        [r for r in synthetic if r["domain"] != "Null Safety"],
        key=lambda r: float(r["gain_pct"]),
        reverse=True,
    )
    null_rows = [r for r in synthetic if r["domain"] == "Null Safety"]
    rows = non_null + null_rows
    width = 960
    pad_l = 305
    pad_r = 165
    pad_t = 82
    row_h = 36
    pad_b = 50
    height = pad_t + len(rows) * row_h + pad_b

    chart_w = width - pad_l - pad_r
    x_min, x_max = -20.0, 100.0

    def x_pos(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return pad_l + (clamped - x_min) / (x_max - x_min) * chart_w

    zero_x = x_pos(0.0)
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-label="ECHO Multi-Domain Synthetic Benchmarks">',
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="28" y="36" fill="{WHITE}" font-family="{FONT}" '
        f'font-size="18" font-weight="700">'
        "Multi-Domain Generalization &amp; Null Safety Suite (9 Synthetic Benchmarks)</text>",
        f'<text x="28" y="56" fill="{MUTED}" font-family="{FONT}" font-size="12">'
        "MAE reduction vs. Frozen hold across thermal, fluid, battery, inverse-correlated, "
        "25-step lag, 2nd-order robotics &amp; noise</text>",
    ]

    for tick in (-20, 0, 20, 40, 60, 80, 100):
        tx = x_pos(float(tick))
        stroke = "#6e7681" if tick == 0 else GRID
        sw = "1.4" if tick == 0 else "1"
        lbl = f"{tick:+d}%" if tick != 0 else "0%"
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t - 6}" x2="{tx:.1f}" y2="{height - pad_b + 6}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{tx:.1f}" y="{height - pad_b + 22}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10.5" text-anchor="middle">{lbl}</text>'
        )

    for idx, r in enumerate(rows):
        cy = pad_t + idx * row_h + row_h / 2
        if idx % 2 == 1:
            parts.append(
                f'<rect x="16" y="{pad_t + idx * row_h:.1f}" width="{width - 32}" '
                f'height="{row_h}" rx="4" fill="{CARD}" opacity="0.65"/>'
            )
        name = str(r["name"])
        gain = float(r["gain_pct"])
        is_null = r["domain"] == "Null Safety"
        color = MUTED if is_null else (EMERALD if gain >= 50.0 else CYAN)

        parts.append(
            f'<text x="{pad_l - 12}" y="{cy + 4:.1f}" fill="{TEXT}" font-family="{FONT}" '
            f'font-size="12" text-anchor="end">{esc(name)}</text>'
        )
        nx1 = min(zero_x, x_pos(gain))
        nx2 = max(zero_x, x_pos(gain))
        parts.append(
            f'<rect x="{nx1:.1f}" y="{cy - 8:.1f}" width="{max(2.0, nx2 - nx1):.1f}" '
            f'height="16" rx="3" fill="{color}"/>'
        )
        unit = str(r["unit"])
        mae_txt = f"{r['mae_frozen']:.2f}→{r['mae_fused']:.2f}{unit}"
        val_col = WHITE if not is_null else MUTED
        parts.append(
            f'<text x="{width - pad_r + 12}" y="{cy + 4:.1f}" fill="{val_col}" '
            f'font-family="{MONO}" font-size="11" font-weight="600">{gain:+5.1f}%</text>'
            f'<text x="{width - pad_r + 68}" y="{cy + 4:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="10">{esc(mae_txt)}</text>'
        )

    parts.append(
        f'<text x="28" y="{height - 12}" fill="{MUTED}" font-family="{FONT}" font-size="10.5">'
        "Null Safety verifies that an uncoupled channel is not dragged by unrelated live "
        "actuators (0.569 → 0.604 u).</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, required=True, help="Public benchmark JSON.")
    ap.add_argument(
        "--public-baseline",
        type=Path,
        default=None,
        help="Optional pre-adaptive baseline public JSON for comparison bars.",
    )
    ap.add_argument("--synthetic", type=Path, required=True, help="Synthetic benchmark JSON.")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/charts"))
    args = ap.parse_args()

    public_new: list[dict[str, Any]] = json.loads(args.public.read_text())
    public_old: list[dict[str, Any]] | None = (
        json.loads(args.public_baseline.read_text()) if args.public_baseline else None
    )
    synthetic: list[dict[str, Any]] = json.loads(args.synthetic.read_text())
    synthetic_only = [r for r in synthetic if r.get("domain") != "Real HVAC"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1 = args.out_dir / "public_datasets_gains.svg"
    p1.write_text(render_public_gains_svg(public_new, public_old), encoding="utf-8")

    want_traces = [
        "HF Wind SCADA: Gen Air Temp A dead 60h",
        "Jena Met: Temp dead 60h (p,Tdew,RH,wv)",
        "ETTm1: High Load (HUFL) dead 5 days",
        "UCI AirQ: Benzene (C6H6) dead 10d",
    ]
    by_name = {r["name"]: r for r in public_new}
    chosen = [by_name[n] for n in want_traces if n in by_name]
    p2 = args.out_dir / "public_blackout_traces.svg"
    p2.write_text(
        render_traces_2x2_svg(
            chosen,
            "Real Public Sensor Blackout Trajectories (Zero Domain Hints)",
            "Ground truth vs. ECHO Fused and Frozen hold across Wind SCADA (10m), "
            "Jena Weather (10m), ETTm1 Grid (15m), and Air Quality (1h)",
        ),
        encoding="utf-8",
    )

    p3 = args.out_dir / "synthetic_domains.svg"
    p3.write_text(render_synthetic_svg(synthetic_only), encoding="utf-8")

    print(f"Generated:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
