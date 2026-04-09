#!/usr/bin/env python3
"""Generate a suite of 16:9 SVG reports for SBT tracking comparison."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "log"
PLOT_DIR = ROOT / "plot"

WIDTH = 1600
HEIGHT = 900

POLICY_ORDER = ["bfm", "sonic", "twist", "decoupled"]
POLICY_LABELS = {
    "bfm": "BFM",
    "sonic": "Sonic",
    "twist": "Twist",
    "decoupled": "Decoupled",
}
POLICY_COLORS = {
    "bfm": "#355C7D",
    "sonic": "#00A6A6",
    "twist": "#F18F01",
    "decoupled": "#C73E1D",
}

TABLE_METRICS = [
    ("joint_error_mean", "Joint error"),
    ("link_pos_error_all_mean", "Link pos error"),
    ("root_vel_xy_mse", "Root vel MSE"),
    ("root_yaw_rate_error_mean", "Yaw rate error"),
    ("slip_time_ratio", "Slip ratio"),
    ("failure_event_count", "Failures"),
]
CORE_METRICS = [
    ("joint_error_mean", "Joint"),
    ("root_vel_xy_mse", "RootVel"),
    ("slip_time_ratio", "Slip"),
    ("failure_event_count", "Fail"),
]


def safe_mean(values: List[float]) -> float:
    return mean(values) if values else float("nan")


def is_nan(value: float) -> bool:
    return isinstance(value, float) and math.isnan(value)


def fmt_value(metric_key: str, value: float) -> str:
    if is_nan(value):
        return "NA"
    if metric_key == "slip_time_ratio":
        return f"{value * 100:.1f}%"
    if metric_key == "failure_event_count":
        return f"{value:.1f}"
    return f"{value:.3f}"


def load_runs() -> List[Dict[str, float]]:
    runs: List[Dict[str, float]] = []
    for motion_dir in sorted(LOG_DIR.iterdir()):
        if not motion_dir.is_dir():
            continue
        for policy_dir in sorted(motion_dir.iterdir()):
            summary_path = policy_dir / "summary.json"
            if not summary_path.exists():
                continue
            policy = policy_dir.name
            if policy not in POLICY_ORDER:
                continue
            data = json.loads(summary_path.read_text())
            data["motion_name"] = motion_dir.name
            data["policy_key"] = policy
            runs.append(data)
    return runs


def motion_names(runs: List[Dict[str, float]]) -> List[str]:
    return sorted({run["motion_name"] for run in runs})


def run_map(runs: List[Dict[str, float]]) -> Dict[Tuple[str, str], Dict[str, float]]:
    return {(run["motion_name"], run["policy_key"]): run for run in runs}


def metric_bounds(
    runs: List[Dict[str, float]], metric_keys: List[str]
) -> Dict[str, Tuple[float, float]]:
    bounds: Dict[str, Tuple[float, float]] = {}
    for key in metric_keys:
        values = [float(run[key]) for run in runs if key in run]
        if not values:
            bounds[key] = (0.0, 1.0)
        else:
            bounds[key] = (min(values), max(values))
    return bounds


def normalize_lower_better(value: float, lower: float, upper: float) -> float:
    if math.isclose(lower, upper):
        return 1.0
    raw = (value - lower) / (upper - lower)
    return 1.0 - max(0.0, min(1.0, raw))


def blend_hex(start: Tuple[int, int, int], end: Tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = round(start[0] + (end[0] - start[0]) * t)
    g = round(start[1] + (end[1] - start[1]) * t)
    b = round(start[2] + (end[2] - start[2]) * t)
    return f"#{r:02X}{g:02X}{b:02X}"


def score_color(score: float) -> str:
    low = (199, 62, 29)
    mid = (247, 200, 88)
    high = (0, 166, 166)
    if score <= 0.5:
        return blend_hex(low, mid, score / 0.5)
    return blend_hex(mid, high, (score - 0.5) / 0.5)


def text_color(score: float) -> str:
    return "#F8FAFC" if score > 0.56 else "#0B1F33"


def policy_averages(
    runs: List[Dict[str, float]], metric_keys: List[str]
) -> Dict[str, Dict[str, float]]:
    averages: Dict[str, Dict[str, float]] = {}
    for policy in POLICY_ORDER:
        subset = [run for run in runs if run["policy_key"] == policy]
        row: Dict[str, float] = {}
        for key in metric_keys:
            row[key] = safe_mean([float(run[key]) for run in subset if key in run])
        averages[policy] = row
    return averages


def metric_winner(policy_avg: Dict[str, Dict[str, float]], key: str) -> str:
    candidates = [
        (policy, values[key])
        for policy, values in policy_avg.items()
        if key in values and not is_nan(values[key])
    ]
    return min(candidates, key=lambda item: item[1])[0]


def svg_header(title: str, subtitle: str) -> List[str]:
    lines: List[str] = []
    add = lines.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">'
    )
    add("<defs>")
    add('<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">')
    add('<stop offset="0%" stop-color="#F7F4EA"/>')
    add('<stop offset="100%" stop-color="#E8F1F2"/>')
    add("</linearGradient>")
    add('<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">')
    add(
        '<feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#1F2937" flood-opacity="0.12"/>'
    )
    add("</filter>")
    add("</defs>")
    add(f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#bg)"/>')
    add(
        f'<text x="40" y="62" font-size="48" font-weight="700" fill="#16324F" font-family="Arial, Helvetica, sans-serif">{title}</text>'
    )
    add(
        f'<text x="40" y="94" font-size="20" fill="#4B5563" font-family="Arial, Helvetica, sans-serif">{subtitle}</text>'
    )
    return lines


def add_panel(
    lines: List[str], x: int, y: int, w: int, h: int, title: str, subtitle: str
) -> None:
    add = lines.append
    add(
        f'<g filter="url(#shadow)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="22" ry="22" fill="#FFFFFF" opacity="0.97"/></g>'
    )
    add(
        f'<text x="{x + 24}" y="{y + 38}" font-size="34" font-weight="700" fill="#16324F" font-family="Arial, Helvetica, sans-serif">{title}</text>'
    )
    add(
        f'<text x="{x + 24}" y="{y + 62}" font-size="16" fill="#52606D" font-family="Arial, Helvetica, sans-serif">{subtitle}</text>'
    )


def build_overview_svg(runs: List[Dict[str, float]]) -> str:
    policy_avg = policy_averages(runs, [key for key, _ in TABLE_METRICS])
    lines = svg_header(
        "SBT Tracking Report (1/3): Overview",
        "Split view for 16:9 screens. This page keeps only summary-level multi-metric comparisons.",
    )
    add = lines.append

    # Top strategy cards.
    card_y = 120
    card_h = 180
    gap = 16
    card_w = (WIDTH - 80 - 3 * gap) // 4
    for idx, policy in enumerate(POLICY_ORDER):
        x = 40 + idx * (card_w + gap)
        color = POLICY_COLORS[policy]
        avg_row = policy_avg[policy]
        add(
            f'<g filter="url(#shadow)"><rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="18" ry="18" fill="#FFFFFF" opacity="0.98"/></g>'
        )
        add(
            f'<rect x="{x}" y="{card_y}" width="10" height="{card_h}" rx="10" ry="10" fill="{color}"/>'
        )
        add(
            f'<text x="{x + 24}" y="{card_y + 42}" font-size="40" font-weight="700" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )
        add(
            f'<text x="{x + 24}" y="{card_y + 70}" font-size="14" fill="#52606D" font-family="Arial, Helvetica, sans-serif">Average metric profile</text>'
        )
        y0 = card_y + 108
        for j, (key, short_name) in enumerate(CORE_METRICS):
            txt = f"{short_name}: {fmt_value(key, avg_row[key])}"
            add(
                f'<text x="{x + 24 + (j % 2) * 160}" y="{y0 + (j // 2) * 30}" font-size="17" fill="#334E68" font-family="Arial, Helvetica, sans-serif">{txt}</text>'
            )

    # Left panel: metric winners.
    left_x, left_y, left_w, left_h = 40, 320, 620, 540
    add_panel(
        lines,
        left_x,
        left_y,
        left_w,
        left_h,
        "Metric Winners",
        "No scalar ranking: each metric picks its own best strategy by mean value.",
    )
    for i, (key, label) in enumerate(TABLE_METRICS):
        row_y = left_y + 108 + i * 70
        winner = metric_winner(policy_avg, key)
        winner_val = policy_avg[winner][key]
        add(
            f'<rect x="{left_x + 20}" y="{row_y - 30}" width="{left_w - 40}" height="48" rx="12" ry="12" fill="#F8FAFC"/>'
        )
        add(
            f'<text x="{left_x + 36}" y="{row_y}" font-size="20" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{label}</text>'
        )
        add(
            f'<text x="{left_x + 365}" y="{row_y}" font-size="18" fill="#52606D" font-family="Arial, Helvetica, sans-serif">best:</text>'
        )
        add(
            f'<text x="{left_x + 420}" y="{row_y}" font-size="20" font-weight="700" fill="{POLICY_COLORS[winner]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[winner]}</text>'
        )
        add(
            f'<text x="{left_x + 560}" y="{row_y}" text-anchor="end" font-size="18" fill="#334E68" font-family="Arial, Helvetica, sans-serif">{fmt_value(key, winner_val)}</text>'
        )

    # Right panel: policy average matrix.
    right_x, right_y, right_w, right_h = 680, 320, 880, 540
    add_panel(
        lines,
        right_x,
        right_y,
        right_w,
        right_h,
        "Policy Average Matrix",
        "Lower is better for every listed metric.",
    )
    metric_col_x = right_x + 36
    policy_centers = [right_x + 310 + 145 * i for i in range(4)]
    best_col_x = right_x + right_w - 90
    for i, policy in enumerate(POLICY_ORDER):
        add(
            f'<text x="{policy_centers[i]}" y="{right_y + 112}" text-anchor="middle" font-size="19" font-weight="700" fill="{POLICY_COLORS[policy]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )
    add(
        f'<text x="{best_col_x}" y="{right_y + 112}" text-anchor="middle" font-size="19" font-weight="700" fill="#102A43" font-family="Arial, Helvetica, sans-serif">Best</text>'
    )
    for i, (key, label) in enumerate(TABLE_METRICS):
        y = right_y + 150 + i * 62
        if i % 2 == 0:
            add(
                f'<rect x="{right_x + 18}" y="{y - 30}" width="{right_w - 36}" height="50" rx="12" ry="12" fill="#F8FAFC"/>'
            )
        add(
            f'<text x="{metric_col_x}" y="{y}" font-size="19" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{label}</text>'
        )
        winner = metric_winner(policy_avg, key)
        for j, policy in enumerate(POLICY_ORDER):
            value = policy_avg[policy][key]
            fill = POLICY_COLORS[policy] if policy == winner else "#334E68"
            add(
                f'<text x="{policy_centers[j]}" y="{y}" text-anchor="middle" font-size="18" fill="{fill}" font-family="Arial, Helvetica, sans-serif">{fmt_value(key, value)}</text>'
            )
        add(
            f'<text x="{best_col_x}" y="{y}" text-anchor="middle" font-size="18" font-weight="700" fill="{POLICY_COLORS[winner]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[winner]}</text>'
        )

    add(
        '<text x="40" y="886" font-size="14" fill="#52606D" font-family="Arial, Helvetica, sans-serif">This overview intentionally avoids a single weighted score to preserve multi-dimensional behavior differences.</text>'
    )
    add("</svg>")
    return "\n".join(lines)


def build_heatmap_svg(runs: List[Dict[str, float]]) -> str:
    motions = motion_names(runs)
    mapping = run_map(runs)
    metric_keys = [key for key, _ in CORE_METRICS]
    bounds = metric_bounds(runs, metric_keys)

    lines = svg_header(
        "SBT Tracking Report (2/3): Motion Heatmap",
        "Each motion is expanded into four metric rows (Joint, RootVel, Slip, Fail). No scalar aggregation.",
    )
    add = lines.append

    panel_x, panel_y, panel_w, panel_h = 40, 120, 1520, 740
    add_panel(
        lines,
        panel_x,
        panel_y,
        panel_w,
        panel_h,
        "Motion-by-Motion Multi-Metric Heatmap",
        "Color is normalized per metric only: greener means better under that metric.",
    )

    left_w = 360
    col_w = (panel_w - left_w - 24) / 4.0
    header_y = panel_y + 108
    for j, policy in enumerate(POLICY_ORDER):
        cx = panel_x + left_w + j * col_w + (col_w - 10) / 2.0
        add(
            f'<text x="{cx:.1f}" y="{header_y}" text-anchor="middle" font-size="20" font-weight="700" fill="{POLICY_COLORS[policy]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )

    row_h = 19
    cell_h = 16
    block_gap = 8
    start_y = panel_y + 138
    for i, motion in enumerate(motions):
        block_y = start_y + i * (len(CORE_METRICS) * row_h + block_gap)
        add(
            f'<text x="{panel_x + 18}" y="{block_y + 14}" font-size="18" font-weight="700" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{motion}</text>'
        )
        for m_idx, (key, short_name) in enumerate(CORE_METRICS):
            y = block_y + 16 + m_idx * row_h
            add(
                f'<text x="{panel_x + 180}" y="{y + 12}" font-size="14" fill="#52606D" font-family="Arial, Helvetica, sans-serif">{short_name}</text>'
            )
            for j, policy in enumerate(POLICY_ORDER):
                x = panel_x + left_w + j * col_w
                run = mapping.get((motion, policy))
                if run is None or key not in run:
                    fill = "#E5E7EB"
                    label = "NA"
                    txt = "#6B7280"
                else:
                    value = float(run[key])
                    lower, upper = bounds[key]
                    score = normalize_lower_better(value, lower, upper)
                    fill = score_color(score)
                    label = fmt_value(key, value)
                    txt = text_color(score)
                add(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{col_w - 10:.1f}" height="{cell_h}" rx="8" ry="8" fill="{fill}"/>'
                )
                add(
                    f'<text x="{x + (col_w - 10) / 2:.1f}" y="{y + 12:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{txt}" font-family="Arial, Helvetica, sans-serif">{label}</text>'
                )

    # Legend.
    legend_x = panel_x + panel_w - 330
    legend_y = panel_y + panel_h - 40
    add(
        f'<text x="{legend_x}" y="{legend_y - 8}" font-size="13" fill="#52606D" font-family="Arial, Helvetica, sans-serif">worse</text>'
    )
    for i in range(220):
        t = i / 219.0
        add(
            f'<rect x="{legend_x + 50 + i}" y="{legend_y - 18}" width="1" height="10" fill="{score_color(t)}"/>'
        )
    add(
        f'<text x="{legend_x + 276}" y="{legend_y - 8}" font-size="13" fill="#52606D" font-family="Arial, Helvetica, sans-serif">better</text>'
    )

    add("</svg>")
    return "\n".join(lines)


def build_key_metrics_svg(runs: List[Dict[str, float]]) -> str:
    policy_avg = policy_averages(runs, [key for key, _ in TABLE_METRICS])
    motions = motion_names(runs)

    lines = svg_header(
        "SBT Tracking Report (3/3): Key Metrics",
        "Dedicated 16:9 page for key table and supporting diagnostics.",
    )
    add = lines.append

    # Main table.
    table_x, table_y, table_w, table_h = 40, 120, 1520, 470
    add_panel(
        lines,
        table_x,
        table_y,
        table_w,
        table_h,
        "Key Metrics Snapshot",
        "Policy-level mean values. Lower is better for all listed metrics.",
    )
    metric_x = table_x + 30
    policy_centers = [table_x + 420 + i * 220 for i in range(4)]
    best_x = table_x + table_w - 90
    for i, policy in enumerate(POLICY_ORDER):
        add(
            f'<text x="{policy_centers[i]}" y="{table_y + 112}" text-anchor="middle" font-size="20" font-weight="700" fill="{POLICY_COLORS[policy]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )
    add(
        f'<text x="{best_x}" y="{table_y + 112}" text-anchor="middle" font-size="20" font-weight="700" fill="#102A43" font-family="Arial, Helvetica, sans-serif">Best</text>'
    )
    for i, (key, label) in enumerate(TABLE_METRICS):
        y = table_y + 152 + i * 56
        if i % 2 == 0:
            add(
                f'<rect x="{table_x + 18}" y="{y - 30}" width="{table_w - 36}" height="48" rx="11" ry="11" fill="#F8FAFC"/>'
            )
        add(
            f'<text x="{metric_x}" y="{y}" font-size="19" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{label}</text>'
        )
        winner = metric_winner(policy_avg, key)
        for j, policy in enumerate(POLICY_ORDER):
            value = policy_avg[policy][key]
            fill = POLICY_COLORS[policy] if policy == winner else "#334E68"
            add(
                f'<text x="{policy_centers[j]}" y="{y}" text-anchor="middle" font-size="18" fill="{fill}" font-family="Arial, Helvetica, sans-serif">{fmt_value(key, value)}</text>'
            )
        add(
            f'<text x="{best_x}" y="{y}" text-anchor="middle" font-size="18" font-weight="700" fill="{POLICY_COLORS[winner]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[winner]}</text>'
        )

    # Bottom-left: metric wins.
    left_x, left_y, left_w, left_h = 40, 620, 740, 240
    add_panel(
        lines,
        left_x,
        left_y,
        left_w,
        left_h,
        "Metric Wins",
        "How many of the six core metrics each policy wins.",
    )
    wins = {policy: 0 for policy in POLICY_ORDER}
    for key, _ in TABLE_METRICS:
        wins[metric_winner(policy_avg, key)] += 1
    max_wins = max(wins.values()) if wins else 1
    for i, policy in enumerate(POLICY_ORDER):
        y = left_y + 112 + i * 34
        bar_w = 410 * wins[policy] / max_wins if max_wins else 0
        add(
            f'<text x="{left_x + 30}" y="{y}" font-size="18" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )
        add(
            f'<rect x="{left_x + 190}" y="{y - 18}" width="410" height="20" rx="10" ry="10" fill="#E5E7EB"/>'
        )
        add(
            f'<rect x="{left_x + 190}" y="{y - 18}" width="{bar_w:.1f}" height="20" rx="10" ry="10" fill="{POLICY_COLORS[policy]}"/>'
        )
        add(
            f'<text x="{left_x + 615}" y="{y}" text-anchor="end" font-size="17" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{wins[policy]} / 6</text>'
        )

    # Bottom-right: coverage.
    right_x, right_y, right_w, right_h = 820, 620, 740, 240
    add_panel(
        lines,
        right_x,
        right_y,
        right_w,
        right_h,
        "Data Coverage",
        "Available run count per metric and policy.",
    )
    total = len(motions)
    centers = [right_x + 280 + i * 105 for i in range(4)]
    for i, policy in enumerate(POLICY_ORDER):
        add(
            f'<text x="{centers[i]}" y="{right_y + 102}" text-anchor="middle" font-size="16" font-weight="700" fill="{POLICY_COLORS[policy]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )
    coverage_metrics = [("root_vel_xy_mse", "RootVel"), ("root_yaw_rate_error_mean", "Yaw"), ("failure_event_count", "Fail")]
    for i, (key, label) in enumerate(coverage_metrics):
        y = right_y + 132 + i * 30
        add(
            f'<text x="{right_x + 30}" y="{y}" font-size="16" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{label}</text>'
        )
        for j, policy in enumerate(POLICY_ORDER):
            count = sum(
                1
                for run in runs
                if run["policy_key"] == policy and key in run and run["motion_name"] in motions
            )
            add(
                f'<text x="{centers[j]}" y="{y}" text-anchor="middle" font-size="16" fill="#334E68" font-family="Arial, Helvetica, sans-serif">{count}/{total}</text>'
            )

    add(
        '<text x="40" y="888" font-size="14" fill="#52606D" font-family="Arial, Helvetica, sans-serif">Coverage gaps are expected for walk1_subject1 (missing RootVel, Yaw, and Fail in available summaries).</text>'
    )
    add("</svg>")
    return "\n".join(lines)


def build_small_multiples_svg(runs: List[Dict[str, float]]) -> str:
    motions = motion_names(runs)
    mapping = run_map(runs)
    metric_keys = [key for key, _ in CORE_METRICS]
    bounds = metric_bounds(runs, metric_keys)

    lines = svg_header(
        "Professional View A: Motion Small Multiples",
        "Each motion gets its own compact panel. This makes cross-motion pattern reading fast on 16:9 screens.",
    )
    add = lines.append

    # Legend.
    legend_x = WIDTH - 320
    legend_y = 96
    add(
        f'<text x="{legend_x - 56}" y="{legend_y}" font-size="13" fill="#52606D" font-family="Arial, Helvetica, sans-serif">worse</text>'
    )
    for i in range(220):
        add(
            f'<rect x="{legend_x + i}" y="{legend_y - 10}" width="1" height="8" fill="{score_color(i / 219.0)}"/>'
        )
    add(
        f'<text x="{legend_x + 228}" y="{legend_y}" font-size="13" fill="#52606D" font-family="Arial, Helvetica, sans-serif">better</text>'
    )

    panel_w = 500
    panel_h = 238
    gap_x = 15
    gap_y = 15
    start_x = 35
    start_y = 118
    left_col_w = 118
    col_w = (panel_w - left_col_w - 20) / 4.0
    row_h = 38
    cell_h = 28

    for idx, motion in enumerate(motions):
        row = idx // 3
        col = idx % 3
        x = start_x + col * (panel_w + gap_x)
        y = start_y + row * (panel_h + gap_y)
        add(
            f'<g filter="url(#shadow)"><rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" rx="18" ry="18" fill="#FFFFFF" opacity="0.97"/></g>'
        )
        add(
            f'<text x="{x + 20}" y="{y + 34}" font-size="22" font-weight="700" fill="#16324F" font-family="Arial, Helvetica, sans-serif">{motion}</text>'
        )
        for j, policy in enumerate(POLICY_ORDER):
            cx = x + left_col_w + j * col_w + (col_w - 8) / 2.0
            add(
                f'<text x="{cx:.1f}" y="{y + 60}" text-anchor="middle" font-size="14" font-weight="700" fill="{POLICY_COLORS[policy]}" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
            )
        for m_idx, (key, short_name) in enumerate(CORE_METRICS):
            row_y = y + 72 + m_idx * row_h
            add(
                f'<text x="{x + 18}" y="{row_y + 16}" font-size="15" fill="#52606D" font-family="Arial, Helvetica, sans-serif">{short_name}</text>'
            )
            for j, policy in enumerate(POLICY_ORDER):
                cell_x = x + left_col_w + j * col_w
                run = mapping.get((motion, policy))
                if run is None or key not in run:
                    fill = "#E5E7EB"
                    label = "NA"
                    txt = "#6B7280"
                else:
                    value = float(run[key])
                    lower, upper = bounds[key]
                    score = normalize_lower_better(value, lower, upper)
                    fill = score_color(score)
                    label = fmt_value(key, value)
                    txt = text_color(score)
                add(
                    f'<rect x="{cell_x:.1f}" y="{row_y:.1f}" width="{col_w - 8:.1f}" height="{cell_h}" rx="8" ry="8" fill="{fill}"/>'
                )
                add(
                    f'<text x="{cell_x + (col_w - 8) / 2:.1f}" y="{row_y + 17:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{txt}" font-family="Arial, Helvetica, sans-serif">{label}</text>'
                )

    add("</svg>")
    return "\n".join(lines)


def build_radar_parallel_svg(runs: List[Dict[str, float]]) -> str:
    metric_keys = [key for key, _ in TABLE_METRICS]
    metric_labels = ["Joint", "Link", "RootVel", "Yaw", "Slip", "Fail"]
    bounds = metric_bounds(runs, metric_keys)
    policy_avg = policy_averages(runs, metric_keys)

    # Convert to normalized "higher is better" scores.
    scores: Dict[str, List[float]] = {}
    for policy in POLICY_ORDER:
        row_scores = []
        for key in metric_keys:
            value = policy_avg[policy][key]
            if is_nan(value):
                row_scores.append(0.0)
            else:
                lower, upper = bounds[key]
                row_scores.append(normalize_lower_better(value, lower, upper))
        scores[policy] = row_scores

    lines = svg_header(
        "Professional View B: Strategy Radar + Parallel",
        "Right chart and left chart use the same normalization. Higher value means better under that metric.",
    )
    add = lines.append

    # Left: radar.
    left_x, left_y, left_w, left_h = 40, 120, 740, 740
    add_panel(
        lines,
        left_x,
        left_y,
        left_w,
        left_h,
        "Radar Profile",
        "Polygon area is not a score; inspect each axis directly.",
    )
    cx = left_x + left_w / 2
    cy = left_y + 360
    radius = 240
    n = len(metric_keys)
    for r_step in [0.25, 0.5, 0.75, 1.0]:
        r = radius * r_step
        add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="#D1D5DB" stroke-width="1"/>'
        )
        add(
            f'<text x="{cx + 6:.1f}" y="{cy - r + 14:.1f}" font-size="12" fill="#6B7280" font-family="Arial, Helvetica, sans-serif">{r_step:.2f}</text>'
        )
    for i, label in enumerate(metric_labels):
        angle = -math.pi / 2 + i * 2 * math.pi / n
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        lx = cx + (radius + 36) * math.cos(angle)
        ly = cy + (radius + 36) * math.sin(angle)
        anchor = "middle"
        if math.cos(angle) > 0.35:
            anchor = "start"
        elif math.cos(angle) < -0.35:
            anchor = "end"
        add(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="#CBD5E1" stroke-width="1"/>'
        )
        add(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="16" font-weight="700" fill="#334E68" font-family="Arial, Helvetica, sans-serif">{label}</text>'
        )

    for policy in POLICY_ORDER:
        pts = []
        for i, score in enumerate(scores[policy]):
            angle = -math.pi / 2 + i * 2 * math.pi / n
            r = radius * score
            x = cx + r * math.cos(angle)
            y = cy + r * math.sin(angle)
            pts.append(f"{x:.1f},{y:.1f}")
        points = " ".join(pts)
        color = POLICY_COLORS[policy]
        add(
            f'<polygon points="{points}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="3"/>'
        )

    legend_y = left_y + left_h - 48
    for i, policy in enumerate(POLICY_ORDER):
        x = left_x + 60 + i * 165
        color = POLICY_COLORS[policy]
        add(
            f'<rect x="{x}" y="{legend_y - 14}" width="20" height="10" rx="3" ry="3" fill="{color}"/>'
        )
        add(
            f'<text x="{x + 28}" y="{legend_y - 5}" font-size="16" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )

    # Right: parallel coordinates.
    right_x, right_y, right_w, right_h = 820, 120, 740, 740
    add_panel(
        lines,
        right_x,
        right_y,
        right_w,
        right_h,
        "Parallel Coordinates",
        "Same normalized scales as radar chart. Higher is better on every axis.",
    )
    x0 = right_x + 76
    y0 = right_y + 120
    chart_w = right_w - 130
    chart_h = 500
    axis_x = [x0 + i * chart_w / (n - 1) for i in range(n)]

    for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = y0 + (1.0 - s) * chart_h
        add(
            f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0 + chart_w:.1f}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
        )
        add(
            f'<text x="{x0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#6B7280" font-family="Arial, Helvetica, sans-serif">{s:.2f}</text>'
        )
    for i, x in enumerate(axis_x):
        add(
            f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y0 + chart_h:.1f}" stroke="#CBD5E1" stroke-width="1.2"/>'
        )
        add(
            f'<text x="{x:.1f}" y="{y0 + chart_h + 28:.1f}" text-anchor="middle" font-size="15" font-weight="700" fill="#334E68" font-family="Arial, Helvetica, sans-serif">{metric_labels[i]}</text>'
        )

    for policy in POLICY_ORDER:
        pts = []
        for i, score in enumerate(scores[policy]):
            x = axis_x[i]
            y = y0 + (1.0 - score) * chart_h
            pts.append(f"{x:.1f},{y:.1f}")
        points = " ".join(pts)
        color = POLICY_COLORS[policy]
        add(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for i, score in enumerate(scores[policy]):
            x = axis_x[i]
            y = y0 + (1.0 - score) * chart_h
            add(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#F8FAFC" stroke-width="1"/>'
            )

    legend2_y = right_y + right_h - 48
    for i, policy in enumerate(POLICY_ORDER):
        x = right_x + 42 + i * 170
        color = POLICY_COLORS[policy]
        add(
            f'<line x1="{x}" y1="{legend2_y - 8}" x2="{x + 22}" y2="{legend2_y - 8}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        add(
            f'<text x="{x + 30}" y="{legend2_y - 3}" font-size="16" fill="#102A43" font-family="Arial, Helvetica, sans-serif">{POLICY_LABELS[policy]}</text>'
        )

    add("</svg>")
    return "\n".join(lines)


def write_csv(runs: List[Dict[str, float]]) -> None:
    out_path = PLOT_DIR / "tracking_report_scores.csv"
    rows = [
        "motion,policy,joint_error_mean,link_pos_error_all_mean,root_vel_xy_mse,root_yaw_rate_error_mean,slip_time_ratio,failure_event_count,action_rate_mean"
    ]
    for motion in motion_names(runs):
        for policy in POLICY_ORDER:
            run = next(
                (
                    r
                    for r in runs
                    if r["motion_name"] == motion and r["policy_key"] == policy
                ),
                None,
            )
            if run is None:
                continue
            vals = []
            for key in [
                "joint_error_mean",
                "link_pos_error_all_mean",
                "root_vel_xy_mse",
                "root_yaw_rate_error_mean",
                "slip_time_ratio",
                "failure_event_count",
                "action_rate_mean",
            ]:
                if key not in run:
                    vals.append("")
                elif key == "failure_event_count":
                    vals.append(str(run[key]))
                else:
                    vals.append(f"{float(run[key]):.6f}")
            rows.append(",".join([motion, policy] + vals))
    out_path.write_text("\n".join(rows) + "\n")


def main() -> None:
    global LOG_DIR, PLOT_DIR  # noqa: PLW0603 - CLI overrides module defaults.

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-dir",
        default=str(LOG_DIR),
        help="Directory containing benchmark logs: <motion>/<policy>/summary.json",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PLOT_DIR),
        help="Directory to write report SVGs/CSV.",
    )
    args = parser.parse_args()

    LOG_DIR = Path(args.log_dir).resolve()
    PLOT_DIR = Path(args.output_dir).resolve()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        raise SystemExit(f"No summary files found under {LOG_DIR}")

    outputs = {
        "tracking_report_overview.svg": build_overview_svg(runs),
        "tracking_report_heatmap.svg": build_heatmap_svg(runs),
        "tracking_report_key_metrics.svg": build_key_metrics_svg(runs),
        "pro_motions_small_multiples.svg": build_small_multiples_svg(runs),
        "pro_strategies_radar_parallel.svg": build_radar_parallel_svg(runs),
    }

    # Keep the legacy filename as a convenience alias to page 1.
    outputs["tracking_report.svg"] = outputs["tracking_report_overview.svg"]

    for name, content in outputs.items():
        path = PLOT_DIR / name
        path.write_text(content)
        print(f"Wrote {path}")

    write_csv(runs)
    print(f"Wrote {PLOT_DIR / 'tracking_report_scores.csv'}")


if __name__ == "__main__":
    main()
