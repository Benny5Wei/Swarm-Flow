#!/usr/bin/env python3
"""Render dependency-free SVG trajectory visualizations for a collection run.

The input uses AirSim local NED coordinates: x=forward, y=right, z=down.
Outputs use the conventional height = -z so upward flight is positive.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

COLORS = {"Drone1": "#1677ff", "Drone2": "#ef476f", "Drone3": "#06a77d"}
PHASES = {
    "takeoff_lateral_line": "Take off (line)",
    "line_forward_10m": "Line forward 10 m",
    "line_to_triangle_x": "Line → triangle (forward)",
    "line_to_triangle_y": "Line → triangle (lateral)",
    "triangle_forward_8m": "Triangle forward 8 m",
    "triangle_to_line_y": "Triangle → line (lateral)",
    "triangle_to_line_x": "Triangle → line (forward)",
    "land_lateral_line": "Land (line)",
    "land_descent_fallback": "Landing descent assist",
}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def fmt(value: float) -> str:
    return f"{value:.2f}"


def read_csv(path: Path):
    rows = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            drone = row["drone_id"]
            rows[drone].append({
                "time_ns": int(row["timestamp_ns"]),
                "x": float(row["x_ned_m"]),
                "y": float(row["y_ned_m"]),
                "z": float(row["z_ned_m"]),
            })
    return dict(sorted(rows.items()))


def scale_range(values: Iterable[float], min_span: float = 1.0, pad_ratio: float = 0.07):
    lo, hi = min(values), max(values)
    span = max(hi - lo, min_span)
    pad = span * pad_ratio
    return lo - pad, hi + pad


def ticks(lo: float, hi: float, count: int = 5):
    span = hi - lo
    raw = span / max(count, 1)
    power = 10 ** math.floor(math.log10(raw)) if raw else 1
    step = next(v * power for v in (1, 2, 5, 10) if v * power >= raw)
    first = math.ceil(lo / step) * step
    out = []
    x = first
    while x <= hi + step * 1e-8:
        out.append(x)
        x += step
    return out


def path_points(points, xf, yf, max_points: int = 1000):
    step = max(1, math.ceil(len(points) / max_points))
    selected = points[::step]
    if selected[-1] is not points[-1]:
        selected.append(points[-1])
    return " ".join(f"{xf(p):.1f},{yf(p):.1f}" for p in selected)


def svg_header(width, height, title):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">{esc(title)}</title><desc id="desc">Three-drone AirSim trajectory visualization.</desc>
<style>
  text {{ font-family: Arial, "Noto Sans CJK SC", sans-serif; fill: #162033; }}
  .title {{ font-size: 27px; font-weight: 700; }} .subtitle {{ font-size: 14px; fill: #526079; }}
  .panel-title {{ font-size: 18px; font-weight: 700; }} .axis {{ font-size: 12px; fill: #46536a; }}
  .tick {{ font-size: 11px; fill: #60708d; }} .small {{ font-size: 11px; fill: #526079; }}
  .grid {{ stroke: #dbe3f0; stroke-width: 1; }} .border {{ fill: #fff; stroke: #b8c6dc; stroke-width: 1.2; }}
  .legend {{ font-size: 13px; font-weight: 600; }}
</style>
<rect width="100%" height="100%" fill="#f5f8fc"/>
'''


def axes(svg, box, x_range, y_range, x_label, y_label, invert_y=False):
    left, top, width, height = box
    x0, x1 = x_range
    y0, y1 = y_range
    svg.append(f'<rect class="border" x="{left}" y="{top}" width="{width}" height="{height}" rx="8"/>')
    xf = lambda x: left + (x - x0) / (x1 - x0) * width
    if invert_y:
        yf = lambda y: top + (y - y0) / (y1 - y0) * height
    else:
        yf = lambda y: top + height - (y - y0) / (y1 - y0) * height
    for tick in ticks(x0, x1):
        px = xf(tick)
        svg.append(f'<line class="grid" x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{top + height}"/>')
        svg.append(f'<text class="tick" x="{px:.1f}" y="{top + height + 18}" text-anchor="middle">{fmt(tick)}</text>')
    for tick in ticks(y0, y1):
        py = yf(tick)
        svg.append(f'<line class="grid" x1="{left}" y1="{py:.1f}" x2="{left + width}" y2="{py:.1f}"/>')
        svg.append(f'<text class="tick" x="{left - 8}" y="{py + 4:.1f}" text-anchor="end">{fmt(tick)}</text>')
    svg.append(f'<text class="axis" x="{left + width/2:.1f}" y="{top + height + 42}" text-anchor="middle">{esc(x_label)}</text>')
    svg.append(f'<text class="axis" transform="translate({left - 48} {top + height/2}) rotate(-90)" text-anchor="middle">{esc(y_label)}</text>')
    return xf, yf


def event_data(events, origin_ns):
    phases = []
    started = {}
    for event in events:
        name, status = event.get("name"), event.get("status")
        if name not in PHASES:
            continue
        if status == "started":
            started[name] = event["timestamp_ns"]
        elif status == "completed" and name in started:
            phases.append((name, started.pop(name), event["timestamp_ns"]))
    return phases


def render(run_dir: Path, output_dir: Path):
    trajectory = run_dir / "trajectory" / "all_drones_20hz.csv"
    events_path = run_dir / "events.json"
    manifest_path = run_dir / "manifest.json"
    data = read_csv(trajectory)
    if not data:
        raise ValueError(f"No trajectory records found in {trajectory}")
    all_points = [p for drone in data.values() for p in drone]
    t0 = min(p["time_ns"] for p in all_points)
    x_range = scale_range([p["x"] for p in all_points])
    y_range = scale_range([p["y"] for p in all_points])
    h_range = scale_range([-p["z"] for p in all_points], min_span=5)
    end_s = (max(p["time_ns"] for p in all_points) - t0) / 1e9
    time_range = (0, max(end_s, 1.0))
    events = json.loads(events_path.read_text(encoding="utf-8")) if events_path.exists() else []
    phases = event_data(events, t0)
    instruction = ""
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            instruction = manifest.get("instruction", "") or manifest.get("language_instruction", "")
        except json.JSONDecodeError:
            pass
    if not instruction:
        instruction = "三架无人机：一字起飞 → 三角编队 → 前飞 8 米 → 一字落地"

    output_dir.mkdir(parents=True, exist_ok=True)
    # 1. Top-down X-Y view
    w, h = 1500, 960
    plot = (105, 165, 830, 665)
    svg = [svg_header(w, h, "Top-down three-drone trajectory"),
           '<text class="title" x="55" y="52">三机飞行轨迹 · 俯视图</text>',
           f'<text class="subtitle" x="55" y="80">{esc(instruction)} · AirSim local NED: x=前方, y=右方</text>',
           '<text class="small" x="55" y="105">圆点：采集开始位置　▲：采集结束位置　轨迹按时间顺序连接</text>']
    xf, yf = axes(svg, plot, x_range, y_range, "x_ned_m — 前方 (m)", "y_ned_m — 右方 (m)")
    svg.append('<text class="panel-title" x="105" y="140">平面航迹</text>')
    for drone, points in data.items():
        color = COLORS.get(drone, "#6b7280")
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" opacity="0.92" points="{path_points(points, lambda p: xf(p["x"]), lambda p: yf(p["y"]))}"/>')
        first, last = points[0], points[-1]
        svg.append(f'<circle cx="{xf(first["x"]):.1f}" cy="{yf(first["y"]):.1f}" r="6" fill="white" stroke="{color}" stroke-width="3"/>')
        lx, ly = xf(last["x"]), yf(last["y"])
        svg.append(f'<path d="M {lx:.1f} {ly-8:.1f} L {lx-7:.1f} {ly+6:.1f} L {lx+7:.1f} {ly+6:.1f} Z" fill="{color}"/>')
    # Side panel statistics / legend
    px, py = 1005, 165
    svg += ['<rect class="border" x="975" y="165" width="470" height="665" rx="8"/>',
            '<text class="panel-title" x="1010" y="205">图例与任务阶段</text>']
    yy = 242
    for drone, points in data.items():
        color = COLORS.get(drone, "#6b7280")
        first, last = points[0], points[-1]
        length = sum(math.hypot(b["x"]-a["x"], b["y"]-a["y"], b["z"]-a["z"]) for a,b in zip(points, points[1:]))
        svg.append(f'<line x1="1012" y1="{yy-5}" x2="1044" y2="{yy-5}" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<text class="legend" x="1058" y="{yy}">{esc(drone)}</text>')
        svg.append(f'<text class="small" x="1058" y="{yy+18}">采样 {len(points):,} 点 · 路径长度 {length:.1f} m</text>')
        svg.append(f'<text class="small" x="1058" y="{yy+35}">起点 ({first["x"]:.1f}, {first["y"]:.1f}) · 终点 ({last["x"]:.1f}, {last["y"]:.1f})</text>')
        yy += 82
    svg.append(f'<text class="small" x="1010" y="{yy+4}">阶段（相对采集开始时间）</text>')
    yy += 28
    for name, start, end in phases:
        s, e = (start-t0)/1e9, (end-t0)/1e9
        svg.append(f'<text class="small" x="1010" y="{yy}">{esc(PHASES[name])}</text>')
        svg.append(f'<text class="small" x="1405" y="{yy}" text-anchor="end">{s:.1f}–{e:.1f}s</text>')
        yy += 23
    svg.append(f'<text class="small" x="55" y="915">数据源：trajectory/all_drones_20hz.csv · 可复现生成：tools/visualize_trajectory.py</text></svg>')
    (output_dir / "trajectory_topdown_xy.svg").write_text("\n".join(svg), encoding="utf-8")

    # 2. Height vs. time
    w, h = 1500, 840
    plot = (105, 145, 1320, 560)
    svg = [svg_header(w, h, "Three-drone altitude over time"),
           '<text class="title" x="55" y="52">三机高度曲线</text>',
           '<text class="subtitle" x="55" y="80">高度 = −z_ned_m；AirSim NED 的 z 轴朝下，因此图中正值表示离地上升</text>']
    xf, yf = axes(svg, plot, time_range, h_range, "相对采集开始时间 (s)", "高度 −z_ned_m (m)")
    svg.append('<text class="panel-title" x="105" y="120">起飞、编队转换、前飞与降落过程</text>')
    for name, start, end in phases:
        s, e = (start-t0)/1e9, (end-t0)/1e9
        l, r = xf(s), xf(e)
        svg.append(f'<rect x="{l:.1f}" y="{plot[1]}" width="{max(1,r-l):.1f}" height="{plot[3]}" fill="#8394b8" opacity="0.075"/>')
        svg.append(f'<line x1="{l:.1f}" y1="{plot[1]}" x2="{l:.1f}" y2="{plot[1]+plot[3]}" stroke="#8394b8" stroke-width="1" stroke-dasharray="4 4"/>')
    for drone, points in data.items():
        color = COLORS.get(drone, "#6b7280")
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" points="{path_points(points, lambda p: xf((p["time_ns"]-t0)/1e9), lambda p: yf(-p["z"]))}"/>')
    lx = 112
    for drone in data:
        color = COLORS.get(drone, "#6b7280")
        svg.append(f'<line x1="{lx}" y1="740" x2="{lx+26}" y2="740" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<text class="legend" x="{lx+34}" y="745">{esc(drone)}</text>')
        lx += 145
    svg.append('<text class="small" x="55" y="800">浅色竖带表示任务动作的时间范围；轨迹采样频率约 20 Hz。</text></svg>')
    (output_dir / "trajectory_altitude_time.svg").write_text("\n".join(svg), encoding="utf-8")

    # 3. Isometric projection of x/y/height for a compact 3-D trajectory view.
    w, h = 1500, 940
    left, top, width, height = 120, 160, 1120, 640
    x_mid, y_mid, h_mid = (x_range[0] + x_range[1]) / 2, (y_range[0] + y_range[1]) / 2, (h_range[0] + h_range[1]) / 2
    x_span, y_span, h_span = x_range[1] - x_range[0], y_range[1] - y_range[0], h_range[1] - h_range[0]
    # Oblique/isometric-like projection. It is deliberately labeled as such rather than pretending it is a camera view.
    project = lambda x, y, height_m: (
        left + width / 2 + ((x - x_mid) / x_span * 0.82 - (y - y_mid) / y_span * 0.52) * width * 0.54,
        top + height * 0.61 - ((x - x_mid) / x_span * 0.20 + (y - y_mid) / y_span * 0.30 + (height_m - h_mid) / h_span * 0.90) * height * 0.55,
    )
    svg = [svg_header(w, h, "Three-drone 3D trajectory projection"),
           '<text class="title" x="55" y="52">三机飞行轨迹 · 三维投影</text>',
           '<text class="subtitle" x="55" y="80">等距投影：x=前方，y=右方，高度=−z；用于查看编队变换和高度变化</text>']
    # Ground-plane grid: x/y at zero height reference.
    for value in ticks(x_range[0], x_range[1]):
        a, b = project(value, y_range[0], 0), project(value, y_range[1], 0)
        svg.append(f'<line class="grid" x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>')
    for value in ticks(y_range[0], y_range[1]):
        a, b = project(x_range[0], value, 0), project(x_range[1], value, 0)
        svg.append(f'<line class="grid" x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>')
    origin = project(x_range[0], y_range[0], 0)
    ax, ay = project(x_range[1], y_range[0], 0)
    bx, by = project(x_range[0], y_range[1], 0)
    cx, cy = project(x_range[0], y_range[0], h_range[1])
    svg += [f'<line x1="{origin[0]:.1f}" y1="{origin[1]:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="#526079" stroke-width="2"/>',
            f'<line x1="{origin[0]:.1f}" y1="{origin[1]:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#526079" stroke-width="2"/>',
            f'<line x1="{origin[0]:.1f}" y1="{origin[1]:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="#526079" stroke-width="2"/>',
            f'<text class="axis" x="{ax+14:.1f}" y="{ay+4:.1f}">x 前方 (m)</text>',
            f'<text class="axis" x="{bx-8:.1f}" y="{by+18:.1f}">y 右方 (m)</text>',
            f'<text class="axis" x="{cx-6:.1f}" y="{cy-12:.1f}">高度 (m)</text>']
    for drone, points in data.items():
        color = COLORS.get(drone, "#6b7280")
        coords = path_points(points, lambda p: project(p["x"], p["y"], -p["z"])[0], lambda p: project(p["x"], p["y"], -p["z"])[1])
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round" opacity="0.93" points="{coords}"/>')
        first, last = points[0], points[-1]
        fx, fy = project(first["x"], first["y"], -first["z"])
        lx, ly = project(last["x"], last["y"], -last["z"])
        svg.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="6" fill="white" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<path d="M {lx:.1f} {ly-8:.1f} L {lx-7:.1f} {ly+6:.1f} L {lx+7:.1f} {ly+6:.1f} Z" fill="{color}"/>')
    lx = 180
    for drone in data:
        color = COLORS.get(drone, "#6b7280")
        svg.append(f'<line x1="{lx}" y1="865" x2="{lx+28}" y2="865" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<text class="legend" x="{lx+38}" y="870">{esc(drone)}</text>')
        lx += 160
    svg.append('<text class="small" x="55" y="915">圆点：采集开始位置　▲：采集结束位置。该图为坐标投影，不是世界地图或相机画面。</text></svg>')
    (output_dir / "trajectory_3d.svg").write_text("\n".join(svg), encoding="utf-8")

    # 4. A combined HTML index that embeds the SVGs as direct local links.
    index = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>轨迹可视化</title>
<style>body{{margin:0;background:#f5f8fc;color:#162033;font-family:Arial,"Noto Sans CJK SC",sans-serif}}main{{max-width:1500px;margin:auto;padding:28px}}h1{{margin:0 0 8px}}p{{color:#526079}}section{{background:white;border:1px solid #d7e0ee;border-radius:12px;margin:20px 0;overflow:hidden}}object{{display:block;width:100%;border:0;min-height:830px}}</style>
<main><h1>三机任务轨迹可视化</h1><p>{esc(instruction)}</p>
<section><object type="image/svg+xml" data="trajectory_topdown_xy.svg">请直接打开 trajectory_topdown_xy.svg</object></section>
<section><object type="image/svg+xml" data="trajectory_altitude_time.svg">请直接打开 trajectory_altitude_time.svg</object></section>
<section><object type="image/svg+xml" data="trajectory_3d.svg">请直接打开 trajectory_3d.svg</object></section>
</main></html>'''
    (output_dir / "trajectory_visualization.html").write_text(index, encoding="utf-8")

    summary = {
        "coordinate_system": "AirSim local NED: x=forward, y=right, z=down; visualized altitude=-z",
        "source": str(trajectory.relative_to(run_dir)),
        "duration_s": round(end_s, 3),
        "drones": {name: {"samples": len(points)} for name, points in data.items()},
        "outputs": ["trajectory_topdown_xy.svg", "trajectory_altitude_time.svg", "trajectory_3d.svg", "trajectory_visualization.html"],
    }
    (output_dir / "trajectory_visualization.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Collection run directory")
    parser.add_argument("--output-dir", type=Path, help="Default: <run-dir>/preview")
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "preview"
    result = render(args.run_dir.resolve(), output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
