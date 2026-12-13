#!/usr/bin/env python3
"""Create focused, human-readable visualizations for one three-drone mission.

This renderer deliberately isolates the commanded mission interval from later
landing-assist data, which is retained in the raw trajectory files separately.
It needs only Python's standard library and emits SVG, PNG-ready SVG, and an
interactive standalone HTML playback page.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import html
import json
import math
from pathlib import Path

COLORS = {"Drone1": "#1677ff", "Drone2": "#ef476f", "Drone3": "#00a878"}
STAGES = [
    ("place_lateral_line", "completed", "一字就位（地面）"),
    ("takeoff_lateral_line", "completed", "一字起飞"),
    ("line_to_triangle_x", "completed", "中机前移"),
    ("line_to_triangle_y", "completed", "三角编队完成"),
    ("triangle_forward_8m", "completed", "三角编队前飞 8 m"),
    ("triangle_to_line_y", "completed", "外侧机回到一字横距"),
    ("triangle_to_line_x", "completed", "一字编队恢复"),
]


def esc(x): return html.escape(str(x), quote=True)
def fmt(x): return f"{x:.1f}"


def load_run(run_dir: Path):
    data = {}
    with (run_dir / "trajectory" / "all_drones_20hz.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            data.setdefault(row["drone_id"], []).append((
                int(row["timestamp_ns"]), float(row["x_ned_m"]),
                float(row["y_ned_m"]), -float(row["z_ned_m"]),
            ))
    for points in data.values(): points.sort()
    events = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
    lookup = {(e["name"], e["status"]): e["timestamp_ns"] for e in events}
    stages = [(lookup[(name, status)], label) for name, status, label in STAGES]
    return dict(sorted(data.items())), stages


def nearest(points, timestamp_ns):
    times = [p[0] for p in points]
    pos = bisect.bisect_left(times, timestamp_ns)
    choices = [points[max(0, min(len(points) - 1, pos))]]
    if pos: choices.append(points[pos - 1])
    return min(choices, key=lambda p: abs(p[0] - timestamp_ns))


def between(points, start, end):
    return [p for p in points if start <= p[0] <= end]


def bounds(data, start, end):
    core = [p for points in data.values() for p in between(points, start, end)]
    xs, ys = [p[1] for p in core], [p[2] for p in core]
    lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
    # Fixed margin keeps every storyboard tile on the same visual scale.
    return (lo_x - 1.0, hi_x + 1.0, min(-4.2, lo_y - .75), max(4.2, hi_y + .75))


def map_xy(x, y, box, area):
    left, top, width, height = box
    x0, x1, y0, y1 = area
    return left + (x-x0)/(x1-x0)*width, top+height-(y-y0)/(y1-y0)*height


def svg_start(width, height, title):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<title>{esc(title)}</title><style>
text{{font-family:Arial,"Noto Sans CJK SC",sans-serif;fill:#17233b}} .title{{font-size:28px;font-weight:700}} .sub{{font-size:14px;fill:#576782}} .head{{font-size:17px;font-weight:700}} .label{{font-size:12px;fill:#53647e}} .tiny{{font-size:10px;fill:#64748b}} .grid{{stroke:#d8e2f0;stroke-width:1}} .axis{{stroke:#8998b2;stroke-width:1.3}} .panel{{fill:#fff;stroke:#c5d2e5;stroke-width:1.2}}
</style><rect width="100%" height="100%" fill="#f5f8fc"/>'''


def ticks(svg, box, area):
    left, top, width, height = box
    x0, x1, y0, y1 = area
    for x in range(math.ceil(x0), math.floor(x1)+1, 2):
        px, _ = map_xy(x, y0, box, area)
        svg.append(f'<line class="grid" x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{top+height}"/>')
        svg.append(f'<text class="tiny" x="{px:.1f}" y="{top+height+14}" text-anchor="middle">{x}</text>')
    for y in range(math.ceil(y0), math.floor(y1)+1, 2):
        _, py = map_xy(x0, y, box, area)
        svg.append(f'<line class="grid" x1="{left}" y1="{py:.1f}" x2="{left+width}" y2="{py:.1f}"/>')
        svg.append(f'<text class="tiny" x="{left-5}" y="{py+3:.1f}" text-anchor="end">{y}</text>')


def path(points, box, area, cap=1000):
    if not points: return ""
    stride = max(1, math.ceil(len(points)/cap))
    chosen = points[::stride]
    if chosen[-1] != points[-1]: chosen.append(points[-1])
    return " ".join(f"{map_xy(p[1],p[2],box,area)[0]:.1f},{map_xy(p[1],p[2],box,area)[1]:.1f}" for p in chosen)


def arrow(svg, a, b, color):
    ax, ay = a; bx, by = b
    svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="2.5"/>')
    ang = math.atan2(by-ay, bx-ax)
    p1 = (bx - 10*math.cos(ang-.52), by - 10*math.sin(ang-.52))
    p2 = (bx - 10*math.cos(ang+.52), by - 10*math.sin(ang+.52))
    svg.append(f'<path d="M {bx:.1f} {by:.1f} L {p1[0]:.1f} {p1[1]:.1f} L {p2[0]:.1f} {p2[1]:.1f} Z" fill="{color}"/>')


def render_core(data, stages, area, out: Path):
    start, end = stages[0][0], stages[-1][0]
    w, h, plot = 1550, 1060, (115, 155, 880, 595)
    svg = [svg_start(w,h,"Three-drone mission core trajectory"),
      '<text class="title" x="55" y="52">任务核心航迹：一字 → 三角 → 前飞 8 m → 一字</text>',
      '<text class="sub" x="55" y="79">只显示 3.0–31.5 s 的任务主体；不混入后续降落辅助轨迹。编号圆点对应下方阶段表。</text>',
      '<text class="head" x="115" y="130">俯视轨迹（x：前方；y：右方）</text>']
    svg.append(f'<rect class="panel" x="{plot[0]}" y="{plot[1]}" width="{plot[2]}" height="{plot[3]}" rx="8"/>')
    ticks(svg, plot, area)
    # Full actual core track in drone colors with arrows at each commanded stage end.
    for drone, points in data.items():
        core = between(points,start,end); color=COLORS[drone]
        svg.append(f'<polyline points="{path(core,plot,area)}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>')
    snapshots = [[nearest(data[d], t) for d in data] for t,_ in stages]
    for idx,(timestamp,label) in enumerate(stages):
        frame = [nearest(data[d],timestamp) for d in data]
        # Dotted line makes the current formation readable at each milestone.
        pts=[map_xy(p[1],p[2],plot,area) for p in frame]
        svg.append('<polyline points="'+" ".join(f"{x:.1f},{y:.1f}" for x,y in pts)+'" fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4 4"/>')
        for drone,p in zip(data,frame):
            x,y=map_xy(p[1],p[2],plot,area); c=COLORS[drone]
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.7" fill="white" stroke="{c}" stroke-width="2.8"/>')
        # Number is placed at the formation centroid to avoid three repeated labels.
        cx=sum(x for x,_ in pts)/3; cy=sum(y for _,y in pts)/3
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy-15:.1f}" r="10" fill="#1e293b"/><text x="{cx:.1f}" y="{cy-11:.1f}" text-anchor="middle" style="font-size:11px;fill:white;font-weight:700">{idx}</text>')
    svg += ['<text class="label" x="555" y="790" text-anchor="middle">x_ned_m — 前方 (m)</text>',
            '<text class="label" transform="translate(43 452) rotate(-90)" text-anchor="middle">y_ned_m — 右方 (m)</text>']
    # Stage legend
    svg += ['<rect class="panel" x="1040" y="155" width="455" height="595" rx="8"/>', '<text class="head" x="1070" y="195">飞行动作顺序（实际记录）</text>']
    first_time=stages[0][0]
    y=232
    for idx,(timestamp,label) in enumerate(stages):
        frame=[nearest(data[d],timestamp) for d in data]
        rel=(timestamp-first_time)/1e9
        svg.append(f'<circle cx="1081" cy="{y-5}" r="11" fill="#1e293b"/><text x="1081" y="{y-1}" text-anchor="middle" style="font-size:11px;fill:white;font-weight:700">{idx}</text>')
        svg.append(f'<text class="label" x="1103" y="{y-2}" style="font-weight:700">{esc(label)}</text>')
        svg.append(f'<text class="tiny" x="1103" y="{y+14}">t = {rel:.1f}s · D1/D2/D3 高度：{frame[0][3]:.1f} / {frame[1][3]:.1f} / {frame[2][3]:.1f} m</text>')
        y+=69
    svg.append('<text class="tiny" x="1070" y="707">实线：各机真实轨迹；虚线：该阶段三机组成的队形；</text>')
    svg.append('<text class="tiny" x="1070" y="724">0 为地面就位，1 开始空中一字，2–3 形成三角，4 前飞完成，5–6 恢复一字。</text>')
    # Height panel directly shows takeoff even though it is not visible in x/y.
    box=(115,850,1380,145); hs=[p[3] for pts in data.values() for p in between(pts,start,end)]
    min_h,max_h=-6,22
    svg.append(f'<rect class="panel" x="{box[0]}" y="{box[1]}" width="{box[2]}" height="{box[3]}" rx="8"/>')
    svg.append('<text class="head" x="135" y="878">高度变化（显示起飞过程）</text>')
    def tx(t): return box[0]+(t-start)/(end-start)*box[2]
    def ty(z): return box[1]+box[3]-18-(z-min_h)/(max_h-min_h)*(box[3]-40)
    for drone,points in data.items():
        core=between(points,start,end)
        coords=" ".join(f"{tx(p[0]):.1f},{ty(p[3]):.1f}" for p in core[::max(1,len(core)//650)])
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{COLORS[drone]}" stroke-width="2.2"/>')
    for idx,(t,_) in enumerate(stages):
        x=tx(t);svg.append(f'<line x1="{x:.1f}" y1="{box[1]+21}" x2="{x:.1f}" y2="{box[1]+box[3]-16}" stroke="#94a3b8" stroke-dasharray="3 4"/>')
        svg.append(f'<text class="tiny" x="{x:.1f}" y="{box[1]+box[3]-4}" text-anchor="middle">{idx}</text>')
    svg.append('<text class="tiny" x="145" y="978">高度 = −z_ned_m；图中编号与俯视图和阶段表一致。数据源：all_drones_20hz.csv。</text></svg>')
    out.write_text("\n".join(svg),encoding="utf-8")


def render_story(data, stages, area, out: Path):
    w,h=1600,1040
    svg=[svg_start(w,h,"Mission storyboard"),'<text class="title" x="50" y="52">分阶段故事板：三架无人机到底怎么飞</text>', '<text class="sub" x="50" y="79">所有小图使用同一坐标范围。每个圆点为无人机当前位置；虚线连接三机，直观显示编队形状。</text>']
    layout=[(55,135),(445,135),(835,135),(1225,135),(250,590),(640,590),(1030,590)]
    for idx,((timestamp,label),(left,top)) in enumerate(zip(stages,layout)):
        bw,bh=320,360; plot=(left+42,top+80,248,206)
        svg.append(f'<rect class="panel" x="{left}" y="{top}" width="{bw}" height="{bh}" rx="10"/>')
        svg.append(f'<circle cx="{left+25}" cy="{top+28}" r="13" fill="#1e293b"/><text x="{left+25}" y="{top+32}" text-anchor="middle" style="font-size:12px;fill:white;font-weight:700">{idx}</text>')
        svg.append(f'<text class="head" x="{left+47}" y="{top+27}">{esc(label)}</text>')
        svg.append(f'<text class="tiny" x="{left+47}" y="{top+45}">任务开始后 {(timestamp-stages[0][0])/1e9:.1f} s</text>')
        svg.append(f'<rect class="panel" x="{plot[0]}" y="{plot[1]}" width="{plot[2]}" height="{plot[3]}" rx="5"/>')
        ticks(svg,plot,area)
        frame=[nearest(data[d],timestamp) for d in data]
        coords=[map_xy(p[1],p[2],plot,area) for p in frame]
        svg.append('<polyline points="'+" ".join(f"{x:.1f},{y:.1f}" for x,y in coords)+'" fill="none" stroke="#94a3b8" stroke-width="1.7" stroke-dasharray="5 4"/>')
        for drone,p,(x,y) in zip(data,frame,coords):
            c=COLORS[drone]
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="white" stroke="{c}" stroke-width="3"/>')
            svg.append(f'<text x="{x:.1f}" y="{y-11:.1f}" text-anchor="middle" style="font-size:10px;fill:{c};font-weight:700">{esc(drone)}</text>')
        d1,d2,d3=frame
        svg.append(f'<text class="tiny" x="{left+18}" y="{top+316}">D1  ({d1[1]:.1f}, {d1[2]:.1f})  高 {d1[3]:.1f} m</text>')
        svg.append(f'<text class="tiny" x="{left+18}" y="{top+333}">D2  ({d2[1]:.1f}, {d2[2]:.1f})  高 {d2[3]:.1f} m</text>')
        svg.append(f'<text class="tiny" x="{left+18}" y="{top+350}">D3  ({d3[1]:.1f}, {d3[2]:.1f})  高 {d3[3]:.1f} m</text>')
    svg.append('<text class="tiny" x="55" y="1010">坐标：AirSim local NED，x 为前方、y 为右方、高度为 −z。该图刻意只涵盖任务核心，降落辅助保留在完整原始轨迹中。</text></svg>')
    out.write_text("\n".join(svg),encoding="utf-8")


def render_html(data, stages, area, out: Path):
    start,end=stages[0][0],stages[-1][0]
    # 5 Hz preserves visible motion but keeps the HTML comfortably sized.
    frames=[]
    for drone,points in data.items():
        sampled=[]; last=-1
        for t,x,y,z in between(points,start,end):
            if t-last>=200_000_000 or not sampled:
                sampled.append([round((t-start)/1e9,3),round(x,3),round(y,3),round(z,3)])
                last=t
        frames.append(sampled)
    playback={"drones":list(data),"colors":[COLORS[d] for d in data],"tracks":frames,"stages":[[round((t-start)/1e9,3),label] for t,label in stages],"bounds":list(area),"duration":round((end-start)/1e9,3)}
    payload=json.dumps(playback,ensure_ascii=False,separators=(',',':'))
    template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三机任务回放</title>
<style>body{margin:0;background:#f5f8fc;color:#17233b;font-family:Arial,"Noto Sans CJK SC",sans-serif}main{max-width:1200px;margin:auto;padding:28px}h1{margin:0 0 8px;font-size:28px}p{color:#576782}.card{background:white;border:1px solid #c5d2e5;border-radius:12px;padding:18px;margin-top:18px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 275px;gap:18px}@media(max-width:760px){.grid{grid-template-columns:1fr}}svg{width:100%;height:auto;background:#fff;border:1px solid #d8e2f0;border-radius:8px}.info{line-height:1.8;background:#f8fafc;border-radius:8px;padding:14px}.tag{display:inline-block;border-radius:5px;padding:2px 7px;background:#e8eef9;font-size:13px;font-weight:700}button{border:0;border-radius:7px;padding:9px 15px;background:#1677ff;color:#fff;font-weight:700;cursor:pointer}input{width:min(680px,80%)}.note{font-size:13px;color:#64748b}</style>
<main><h1>三机任务核心回放</h1><p>仅回放“一字起飞 → 三角编队 → 前飞 8 米 → 恢复一字”的核心 28.5 秒；避免长降落过程掩盖任务动作。</p><div class="card grid"><div><svg id="scene" viewBox="0 0 850 620"><rect width="850" height="620" fill="#fff"/><g id="grid"></g><g id="trail"></g><g id="formation"></g><g id="labels"></g></svg><div style="margin:14px 0 4px"><button id="play">▶ 播放</button> <button id="reset">↺ 重置</button>　<label>速度 <select id="speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="5">5×</option></select></label></div><input id="slider" type="range" min="0" max="1" step="0.01" value="0"><div class="note">拖动时间滑块；彩色线条为最近 4 秒的尾迹，圆点为当前位置，虚线连接三机形成的队形。</div></div><aside class="info"><div><span class="tag" id="phase">—</span></div><div style="margin-top:14px"><b>任务时间</b><br><span id="time">0.0 s</span> / <span id="duration">—</span></div><div style="margin-top:14px"><b>三机实时位置</b><div id="positions"></div></div><div style="margin-top:14px"><b>读图说明</b><br>横轴 x 为向前，纵轴 y 为向右。高度单列显示，因 AirSim 使用 NED 坐标，绘图高度为 −z。</div></aside></div></main>
<script>const D=__DATA__;const S=document.getElementById('scene'),G=document.getElementById('grid'),T=document.getElementById('trail'),F=document.getElementById('formation'),L=document.getElementById('labels');const ns='http://www.w3.org/2000/svg';const q=(n,a={})=>{let e=document.createElementNS(ns,n);for(let k in a)e.setAttribute(k,a[k]);return e};const [x0,x1,y0,y1]=D.bounds,box={l:78,t:46,w:700,h:470};const xy=(x,y)=>[box.l+(x-x0)/(x1-x0)*box.w,box.t+box.h-(y-y0)/(y1-y0)*box.h];for(let x=Math.ceil(x0);x<=Math.floor(x1);x+=2){let p=xy(x,y0)[0];G.append(q('line',{x1:p,y1:box.t,x2:p,y2:box.t+box.h,stroke:'#d8e2f0'}));let z=q('text',{x:p,y:box.t+box.h+22,'text-anchor':'middle',fill:'#64748b','font-size':12});z.textContent=x;G.append(z)}for(let y=Math.ceil(y0);y<=Math.floor(y1);y+=2){let p=xy(x0,y)[1];G.append(q('line',{x1:box.l,y1:p,x2:box.l+box.w,y2:p,stroke:'#d8e2f0'}));let z=q('text',{x:box.l-8,y:p+4,'text-anchor':'end',fill:'#64748b','font-size':12});z.textContent=y;G.append(z)}G.append(q('rect',{x:box.l,y:box.t,width:box.w,height:box.h,fill:'none',stroke:'#94a3b8'}));let a=q('text',{x:428,y:590,'text-anchor':'middle',fill:'#53647e','font-size':14});a.textContent='x_ned_m — 前方 (m)';G.append(a);let b=q('text',{x:20,y:285,fill:'#53647e','font-size':14,transform:'rotate(-90 20 285)','text-anchor':'middle'});b.textContent='y_ned_m — 右方 (m)';G.append(b);const seek=(arr,t)=>{let i=arr.findIndex(v=>v[0]>=t);return arr[Math.max(0,i<0?arr.length-1:i)]};let playing=false,last=0,cur=0;const slider=document.getElementById('slider');document.getElementById('duration').textContent=D.duration.toFixed(1)+' s';function stage(t){let cur=D.stages[0][1];for(let s of D.stages)if(t>=s[0])cur=s[1];return cur}function draw(t){T.replaceChildren();F.replaceChildren();L.replaceChildren();let pos=[];D.tracks.forEach((track,i)=>{let recent=track.filter(v=>v[0]>=Math.max(0,t-4)&&v[0]<=t);if(recent.length>1){let pts=recent.map(v=>xy(v[1],v[2]).join(',')).join(' ');T.append(q('polyline',{points:pts,fill:'none',stroke:D.colors[i],'stroke-width':3,'stroke-linecap':'round'}))}let p=seek(track,t);pos.push(p)});let pts=pos.map(p=>xy(p[1],p[2]));F.append(q('polyline',{points:pts.map(v=>v.join(',')).join(' '),fill:'none',stroke:'#64748b','stroke-width':2,'stroke-dasharray':'6 5'}));pts.forEach((v,i)=>{F.append(q('circle',{cx:v[0],cy:v[1],r:8,fill:'#fff',stroke:D.colors[i],'stroke-width':4}));let tx=q('text',{x:v[0],y:v[1]-14,'text-anchor':'middle',fill:D.colors[i],'font-size':12,'font-weight':700});tx.textContent=D.drones[i];L.append(tx)});document.getElementById('time').textContent=t.toFixed(1)+' s';document.getElementById('phase').textContent=stage(t);document.getElementById('positions').innerHTML=pos.map((p,i)=>'<div style="color:'+D.colors[i]+'"><b>'+D.drones[i]+'</b>　x '+p[1].toFixed(2)+' · y '+p[2].toFixed(2)+' · 高 '+p[3].toFixed(2)+' m</div>').join('');slider.value=t}function frame(now){if(playing){if(last)cur=Math.min(D.duration,cur+(now-last)/1000*Number(document.getElementById('speed').value));if(cur>=D.duration){playing=false;document.getElementById('play').textContent='▶ 播放'}draw(cur);last=now;requestAnimationFrame(frame)}}document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').textContent=playing?'❚❚ 暂停':'▶ 播放';last=0;if(playing)requestAnimationFrame(frame)};document.getElementById('reset').onclick=()=>{playing=false;cur=0;draw(cur);document.getElementById('play').textContent='▶ 播放'};slider.max=D.duration;slider.oninput=e=>{cur=Number(e.target.value);draw(cur)};draw(0);</script></html>'''
    out.write_text(template.replace('__DATA__',payload),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',required=True,type=Path)
    ap.add_argument('--output-dir',type=Path)
    args=ap.parse_args(); run=args.run_dir.resolve(); out=(args.output_dir or run/'preview'/'mission').resolve();out.mkdir(parents=True,exist_ok=True)
    data,stages=load_run(run);area=bounds(data,stages[0][0],stages[-1][0])
    render_core(data,stages,area,out/'mission_core_trajectory.svg')
    render_story(data,stages,area,out/'mission_storyboard.svg')
    render_html(data,stages,area,out/'mission_replay.html')
    report={'scope':'Mission core only: placement completion through line formation recovery; landing assistance excluded from these visualizations.','time_range_s':[0,round((stages[-1][0]-stages[0][0])/1e9,3)],'stages':[{'index':i,'t_s':round((t-stages[0][0])/1e9,3),'label':label} for i,(t,label) in enumerate(stages)],'outputs':['mission_core_trajectory.svg','mission_storyboard.svg','mission_replay.html']}
    (out/'README.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__' and '--frames-dir' not in __import__('sys').argv: main()

# NOTE: animation entry point is intentionally placed below the static renderer so
# the same raw records and coordinate conventions drive every preview artifact.
def render_animation_frames(data, stages, area, frames_dir: Path, count: int):
    """Write SVG frames for a compact mission-core replay GIF."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    start, end = stages[0][0], stages[-1][0]
    w, h, plot = 1280, 720, (82, 125, 755, 470)
    duration = (end - start) / 1e9
    for index in range(count):
        t = start + int((end - start) * index / max(1, count - 1))
        elapsed = (t - start) / 1e9
        active = max(i for i, (ts, _) in enumerate(stages) if ts <= t)
        svg = [svg_start(w, h, "Three-drone mission replay"),
               '<text class="title" x="45" y="48">三机任务回放</text>',
               '<text class="sub" x="45" y="74">实际飞行记录 · 一字起飞 → 三角编队 → 前飞 8 m → 恢复一字</text>',
               f'<text x="1195" y="48" text-anchor="end" style="font-size:25px;font-weight:700;fill:#1677ff">{elapsed:04.1f} / {duration:.1f} s</text>',
               f'<rect class="panel" x="{plot[0]}" y="{plot[1]}" width="{plot[2]}" height="{plot[3]}" rx="8"/>']
        ticks(svg, plot, area)
        # Entire core path is a light reference; only the recent tail is saturated.
        for drone, points in data.items():
            color = COLORS[drone]
            core = between(points, start, end)
            svg.append(f'<polyline points="{path(core,plot,area)}" fill="none" stroke="{color}" stroke-width="1.5" opacity="0.18"/>')
            tail = [p for p in core if t - 4_000_000_000 <= p[0] <= t]
            if len(tail) > 1:
                svg.append(f'<polyline points="{path(tail,plot,area)}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
        current = [nearest(data[d], t) for d in data]
        coords = [map_xy(p[1],p[2],plot,area) for p in current]
        svg.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x,y in coords) + '" fill="none" stroke="#59677c" stroke-width="2" stroke-dasharray="7 5"/>')
        for drone, point, (x,y) in zip(data, current, coords):
            color=COLORS[drone]
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="white" stroke="{color}" stroke-width="4"/>')
            svg.append(f'<text x="{x:.1f}" y="{y-16:.1f}" text-anchor="middle" style="font-size:12px;fill:{color};font-weight:700">{esc(drone)}</text>')
        svg += ['<text class="label" x="460" y="630" text-anchor="middle">x_ned_m — 前方 (m)</text>',
                '<text class="label" transform="translate(28 360) rotate(-90)" text-anchor="middle">y_ned_m — 右方 (m)</text>',
                '<rect class="panel" x="875" y="125" width="360" height="470" rx="8"/>',
                '<text class="head" x="905" y="164">当前飞行动作</text>']
        y=204
        for i, (_, label) in enumerate(stages):
            if i == active:
                svg.append(f'<rect x="894" y="{y-21}" width="317" height="32" rx="6" fill="#e3efff"/>')
            mark="●" if i == active else ("✓" if i < active else "○")
            color="#1677ff" if i == active else ("#00a878" if i < active else "#8a98ad")
            svg.append(f'<text x="910" y="{y}" style="font-size:15px;fill:{color};font-weight:700">{mark}</text>')
            svg.append(f'<text x="936" y="{y}" class="label" style="font-size:14px; font-weight:{700 if i==active else 400}">{esc(label)}</text>')
            y += 47
        svg.append(f'<text class="head" x="905" y="{y+14}">实时队形</text>')
        y += 46
        for drone, p in zip(data, current):
            svg.append(f'<text x="910" y="{y}" style="font-size:13px;fill:{COLORS[drone]};font-weight:700">{esc(drone)}</text>')
            svg.append(f'<text class="tiny" x="984" y="{y}">x={p[1]:.2f}  y={p[2]:.2f}  高={p[3]:.2f}m</text>')
            y += 25
        svg += ['<text class="tiny" x="45" y="687">淡色线：完整核心任务航迹；亮色线：最近 4 秒的运动尾迹；虚线：当前三机队形。</text>',
                '<text class="tiny" x="45" y="705">仅回放任务核心 28.5 秒，降落辅助段另保留在原始全时段轨迹中。</text></svg>']
        (frames_dir / f"frame_{index:03d}.svg").write_text("\n".join(svg), encoding="utf-8")


def animation_main():
    ap=argparse.ArgumentParser(description='Render SVG frames for a focused three-drone mission replay GIF.')
    ap.add_argument('--run-dir',required=True,type=Path)
    ap.add_argument('--frames-dir',required=True,type=Path)
    ap.add_argument('--frame-count',type=int,default=144)
    args=ap.parse_args()
    data,stages=load_run(args.run_dir.resolve())
    area=bounds(data,stages[0][0],stages[-1][0])
    render_animation_frames(data,stages,area,args.frames_dir.resolve(),args.frame_count)
    print(f'Wrote {args.frame_count} SVG animation frames to {args.frames_dir.resolve()}')

if __name__=='__main__' and '--frames-dir' in __import__('sys').argv: animation_main()
