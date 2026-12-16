/* Top-down spatial geometry canvas renderer (modeled after EVA Studio layout-view.js). */
window.SwarmCanvas = (function () {
  function drawGrid(ctx, w, h) {
    ctx.fillStyle = "#f8f7f2";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#eceae2";
    ctx.lineWidth = 1;
    const step = Math.max(24, Math.round(w / 14));
    for (let x = step; x < w; x += step) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const len = 8;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width || 2;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - len * Math.cos(ang - 0.42), y2 - len * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - len * Math.cos(ang + 0.42), y2 - len * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawRedSedan(canvas, task, compact) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    drawGrid(ctx, w, h);

    // Coordinate transform: car-local (front=+X right, right=+Y down)
    // Fit front in [-9.5, +9.5] and right in [-10.8, +7.2] strictly inside bounds
    const padX = compact ? 16 : 24;
    const padTop = compact ? 16 : 26;
    const padBottom = compact ? 26 : 34;
    const scale = Math.min((w - 2 * padX) / 19.0, (h - padTop - padBottom) / 18.0);
    const cx = w * 0.5;
    const cy = padTop + 10.8 * scale;
    const toPx = (front, right) => [cx + front * scale, cy + right * scale];

    // Workspace clearance ring (r = 6.2 m)
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#c9c6bc";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, 6.2 * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Car forward axis arrow
    drawArrow(ctx, cx, cy, cx + 3.4 * scale, cy, "#b4493c", 1.8);

    // Car body (4.6m x 1.9m) centered at pivot
    const carLen = 4.6 * scale, carWid = 1.9 * scale;
    ctx.save();
    ctx.fillStyle = "#b4493c";
    ctx.strokeStyle = "#7d2c23";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.roundRect(cx - carLen / 2, cy - carWid / 2, carLen, carWid, 6);
    ctx.fill();
    ctx.stroke();
    // Windshield / hood hint on +front side
    ctx.fillStyle = "#f9e8e5";
    ctx.fillRect(cx + carLen * 0.1, cy - carWid * 0.34, carLen * 0.16, carWid * 0.68);
    ctx.restore();

    // Car anchor samples
    const anchors = (task.car && task.car.anchor_samples_car_m) || [[0, 0, 0.85]];
    anchors.forEach((a) => {
      const [ax, ay] = toPx(a[0], a[1]);
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#181715";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(ax, ay, 2.8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    });

    const agents = task.agents || {};
    const styles = {
      Drone1: { color: "#3e63a8", label: "Drone1 (车头 FRONT)" },
      Drone2: { color: "#5f7a45", label: "Drone2 (车尾 REAR)" },
    };

    ["Drone1", "Drone2"].forEach((name) => {
      const ag = agents[name];
      if (!ag) return;
      const st = ag.start.car_m;
      const gl = ag.goal.car_m;
      const [sx, sy] = toPx(st[0], st[1]);
      const [gx, gy] = toPx(gl[0], gl[1]);
      const sign = name === "Drone1" ? 1 : -1;
      const [mx, my] = toPx(sign * 6.8, -5.2);
      const col = styles[name].color;

      // Polar-arc trajectory curve
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(mx, my, gx, gy);
      ctx.stroke();
      ctx.restore();

      // Start marker
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(sx, sy, compact ? 4.5 : 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      // Goal marker + inward facing arrow toward car center
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(gx, gy, compact ? 5.5 : 6.5, 0, Math.PI * 2); ctx.fill();
      const ang = Math.atan2(cy - gy, cx - gx);
      drawArrow(ctx, gx, gy, gx + Math.cos(ang) * 24, gy + Math.sin(ang) * 24, col, 2.2);

      if (!compact) {
        ctx.save();
        ctx.textAlign = sign > 0 ? "left" : "right";
        const gOff = sign > 0 ? 12 : -12;
        const sOff = sign > 0 ? 10 : -10;
        ctx.fillStyle = "#181715";
        ctx.font = "600 12px ui-monospace, monospace";
        ctx.fillText(styles[name].label, gx + gOff, gy - 8);
        ctx.fillStyle = "#807d75";
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(`goal (${gl[0]}, ${gl[1]}, ${gl[2]})`, gx + gOff, gy + 10);
        ctx.fillText(`start (${st[0]}, ${st[1]}, ${st[2]})`, sx + sOff, sy + 4);
        ctx.restore();
      }
    });

    // Legend / axes footer
    ctx.fillStyle = "#4a4842";
    ctx.font = (compact ? "10px" : "11px") + " ui-monospace, monospace";
    const yaw = task.car ? task.car.yaw_deg.toFixed(2) : "27.00";
    ctx.fillText(`Car frame: +X 车头 → · +Y 右侧 ↓ · yaw=${yaw}°`, 10, h - 10);
  }

  function drawFormation(canvas, task, compact) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    drawGrid(ctx, w, h);
    const cols = { Drone1: "#3e63a8", Drone2: "#5f7a45", Drone3: "#d2785a" };
    const names = ["Drone1", "Drone2", "Drone3"];

    if (task.formations && task.formations.line_air && task.formations.triangle) {
      // Exact top-down XY corridor diagram: +X forward (right), +Y east (down)
      // Data spans x in [-0.8, 12.2], y in [-4.0, 4.0]
      const padX = compact ? 22 : 34;
      const padTop = compact ? 24 : 36;
      const padBottom = compact ? 26 : 36;
      const scale = Math.min((w - 2 * padX) / 13.0, (h - padTop - padBottom) / 8.0);
      const ox = padX + 0.8 * scale;
      const oy = padTop + 4.0 * scale;
      const toPx = (fwd, right) => [ox + fwd * scale, oy + right * scale];

      const seq = [
        { key: "line_air", label: "01 一字起飞 (x=0, 8m)" },
        { key: "triangle", label: "02 三角编队 (+3m)" },
        { key: "triangle_forward", label: "03 三角前飞 (+8m)" },
        { key: "landed_line", label: "04 回一字落地 (x=8)" },
      ].filter((s) => task.formations[s.key]);

      // Connect each drone's path across phases
      names.forEach((n) => {
        ctx.save();
        ctx.strokeStyle = cols[n];
        ctx.lineWidth = compact ? 1.5 : 2.0;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        seq.forEach((st, idx) => {
          const loc = task.formations[st.key][n].local_m;
          const [px, py] = toPx(loc[0], loc[1]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
      });

      // Draw formation outlines & markers per station
      seq.forEach((st, idx) => {
        const pts = names.map((n) => toPx(task.formations[st.key][n].local_m[0], task.formations[st.key][n].local_m[1]));
        ctx.save();
        ctx.strokeStyle = idx === 1 || idx === 2 ? "#b8923f" : "#a5a299";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
        ctx.lineTo(pts[2][0], pts[2][1]);
        if (idx === 1 || idx === 2) ctx.closePath();
        ctx.stroke();
        ctx.restore();

        pts.forEach((p, di) => {
          ctx.fillStyle = cols[names[di]];
          ctx.beginPath();
          ctx.arc(p[0], p[1], compact ? 4 : 5.5, 0, Math.PI * 2);
          ctx.fill();
        });

        if (!compact) {
          const cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3;
          const topY = Math.min(pts[0][1], pts[1][1], pts[2][1]);
          const botY = Math.max(pts[0][1], pts[1][1], pts[2][1]);
          ctx.save();
          ctx.fillStyle = "#4a4842";
          ctx.font = "600 11px ui-monospace, monospace";
          ctx.textAlign = "center";
          const labelY = idx % 2 === 0 ? Math.max(18, topY - 12) : Math.min(h - 24, botY + 18);
          ctx.fillText(st.label, Math.max(84, Math.min(w - 84, cx)), labelY);
          ctx.restore();
        }
      });

      // Direction arrow & footer
      drawArrow(ctx, ox + 1.2 * scale, padTop - 10, ox + 10.2 * scale, padTop - 10, "#807d75", 1.4);
      ctx.fillStyle = "#4a4842";
      ctx.font = (compact ? "10px" : "11px") + " ui-monospace, monospace";
      ctx.fillText("Site frame: +X Forward (+8m) → · +Y East (±3m) ↓ · D1(蓝) D2(绿) D3(陶)", 10, h - 10);
      return;
    }

    const pal = ["#3e63a8", "#5f7a45", "#d2785a"];
    const stages = [
      { label: "一字起飞", pts: [[0, -1], [0, 0], [0, 1]] },
      { label: "编队变换", pts: [[0.9, 0], [-0.5, -0.85], [-0.5, 0.85]] },
      { label: "恢复落地", pts: [[0, -1], [0, 0], [0, 1]] },
    ];
    stages.forEach((st, idx) => {
      const bx = w * (0.2 + idx * 0.3);
      const by = h * 0.5;
      const r = Math.min(w, h) * 0.16;
      if (idx < stages.length - 1) {
        drawArrow(ctx, bx + r * 0.9, by, bx + w * 0.3 - r * 0.9, by, "#a5a299", 1.5);
      }
      st.pts.forEach((p, di) => {
        ctx.fillStyle = pal[di];
        ctx.beginPath();
        ctx.arc(bx + p[0] * r, by + p[1] * r, compact ? 4.5 : 6, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.fillStyle = "#4a4842";
      ctx.font = (compact ? "10px" : "11px") + " ui-monospace, monospace";
      ctx.fillText(st.label, bx - 24, h - 14);
    });
  }

  function drawGeneric(canvas, task, compact) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    drawGrid(ctx, w, h);
    const n = Math.min(4, task.drone_count || 3);
    const cols = ["#3e63a8", "#5f7a45", "#d2785a", "#b8923f"];
    const tx = w * 0.72, ty = h * 0.5;
    ctx.strokeStyle = "#d2785a";
    ctx.fillStyle = "#f3e2da";
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.roundRect(tx - 16, ty - 16, 32, 32, 6); ctx.fill(); ctx.stroke();
    for (let i = 0; i < n; i++) {
      const dx = w * 0.25;
      const dy = h * (0.28 + (n === 1 ? 0.22 : (i * 0.44) / (n - 1)));
      drawArrow(ctx, dx + 8, dy, tx - 22, ty, "#c9c6bc", 1.4);
      ctx.fillStyle = cols[i % cols.length];
      ctx.beginPath(); ctx.arc(dx, dy, compact ? 5 : 6.5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = "#4a4842";
    ctx.font = (compact ? "10px" : "11px") + " ui-monospace, monospace";
    ctx.fillText(`${task.scene_id} · ${task.drone_count} drones → target`, 10, h - 10);
  }

  function render(canvas, task, compact) {
    if (!canvas || !task) return;
    if (task.diagram_kind === "red_sedan") {
      drawRedSedan(canvas, task, !!compact);
    } else if (task.diagram_kind === "formation") {
      drawFormation(canvas, task, !!compact);
    } else {
      drawGeneric(canvas, task, !!compact);
    }
  }

  return { render };
})();
