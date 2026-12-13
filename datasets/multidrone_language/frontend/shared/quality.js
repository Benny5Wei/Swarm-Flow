import {el,numeric,help} from '/shared/core.js';

export function qualityFacts(data){
  const quality=data.manifest?.quality||{},avoidance=quality.obstacle_avoidance||{},metrics=data.trajectory_metrics||{};
  return [
    ['RGB采样协议',quality.rgb_sampling?.rgb_hz===5?'5 Hz（仿真时间）':'历史协议 / 未声明'],
    ['5 Hz采样完整性',quality.checks?.rgb_5hz_schedule_complete===true?'已验证':quality.checks?.rgb_5hz_schedule_complete===false?'未通过':'未声明'],
    ['任务执行',quality.checks?.execution_completed===true?'已完成':quality.checks?.execution_completed===false?'未完整执行':'缺少证据'],
    ['碰撞事件',avoidance.collision_detected?'已记录碰撞':quality.checks?.obstacle_avoidance_healthy===true?'已记录范围内未报告碰撞':'缺少完整碰撞证据'],
    ['最小机间距离（离散 CSV）',numeric(metrics.min_pair_distance_m)+' m'],
    ['最近观测障碍距离',numeric(avoidance.min_obstacle_distance_m)+' m'],
    ['落地并解除武装',quality.checks?.landed_and_disarmed===true?'已验证':quality.checks?.landed_and_disarmed===false?'未通过':'缺少证据'],
    ['完整原始轨迹时刻',metrics.complete_frames===undefined?'—':String(metrics.complete_frames)],
  ];
}

export function renderQuality(host,data){
  const root=el('section','','qa-summary');root.append(help(el('h3','质量证据摘要'),'机间距离来自完整时间戳的离散 CSV；障碍距离不是机体净距。缺失值不补零，也不代表安全。'));
  const grid=el('div','','qa-facts');for(const [label,value]of qualityFacts(data)){const item=el('div');item.append(el('span',label,'muted'),el('strong',value));grid.append(item);}root.append(grid);
  const quality=data.manifest?.quality||{},wrap=el('div','','table-wrap'),table=el('table'),head=el('thead'),row=el('tr');
  for(const label of ['通道','源帧数','编码帧数','仿真采样 FPS','最大源间隔 / s'])row.append(el('th',label));head.append(row);const body=el('tbody');
  for(const [name,stream]of Object.entries(quality.streams||{})){const row=el('tr');for(const value of [name,stream.frames??'—',quality.encoded?.[name]?.frames??'—',numeric(stream.source_simulation_fps),numeric(stream.max_source_gap_s,4)])row.append(el('td',value));body.append(row);}
  if(!body.children.length){const row=el('tr'),cell=el('td','没有通道采样证据');cell.colSpan=5;row.append(cell);body.append(row);}table.append(head,body);wrap.append(table);root.append(wrap);host.append(root);
}
