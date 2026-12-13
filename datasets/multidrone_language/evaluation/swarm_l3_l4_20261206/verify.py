"""Recompute CitySample pilot metrics from saved positions, camera checks and events."""
import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODES = ('L3-A', 'L3-B', 'L3-C', 'L4-A', 'L4-B', 'L4-C')


def need(check, reason):
    if not check:
        raise ValueError(reason)


def at(row, name, point, radius):
    return math.dist(row['agents'][name]['local_m'], point) <= radius


def events_of(episode, kind):
    return [e for e in episode['events'] if e['kind'] == kind]


def longest(rows, passes):
    start = None
    best = 0
    for row in rows:
        if passes(row):
            if start is None:
                start = row['t']
            best = max(best, row['t'] - start)
        else:
            start = None
    return best


def load_episode(directory):
    def read(name):
        return json.loads((directory / name).read_text())
    return {'design': read('design.json'), 'events': read('events.json'), 'photos': read('photos.json'),
            'rows': [json.loads(s) for s in (directory / 'trajectory.jsonl').read_text().splitlines()]}


def base_metrics(e):
    rows = e['rows']
    design = e['design']
    names = design['active_names']
    gaps = [b['t']-a['t'] for a,b in itertools.pairwise(rows)]
    need(gaps and min(gaps)>0 and max(gaps)<=.30, 'timestamp coverage')
    need(all(abs((r['timestamp_ns']-rows[0]['timestamp_ns'])/1e9-r['t'])<1e-7 for r in rows), 'time base')
    need(all(set(r['agents'])==set(names) for r in rows), 'incomplete fleet')
    need(all(not a['collision'] for r in rows for a in r['agents'].values()), 'collision')
    minimum = min(math.dist(r['agents'][a]['local_m'],r['agents'][b]['local_m'])
                  for r in rows for a,b in itertools.combinations(names,2))
    speed = max(math.hypot(*a['v_ned_mps']) for r in rows for a in r['agents'].values())
    need(minimum>=2.0 and speed<=3.3,'separation or speed limit')
    need(all(at(rows[0], n, pos, .7) for n,pos in zip(names,design['initial_slots'])), 'start position')
    for key,row in [('start',rows[0]),('finish',rows[-1])]:
        snap=e['photos'][key]
        need(snap['timestamp_ns']==row['timestamp_ns'], 'screenshot timestamp')
        for n in names:
            need(math.dist(snap['positions'][n],row['agents'][n]['world_ned_m'])<1e-5,'screenshot poses')
        need(all(x['timestamp_ns']==snap['timestamp_ns'] for x in snap['cameras'].values()), 'camera sync')
    return {'duration_s':rows[-1]['t'],'samples':len(rows),'min_separation_m':minimum,
            'max_speed_mps':speed,'max_sample_gap_s':max(gaps)}


def dual_views(e):
    d=e['design']
    optical={v['t']:v['observations'] for v in events_of(e,'visual_check')}
    results={}
    end_of_previous=-1
    for name,slots in d['stations'].items():
        rows=[r for r in e['rows'] if r['phase']==name]
        need(rows and rows[0]['t']>end_of_previous, 'view order')
        def valid(row):
            seen=optical.get(row['t'],{})
            return all(at(row,n,p,.6) and row['agents'][n]['speed_mps']<=.33 and
                       seen.get(n,{}).get('hit_count',0)>=d['visible_anchors_min'] and
                       seen[n]['red_fraction']>=d['red_fraction_min'] for n,p in zip(d['active_names'],slots))
        results[name]=longest(rows,valid)
        need(results[name]>=d['dwell_s'], 'incomplete simultaneous '+name)
        end_of_previous=rows[-1]['t']
    need(valid(e['rows'][-1]), 'last pair of views')
    return {'joint_view_s':results}


def patrol(e):
    d=e['design']
    rows=e['rows']
    start=next(r['t'] for r in rows if all(at(r,n,p,d['radius_m']) for n,p in zip(d['active_names'],d['outer'])))
    end=rows[-1]['t']
    max_refresh=0
    visits={}
    for label in ('outer','inner'):
        for n,station in zip(d['active_names'],d[label]):
            visit=[]
            inside=False
            for r in rows:
                if r['t']<start: continue
                now=at(r,n,station,d['radius_m'])
                if now and not inside:
                    visit.append(r['t'])
                inside=now
            need(len(visit)==d['rounds']+int(label=='outer'), 'missing revisits at '+label+n)
            max_refresh=max(max_refresh,max(b-a for a,b in itertools.pairwise([start,*visit,end])))
            visits[label+n]=len(visit)
    need(max_refresh<=d['maximum_gap_s'],'revisit deadline')
    need(all(at(rows[-1],n,p,d['radius_m']) for n,p in zip(d['active_names'],d['outer'])), 'terminal pair')
    return {'cycles':d['rounds'],'max_refresh_s':max_refresh,'visits':visits,'monitoring_start_s':start}


def paths_from_scout(agents, disabled, base, radius):
    nodes={'Base':base,**{n:a['local_m'] for n,a in agents.items() if n!=disabled}}
    reached={'Drone3'}
    queue=['Drone3']
    for n in queue:
        for other,p in nodes.items():
            if other not in reached and math.dist(nodes[n],p)<=radius:
                reached.add(other)
                queue.append(other)
    return 'Base' in reached


def relay(e):
    d=e['design']
    by_time={r['t']:r for r in e['rows']}
    fault=next(iter(events_of(e,'radio_fault')),None)
    packets={}
    acknowledgements={}
    routes={}
    last_hop={}
    longest_hop=0
    previous_time=-1
    for ev in e['events']:
        t=ev['t']
        need(t>=previous_time and t in by_time,'event clock')
        previous_time=t
        kind=ev['kind']
        if kind not in ('sample','hop','ack'):continue
        seq=ev['seq']
        if kind=='sample':
            need(ev['origin']=='Drone3' and seq not in packets,'sample source')
            packets[seq]=ev
            routes[seq]=['Drone3']
            last_hop[seq]=t
            label=ev['station']
            if fault:
                station=d['inspection_gates'][label.removeprefix('fault_')]
            else:
                station=d['gates'][int(label.rsplit('_',1)[1])-1][2]
            need(at(by_time[t],'Drone3',station,1), 'sample outside station')
        elif kind=='hop':
            a,b=ev['src'],ev['dst']
            need(seq in packets and a==routes[seq][-1] and b not in routes[seq] and t>last_hop[seq],
                 'wrong forwarding order')
            if fault and t>=fault['t']:need(fault['disabled'] not in (a,b),'offline relay used')
            loc={'Base':d['base'],**{n:v['local_m'] for n,v in by_time[t]['agents'].items()}}
            distance=math.dist(loc[a],loc[b])
            longest_hop=max(longest_hop,distance)
            need(distance<=d['range_m'],'out-of-range packet')
            routes[seq].append(b)
            last_hop[seq]=t
        else:
            need(seq not in acknowledgements and routes[seq][-1]=='Base' and t==last_hop[seq],'duplicate or premature ACK')
            acknowledgements[seq]=t
    need(packets and set(packets)==set(acknowledgements),'missing ACK')
    need(all(len(route)>=4 for route in routes.values()),'two distinct intermediate relays required')
    normal_lags=[acknowledgements[s]-ev['t'] for s,ev in packets.items() if not ev['station'].startswith('fault_')]
    counts=Counter(ev['station'] for ev in packets.values())
    metrics={'packets':len(packets),'received':len(acknowledgements),'max_ordinary_latency_s':max(normal_lags),
             'max_hop_m':longest_hop}
    if not fault:
        terminal=e['rows'][-1]
        need(all(at(terminal,n,p,.6) and terminal['agents'][n]['speed_mps']<.33
                 for n,p in zip(d['active_names'],d['gates'][-1])), 'final relay slots')
        need(counts=={'gate_1':3,'gate_2':3} and max(normal_lags)<=d['packet_deadline_s'],'ordinary coverage')
        return metrics
    openings=events_of(e,'inspection_window')
    need(len(openings)==d['visits'] and [w['cycle'] for w in openings]==list(range(1,d['visits']+1)),'station cycles')
    for i,w in enumerate(openings):
        expected='near' if i%2==0 else 'far'
        stop=openings[i+1]['t'] if i+1<len(openings) else e['rows'][-1]['t']+1
        normal=[v for v in packets.values() if w['t']<=v['t']<stop and not v['station'].startswith('fault_')]
        need(w['gate']==expected and len(normal)==d['packets_per_visit'] and all(v['station']==expected for v in normal),'wrong inspection window')
    last=e['rows'][-1]
    need(at(last,'Drone3',d['inspection_gates'][openings[-1]['gate']],d['scout_radius_m'])
         and paths_from_scout(last['agents'],fault['disabled'],d['base'],d['range_m']), 'final repaired network')
    buffered=[n for n,v in packets.items() if v['station'].startswith('fault_')]
    need(len(buffered)==d['extra_packets_while_disconnected'],'missing queued samples')
    after=[r for r in e['rows'] if r['t']>=fault['t']]
    connected=lambda r: paths_from_scout(r['agents'],fault['disabled'],d['base'],d['range_m'])
    need(not connected(after[0]),'fault has no effect')
    restored=next(r['t'] for r in after if connected(r))
    gate=d['inspection_gates'][openings[fault['cycle']-1]['gate']]
    need(all(at(r,'Drone3',gate,d['scout_radius_m']) for r in after if r['t']<=restored),'scout left fault station')
    need(all(packets[s]['t']<restored<=acknowledgements[s] and 'Drone4' in routes[s] for s in buffered),'missing backup or false buffering')
    repair=restored-fault['t']
    flush=max(acknowledgements[s] for s in buffered)-fault['t']
    need(repair<=d['repair_deadline_s'] and flush<=d['queue_deadline_s'] and
         max(normal_lags)<=d['normal_deadline_s'],'repair or delivery timed out')
    metrics.update(visits=len(openings),fault_s=fault['t'],fault_node=fault['disabled'],fault_cycle=fault['cycle'],
                   repair_s=repair,queue_flushed_s=flush,buffered=len(buffered))
    return metrics


def handover(e):
    d=e['design']
    post=d['posts']
    open_at,=events_of(e,'coverage_open')
    alarm,=events_of(e,'maintenance_alarm')
    change,=events_of(e,'handover')
    old,new=change['old'],change['new']
    need(old==alarm['withdraw'] and old!=new and open_at['t']<alarm['t']<change['t'],'role and event order')
    idx=d['active_names'].index(old)
    other=d['active_names'][1-idx]
    rows=[r for r in e['rows'] if r['t']>=open_at['t']]
    def cover(r,n,post_idx):return at(r,n,post[post_idx],d['post_radius_m'])
    need(all(cover(r,other,1-idx) and (cover(r,old,idx) or cover(r,new,idx)) for r in rows),'uncovered post')
    both=lambda r:cover(r,new,idx) and cover(r,old,idx)
    overlap=longest([r for r in rows if alarm['t']<=r['t']<=change['t']],both)
    lag=change['t']-alarm['t']
    need(overlap>=d['overlap_min_s'] and lag<=d['relief_deadline_s'],'incomplete handover')
    need(all(cover(r,new,idx) for r in rows if r['t']>=change['t']), 'relief left post')
    def serviced(r):return at(r,old,d['service_slot'],.6) and r['agents'][old]['speed_mps']<=.33
    terminal=[]
    for r in reversed(rows):
        if not serviced(r):break
        terminal.append(r)
    need(terminal and terminal[0]['t']-terminal[-1]['t']>=d['post_handover_hold_s'],'service not completed')
    return {'relieved':old,'relief':new,'two_post_coverage_fraction':1.0,'overlap_s':overlap,'handover_after_alarm_s':lag}


def one_clue_round(e):
    d=e['design']
    start,=events_of(e,'sensors_open')
    reads=events_of(e,'private_read')
    shared=events_of(e,'share')
    decision,=events_of(e,'decision')
    by_time={r['t']:r for r in e['rows']}
    names=d['active_names']
    need(len(reads)==len(shared)==2,'incomplete private evidence')
    bits={}
    tokens={}
    for ev in reads:
        n=ev['recipient']
        need(n not in bits and start['t']<=ev['t']<=start['t']+d['read_window_s'] and
             at(by_time[ev['t']],n,d['sources'][names.index(n)],d['read_radius_m']),'invalid read')
        bits[n]=ev['bit'];tokens[n]=ev['token']
    need(set(bits)==set(names) and len(set(tokens.values()))==2 and all(v in (0,1) for v in bits.values()),'token identity')
    received=set()
    for ev in shared:
        n=ev['sender'];other=ev['receiver']
        need(n!=other and n in names and other in names and ev['token']==tokens[n],'bad exchange payload')
        need(max(r['t'] for r in reads)<ev['t']<=decision['t'],'bad exchange order')
        state=by_time[ev['t']]['agents']
        need(math.dist(state[n]['local_m'],state[other]['local_m'])<=d['exchange_radius_m'],'exchange distance')
        received.add(other)
    branch='west' if bits[names[0]]==bits[names[1]] else 'east'
    need(received==set(names) and set(decision['tokens'])==set(tokens.values()) and decision['branch']==branch,'wrong decision')
    finish=d['branches'][branch]
    def at_goal(r):return all(at(r,n,p,.6) and r['agents'][n]['speed_mps']<=.33 for n,p in zip(names,finish))
    terminal=[]
    for r in reversed(e['rows']):
        if r['t']<decision['t'] or not at_goal(r):break
        terminal.append(r)
    need(terminal and terminal[0]['t']-terminal[-1]['t']>=3,'branch terminal hold')
    return {'bits':[bits[n] for n in names],'branch':branch,'exchange_s':max(r['t'] for r in shared),
            'read_s':min(r['t'] for r in reads),'tokens_exchanged':len(tokens)}


def clue_exchange(e):
    count=e['design'].get('rounds',1)
    if count==1:
        return one_clue_round(e)
    openings=events_of(e,'sensors_open')
    need([r['cycle'] for r in openings]==list(range(1,count+1)),'missing reading round')
    result=[]
    token_ids=set()
    for i,opening in enumerate(openings):
        cycle=i+1
        event_subset=[v for v in e['events'] if v.get('cycle')==cycle]
        # The next approach starts after the previous branch has been verified.
        end=next((r['t'] for r in e['rows'] if r['phase']==f'open_{cycle+1}'),math.inf)
        rows=[r for r in e['rows'] if opening['t']<=r['t']<end]
        item=one_clue_round({'design':e['design'],'rows':rows,'events':event_subset})
        keys={ev['token'] for ev in event_subset if ev['kind']=='private_read'}
        need(len(keys)==2 and not keys.intersection(token_ids),'replayed token')
        token_ids.update(keys)
        result.append(item)
    need(len({r['branch'] for r in result})==2,'both branches must occur in this reference episode')
    return {'rounds':count,'round_results':result,'tokens_exchanged':len(token_ids)}


CHECKS={'L3-A':dual_views,'L3-B':patrol,'L3-C':relay,'L4-A':handover,'L4-B':clue_exchange,'L4-C':relay}


def negative_check(code,e):
    bad=copy.deepcopy(e)
    if code=='L3-A':
        for ev in events_of(bad,'visual_check'):
            if ev['phase']=='front_rear':ev['observations']['Drone2']['hit_count']=0
    elif code=='L3-B':
        for r in bad['rows']:
            if r['phase'] in ('inner_5','outer_5'):r['agents']['Drone1']['local_m']=[-53,0,8]
    elif code in ('L3-C','L4-C'):
        victim=next(ev['seq'] for ev in events_of(bad,'sample')
                    if code=='L3-C' or ev['station'].startswith('fault_'))
        bad['events']=[ev for ev in bad['events'] if not (ev['kind']=='ack' and ev['seq']==victim)]
    elif code=='L4-A':
        t=events_of(bad,'maintenance_alarm')[0]['t']
        n=events_of(bad,'handover')[0]['old']
        next(r for r in bad['rows'] if r['t']==t)['agents'][n]['local_m']=[-22,-6,8]
    elif code=='L4-B':
        ev=events_of(bad,'decision')[0]
        ev['branch']='east' if ev['branch']=='west' else 'west'
    try:
        CHECKS[code](bad)
    except ValueError as exc:
        return str(exc)
    raise ValueError('negative control was accepted')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codes',nargs='*',default=CODES)
    args=parser.parse_args()
    result={}
    for code in args.codes:
        e=load_episode(ROOT/code)
        result[code]={**base_metrics(e),**CHECKS[code](e),'negative_control_rejection':negative_check(code,e)}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
