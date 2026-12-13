"""CitySample motion contract, pre-control measurement and terminal evidence; no flights."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import atomic_pilot as pilot
from airborne_start import verify_atomic_corridors, MeasuredGeometryRejection
from avoidance import AvoidanceError
from console_portal import automation as ac
from landing import SafeLanding
from motion_fixtures import replay_motion
from site_collection import SITE_GATE, site_ref, shape_names
from selection_contract import digest
from site_landmark_live import measure_route, probe, SCHEMA as E_SCHEMA
from site_motion import ROTATION_PROBE, consistent_report, synchronized_commands, tilt_deg
from test_landing import state, grid
from test_site_landmark import sample


def bound(templ, n=3, shape='column', heading=0, **params):
    site=sample();site['heading_degrees']=float(heading);site['sha256']=digest({k:v for k,v in site.items() if k!='sha256'})
    spec=dict(case_id='LOCAL-test',template_id='SFAT-'+templ,parameters=params,scene_id='citysample',
              drone_count=n,formation=shape,heading_degrees=heading,center_world_ned_m=site['center_world_ned_m'],
              site_ref=site_ref(site),size_regime='standard' if n<=6 else 'scale_test')
    return pilot.bind(dict(atomic_spec=spec,safety_confirmed=True),lambda _:site)


def client_for(plan):
    homes=plan['atomic_contract']['site_motion']['fixed_initial_slots']; c=Mock()
    c.simIsPause.return_value=True;c.listVehicles.return_value=list(homes)
    c.getMultirotorState.return_value=state((0,0,0)); plan['live_route_gate']=SITE_GATE
    # Unobstructed point overlap and straight vector probes in the original MotionGuard RPC format.
    row=[1,0,0,0,0,0,0,0,1,0,0,0,0]
    c.client.call.return_value=[row[:]]*(1 if plan['task_id']=='M03' else 2)
    return c,homes


def clear_legs(plan,homes):
    clear=dict(blocking_hit=False,start_penetrating=False);rows={}
    for n,h in homes.items():
        path=[h]+[ph['targets'][n] for ph in plan['phases']]
        rows[n]={
            'actor_world_ned_m':h,'legs':[{'from':a,'to':b,'segments':[[dict(clear),dict(clear)] for _ in range(max(1,math.ceil(math.dist(a,b)/10)))]} for a,b in zip(path,path[1:])]}
    return rows


class MotionTests(unittest.TestCase):
    def test_compiles_site_only_and_rotation_matches_geometry_for_all_fleets(self):
        self.assertFalse(any(r['task_id'] in ('M03','M06') for r in pilot.catalog()['items']))
        for n in range(3,11):
            for shape in shape_names(n):
                for direction,heading,deg in [('left',79,30),('right',-117,90)]:
                    p=bound('M03-'+direction,n,shape,heading,angle_deg=deg); m=p['atomic_contract']['site_motion']
                    self.assertEqual(len(p['phases']),math.ceil(deg/10));self.assertEqual(m['signed_angle_deg'],(-deg if direction=='left' else deg))
                    center=m['center_world_ned_m']; start=m['fixed_initial_slots']; end=p['phases'][-1]['targets']
                    self.assertEqual(set(end),set(start));self.assertLess(math.dist([sum(v)/n for v in zip(*end.values())],center),1e-5)
                    for name,q in end.items():self.assertAlmostEqual(math.dist(start[name],center),math.dist(q,center))
        for templ,pars in [('M06-default',{}),('M03-left',{'angle_deg':20})]:
            p=bound(templ,**pars);spec=dict(p['request']['atomic_spec']);spec.pop('site_ref')
            with self.assertRaises(pilot.InputError):pilot.bind(dict(atomic_spec=spec,safety_confirmed=True))
        for deg in (14,91,True,float('nan')):
            with self.assertRaises(ValueError):bound('M03-left',angle_deg=deg)

    def test_measured_rotation_cannot_be_yaw_only_reversed_shifted_or_relabelled(self):
        for direction in ('left','right'):
            p=bound('M03-'+direction,4,'grid',38,angle_deg=30); m=p['atomic_contract']['site_motion']; starts=m['fixed_initial_slots']; center=m['center_world_ned_m']
            def reverse(pos,phase,u):
                # Reflect each displacement angle around its original slot direction.
                out={}
                for n,x in pos.items():
                    a,b=[starts[n][i]-center[i] for i in (0,1)]; d,e=x[0]-center[0],x[1]-center[1]; t=(a*d+b*e)/(a*a+b*b)
                    out[n]=[center[0]+2*t*a-d,center[1]+2*t*b-e,x[2]]
                return out
            bad=(lambda pos,phase,u:starts,reverse,lambda pos,phase,u:{n:[x+.4*math.sin(math.pi*u),y,z] for n,(x,y,z) in pos.items()},
                 lambda pos,phase,u:dict(zip(pos,reversed(list(pos.values())))))
            for transform in (None,*bad):
                audit,_=replay_motion(p,transform);r=audit.report();self.assertEqual(r['pass'],transform is None,r)
                if transform is None:
                    q=dict(site_motion=r,checks=dict(pilot_task_semantics_verified=True));self.assertTrue(consistent_report(q,p['request']))
                    for edits in (dict(case_id='other'),dict(signed_angle_deg=0),dict(first_stamp_ns=None),dict(terminal_motion={}),dict(samples=2)):
                        self.assertFalse(consistent_report(dict(q,site_motion=dict(r,**edits)),p['request']))

    def test_measured_landing_requires_each_fixed_xy_contact_and_disarm_not_hover(self):
        p=bound('M06-default',4,'diamond');req=p['request'];self.assertIn('safe_landing_verified',ac.required_checks(req));self.assertNotIn('airborne_hold_terminal_verified',ac.required_checks(req))
        audit,landing=replay_motion(p);r=audit.report(landing);self.assertTrue(r['pass'],r);self.assertFalse(audit.report()['pass'])
        q=dict(site_motion=r,checks=dict(pilot_task_semantics_verified=True),final_landing=landing)
        self.assertTrue(consistent_report(q,req));name=next(iter(landing));one=landing[name]
        for changes in (dict(ground_contact_timestamp_ns=None),dict(ground_contact_timestamp_ns=r['last_stamp_ns']+1),dict(disarm_acknowledged=False),
                        dict(body_tilt_deg=6),dict(contact_normal_z=0),dict(speed_mps=.09),dict(post_disarm_stable_s=.4),
                        dict(contact_impact_world_ned_m=one['position']),dict(contact_body_world_ned_m=None),
                        dict(post_disarm_drift_m=.04),dict(position=[one['position'][0]+.2,*one['position'][1:]])):
            land={**landing,name:{**one,**changes}}
            self.assertFalse(audit.report(land)['pass'],changes);self.assertFalse(consistent_report(dict(q,final_landing=land),req),changes)
        for transform in (lambda pos,i,u:audit.motion.starts,lambda pos,i,u:{n:[x+.16*math.sin(math.pi*u),y,z] for n,(x,y,z) in pos.items()}):
            measured,land=replay_motion(p,transform);self.assertFalse(measured.report(land)['pass'])

    def test_uncertain_clocks_or_odometry_are_not_geometry_negatives(self):
        p=bound('M03-left',angle_deg=30);a=pilot.PilotAudit(p);pos=a.motion.starts;v=dict.fromkeys(pos,0.);stamp=1_000_000_000
        ts=dict.fromkeys(pos,stamp);a.observe(stamp,pos,v,0,ts)
        for step,skew,move in [(0,0,0),(60_000_000,0,0),(20_000_000,1_100_000,0),(20_000_000,0,.1)]:
            clocks=dict.fromkeys(pos,stamp+step);clocks['Drone2']+=skew
            with self.assertRaises(RuntimeError):a.observe(stamp+step,{n:[x+move,y,z] for n,(x,y,z) in pos.items()},v,0,clocks)
        with self.assertRaises(RuntimeError):tilt_deg(NS(x_val=0,y_val=0,z_val=0,w_val=0))
        self.assertAlmostEqual(tilt_deg(NS(x_val=0,y_val=0,z_val=1,w_val=0)),0)

    def test_precontrol_fixed_column_rejects_blocked_and_halts_on_unknown(self):
        p=bound('M06-default'); c,homes=client_for(p)
        for label,exc in [('flat',None),('blocked',MeasuredGeometryRejection),('path_blocked',MeasuredGeometryRejection),('miss',RuntimeError),('bad_format',AvoidanceError)]:
            data=grid(center=(0,0),plane=3);data.groundtruth[40]='landing_grid_v1:'+label;c.getLidarData.return_value=data;e={}
            if exc:
                with self.assertRaises(exc):verify_atomic_corridors(c,p,homes,e)
                self.assertEqual(e.get('status')=='geometry_blocked',exc is MeasuredGeometryRejection)
            else:
                verify_atomic_corridors(c,p,homes,e);self.assertTrue(e['pass']);self.assertEqual(set(e['vehicles']),set(homes))
        c.getLidarData.return_value=grid(plane=1.8);e={}
        with self.assertRaises(MeasuredGeometryRejection) as low:verify_atomic_corridors(c,p,homes,e)
        self.assertEqual(low.exception.record['reason'],'low_clearance');self.assertEqual(e['status'],'geometry_blocked')
        c.getLidarData.return_value=grid(plane=3,stamp=2_020_000_000)
        with self.assertRaisesRegex(AvoidanceError,'时间戳'):verify_atomic_corridors(c,p,homes,{})
        p.pop('live_route_gate')
        with self.assertRaises(RuntimeError):verify_atomic_corridors(c,p,homes,{})

    def test_fixed_landing_does_not_substitute_or_reselect_flat_neighbor(self):
        p=bound('M06-default');c,homes=client_for(p);states={n:state((0,0,0)) for n in homes}; g={n:x[2]+3 for n,x in homes.items()}; goals={n:[*x[:2],g[n]] for n,x in homes.items()}
        controller=SafeLanding(fixed_slots=True);c.getLidarData.return_value=grid(plane=3,blocked=[40]);
        with self.assertRaisesRegex(AvoidanceError,'不改降'):controller.begin(c,states,homes,g,g,goals)
        c.getLidarData.return_value=grid(plane=3);controller.begin(c,states,homes,g,g,goals);controller.update(c,states,homes,0)
        c.getLidarData.return_value=grid(plane=3,blocked=[40]);
        with self.assertRaisesRegex(AvoidanceError,'禁止备降'):controller.update(c,states,homes,.3)
        self.assertEqual(controller.replans,0)

    def test_rotation_probe_validates_all_legs_and_does_not_accept_type2_response(self):
        p=bound('M03-right',angle_deg=30);c,homes=client_for(p);clear=dict(blocking_hit=False,start_penetrating=False); measured=clear_legs(p,homes)
        for fault,exc in [('none',None),('short',RuntimeError),('obstacle',MeasuredGeometryRejection)]:
            got=copy.deepcopy(measured);last=got['Drone3']['legs'][-1]
            if fault=='short':last['segments']=[]
            if fault=='obstacle':last['segments'][0][1]={**clear,'start_penetrating':True}
            with patch('site_landmark_live.probe',return_value=got) as called:
                e={}
                if exc:
                    with self.assertRaises(exc):measure_route(c,p,homes,None,Mock(),e)
                    self.assertEqual(e.get('status')=='geometry_blocked',exc is MeasuredGeometryRejection)
                else:measure_route(c,p,homes,None,Mock(),e);self.assertTrue(e['pass'])
                self.assertEqual(called.call_args.args[3],'rotation_route')
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'stream.json'; nonce='a'*32; stream=dict(nonce='current',site_ref=p['request']['atomic_spec']['site_ref'],coordinate_frame={})
            src.write_text(json.dumps(stream));streaming=dict(**stream,request=str(src),streaming_complete=True);cancel=Mock();cancel.is_set.return_value=False
            for schema,mode,ok in [(E_SCHEMA,'rotation_route',False),(ROTATION_PROBE,'route',False),(ROTATION_PROBE,'rotation_route',True)]:
                src.with_name('type2-response.json').write_text(json.dumps(dict(schema=schema,mode=mode,nonce=nonce,stream_nonce='current',measured=True,vehicles=measured)))
                with patch('site_landmark_live.uuid.uuid4',return_value=NS(hex=nonce)):
                    if ok:self.assertEqual(probe(c,p,streaming,'rotation_route',dict.fromkeys(homes,{}),cancel,{}),measured)
                    else:
                        with self.assertRaises(RuntimeError):probe(c,p,streaming,'rotation_route',dict.fromkeys(homes,{}),cancel,{})

    def test_release_binds_site_window_sweeps_and_landing_evidence(self):
        from episode_release import site_motion_reference
        from manual_selection import write_json
        site=sample()
        for template,params in [('M03-left',{'angle_deg':30}),('M06-default',{})]:
            p=bound(template,heading=site['heading_degrees'],**params);req=p['request'];spec=req['atomic_spec'];c,homes=client_for(p)
            self.assertEqual(spec['site_ref'],site_ref(site));audit,land=replay_motion(p);r=audit.report(land)
            q=dict(checks=dict.fromkeys(ac.required_checks(req),True),site_motion=r,final_landing=land)
            window=dict(completed=True,atomic_start_timestamp_ns=r['first_stamp_ns'],atomic_end_timestamp_ns=r['last_stamp_ns'])
            route=dict(case_id=spec['case_id'],site_ref=spec['site_ref'],**{'pass':True})
            with tempfile.TemporaryDirectory() as tmp:
                src=Path(tmp);conf=src/'config';write_json(conf/'site-group.json',site)
                if p['task_id']=='M03':
                    query=dict(mode='rotation_route',nonce='a'*32,stream_nonce='b'*32,vehicles={n:{'goals':[{'p':ph['targets'][n]} for ph in p['phases']]} for n in homes})
                    route.update(schema=ROTATION_PROBE,request=query,observations={**query,'schema':ROTATION_PROBE,'measured':True,'vehicles':clear_legs(p,homes)},paused_starts_world_ned_m=homes)
                else:
                    route.update(schema='site-vertical-columns-v1',vehicles={n:dict(support=[*v[:2],r['support_world_ned_z_m'][n]],label='landing_grid_v1:flat') for n,v in homes.items()})
                    write_json(conf/'landing-adjustments.json',dict(policy='physics_swept_fixed_vertical_slots_v1',stage='landed_and_disarmed',actual_touchdown_world_ned_m={n:v['position'] for n,v in land.items()}))
                write_json(conf/'site-paused-corridor-sweeps.json',route)
                reference=site_motion_reference(src,req,p,q,r,window);self.assertTrue(reference['measured']['pass']);self.assertNotIn('site_motion',req)
                with self.assertRaises(ValueError):site_motion_reference(src,req,p,q,r,dict(window,atomic_end_timestamp_ns=r['last_stamp_ns']+1))
                if p['task_id']=='M03':route['observations']['vehicles']['Drone2']['legs'][-1]['segments'][0][0]['start_penetrating']=True
                else:route['vehicles']['Drone2']['label']='landing_grid_v1:blocked'
                write_json(conf/'site-paused-corridor-sweeps.json',route)
                with self.assertRaises(ValueError):site_motion_reference(src,req,p,q,r,window)

    def test_six_member_expand_uses_one_progress_clock_and_original_qa(self):
        for shape in ('column','lateral_line'):
            p=bound('F01-expand',6,shape,61,spacing_m=4);self.assertEqual(p['atomic_contract']['slot_progress_profile'],'synchronized_smoothstep_v1')
            a=pilot.PilotAudit(p);g=p['phases'][0]['targets'];s=dict(zip(g,a.first));pos=copy.deepcopy(s);vel={n:[0]*3 for n in s};bad=pilot.PilotAudit(p)
            for tick in range(700):
                t=.02*tick; speeds={n:math.hypot(*v) for n,v in vel.items()};stamp=1_000_000_000+tick*20_000_000
                a.observe(stamp,pos,speeds);wrong=copy.deepcopy(pos)
                if tick==130:wrong['Drone2'][0]+=.36  # Out-of-shape sample must not be excused by a later good hold.
                bad.observe(stamp,wrong,speeds);commands,_=synchronized_commands(s,g,t,pos,vel)
                vel={n:[.8*old+.2*cmd for old,cmd in zip(vel[n],v)] for n,v in commands.items()}
                pos={n:[x+.02*v for x,v in zip(xyz,vel[n])] for n,xyz in pos.items()}
            self.assertTrue(a.report()['pass'],a.report());self.assertFalse(bad.report()['pass']);self.assertEqual(p['atomic_contract']['position_tol_m'],.25)

    def test_full_collector_executes_profiles_and_landing_in_isolated_adapter(self):
        from test_airborne_start import CollectorIntegrationTests
        from motion_fixtures import kinetic_client
        for templ,n,params in [('M03-left',3,{'angle_deg':30}),('M06-default',3,{}),('F01-expand',6,{'spacing_m':4})]:
            with self.subTest(templ=templ),tempfile.TemporaryDirectory() as tmp:
                p=bound(templ,n=n,heading=19,**params);p['live_route_gate']=SITE_GATE
                homes={r['vehicle_name']:[r[k] for k in 'xyz'] for r in p['request']['spawn_positions_ned_m']}
                with patch('site_landmark_live.probe',return_value=clear_legs(p,homes)):
                    client,_,q=CollectorIntegrationTests().run_fake(tmp,site_plan=p,client_factory=kinetic_client)
                self.assertTrue(q['pass'],q['error'] or q['checks']);self.assertTrue(consistent_report(q,p['request']))
                self.assertTrue(all(q['checks'][k] for k in ac.required_checks(p['request'])))
                self.assertEqual(set(client.armed),set() if p['task_id']=='M06' else set(homes))
                self.assertTrue((Path(tmp)/'config/site-paused-corridor-sweeps.json').is_file())
