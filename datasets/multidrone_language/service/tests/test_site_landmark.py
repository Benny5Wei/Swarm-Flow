"""Type 02: no server, simulator, AI, production store or batch is started by these tests."""
import copy
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import atomic_pilot as pilot
import site_landmark as lm
import site_landmark_live as live
from airborne_start import MeasuredGeometryRejection, resolve_surfaces
from capture_streaming import region
from console_portal import automation as ac
from planner import InputError
from selection_contract import digest
from site_collection import make_site, site_plan, site_ref, origin_key, SITE_GATE, SITE_COLLECTOR
from test_site_collection import picker
from type2_fixtures import add_body, replay


def sample(spawn_z=3., support_z=6.):
    session={'id':'SEL_0123456789abcdef'}; e=picker(session); add_body(e['landmark'])
    spawn=e['spawn'];spawn['center_world_ned_m'][2]=spawn_z
    for k in ('impact_world_ned_m','trace_start_world_ned_m','trace_end_world_ned_m'):
        spawn['support_hit'][k][2]+=support_z-6.
    return make_site(e,session['id'],e['revision'])


def bound(site,task,shape='column',n=3,side='left',*,legacy_preflight=False,**kwargs):
    params={'target':lm.target_label(site),**({'standoff_m':8} if task=='E01' else {'distance_m':3} if task=='E02' else {}),**kwargs}
    template=f'SFAT-{task}-'+(shape if task=='E01' else 'default' if task=='E02' else side)
    spec=dict(parameters=params,template_id=template,scene_id=site['scene_id'],drone_count=n,formation=shape,
              heading_degrees=site['heading_degrees'],center_world_ned_m=site['center_world_ned_m'],site_ref=site_ref(site))
    spec['case_id']=lm.case_id(origin_key(site),site,n,shape,template,params)
    return pilot.bind({'atomic_spec':spec,'safety_confirmed':True},lambda ref:site,legacy_site_preflight=legacy_preflight)


def measured_hit(ref,point):
    return dict(component_path=ref['component_path'],hit_item=ref['hit_item'],impact_world_ned_m=list(point),
                blocking_hit=True,start_penetrating=False,static=True)


def live_fixture(plan):
    c=plan['atomic_contract']['site_landmark']; hit=c['reference_hit']; site=plan['request']['atomic_spec']
    req={'mode':'route','nonce':'a'*32,'stream_nonce':'b'*32,'vehicles':{}}
    reply={**req,'schema':live.SCHEMA,'measured':True,'observed':measured_hit(hit,hit['impact_world_ned_m']),
           'vehicles':{},'instance_bounds':c.get('instance_bounds')}
    origins={row['vehicle_name']:[row[k] for k in ('x','y','z')] for row in plan['request']['spawn_positions_ned_m']}
    for n,home in origins.items():
        req['vehicles'][n]={}; legs=[];start=home
        for phase in plan['phases']:
            end=phase['targets'][n]; count=max(1,math.ceil(math.dist(start,end)/10))
            legs.append({'from':start,'to':end,'segments':[[dict(blocking_hit=False,start_penetrating=False) for j in range(2)] for _ in range(count)]});start=end
        reply['vehicles'][n]={'actor_world_ned_m':home,'legs':legs}
    return req,reply,origins


class Type2Tests(unittest.TestCase):
    def setUp(self): self.site=sample()

    def test_frozen_plan_is_mixed_but_never_enables_unbound_templates(self):
        p=site_plan(self.site); self.assertEqual(sum(p['type_counts'].values()),len(p['specs'])); self.assertGreater(p['type_counts']['type2'],0)
        self.assertEqual(set(p['eligible']) & set(lm.TASKS),set(lm.TASKS));self.assertEqual(sum(p['theoretical'].values()),218)
        self.assertTrue(all(not i['template_id'].startswith('SFAT-E') for i in pilot.catalog()['items']))
        plan=bound(self.site,'E01','v',5);self.assertEqual((plan['collection_type'],plan['capture_workflow']),('type2','auto_collect'))
        req=plan['request'];self.assertEqual(plan,pilot.bind(req,lambda _:self.site)); self.assertIn('V',req['instruction'])
        for edit in ({'parameters':dict(req['atomic_spec']['parameters'],target='a different surface')},
                     {'case_id':'different'},{'formation':'grid'}):
            with self.assertRaises(ValueError): pilot.bind(dict(req,atomic_spec={**req['atomic_spec'],**edit}),lambda _:self.site)
        spec=dict(req['atomic_spec']);spec.pop('site_ref')
        with self.assertRaises(InputError):pilot.bind({'atomic_spec':spec,'safety_confirmed':True})
        with self.assertRaises(InputError):pilot.bind({**req,'selection_ref':{}},lambda _:self.site)
        with self.assertRaises(InputError):pilot.bind({**req,'collection_type':'type3'},lambda _:self.site)

    def test_case_keys_bind_actual_target_and_numeric_parameters_not_session_or_alias(self):
        s=self.site; ref=lambda site,**kw:bound(site,'E02',**kw)['request']['atomic_spec']['case_id'];key=ref(s)
        other=copy.deepcopy(s);other['id']='SITE_'+'8'*16;other['target']['name_en']='blue sign'
        self.assertEqual(key,ref(other));self.assertNotEqual(key,ref(other,distance_m=4))
        for h in [other['target']['hit_record'],*other['target']['surface_samples']]: h['hit_item']+=1
        self.assertNotEqual(key,ref(other)); self.assertEqual(key,ref(s))
        other=copy.deepcopy(s);other['target']['instance_bounds']['max_world_ned_m'][1]+=.5
        self.assertNotEqual(bound(s,'E03')['request']['atomic_spec']['case_id'],bound(other,'E03')['request']['atomic_spec']['case_id'])

    def test_same_body_new_click_deduplicates_only_e03(self):
        a=self.site; b=copy.deepcopy(a); b['target']['hit_record']['impact_world_ned_m'][0]+=.1
        for task,expected_same in [('E01',False),('E02',False),('E03',True)]:
            items=[bound(v,task)['request']['atomic_spec'] for v in [a,b]]
            self.assertEqual(items[0]['case_id']==items[1]['case_id'],expected_same)

    def test_e03_nearest_flank_approaches_body_if_already_far_to_that_side(self):
        self.site['center_world_ned_m'][0]-=16
        plan=bound(self.site,'E03',side='right'); c=plan['atomic_contract']['site_landmark']; names=plan['atomic_contract']['slot_order']
        distances=[c['side_sign']*(lm.dot(lm.sub(p,c['center']),c['right'])-c['side_edge']) for p in plan['phases'][-1]['targets'].values()]
        self.assertAlmostEqual(min(distances),2.); self.assertTrue(replay(plan)['pass']); self.assertEqual(len(names),3)

    def test_e_routes_are_not_gated_on_extrapolated_spawn_clearance(self):
        for task in ('E01','E02'):
            with self.subTest(task=task):
                site=copy.deepcopy(self.site)
                plan=bound(site,task); end=plan['phases'][-1]['targets']
                low={n:p[2]+1.7 for n,p in end.items()}
                site['support_hit']['impact_world_ned_m'][2]=low['Drone1']
                self.assertEqual(bound(site,task)['phases'],plan['phases'])
                if task=='E01':
                    self.assertEqual(resolve_surfaces(plan,low)['phases'],plan['phases'])
                    # No retroactive change to the archived v1 plan.
                    del plan['atomic_contract']['site_landmark']['clearance_policy']
                else:
                    with self.assertRaisesRegex(InputError,'支撑面'):bound(site,task,legacy_preflight=True)
                with self.assertRaises(MeasuredGeometryRejection) as ctx: resolve_surfaces(plan,low)
                self.assertEqual(ctx.exception.record['reason'],'goal_below_measured_support_clearance')

    def test_short_member_to_click_distance_is_recorded_not_a_contact(self):
        plan=bound(self.site,'E01','column',6)
        report=replay(plan)
        self.assertLess(report['minimum_member_to_anchor_m'],1.)
        self.assertTrue(report['pass'],report)
        self.assertAlmostEqual(report['last_measured_distance_m'],8.)
        self.assertFalse(replay(plan,stop=False)['pass'])
        del plan['atomic_contract']['site_landmark']['clearance_policy']
        self.assertIn('selected_surface_clearance',replay(plan)['errors'])

    def test_e_low_flight_contact_is_fatal_without_a_ground_plane(self):
        from runtime import fatal_flight_contact
        plan=bound(self.site,'E01'); e01=lm.e01_contact_policy(plan)
        self.assertTrue(e01); self.assertFalse(lm.e01_contact_policy(bound(self.site,'E02')))
        for z in (1.,5.8,6.1):  # above, near and below the extrapolated spawn floor
            self.assertTrue(fatal_flight_contact(True,20,10,z,None,airborne_contact=True))
            self.assertFalse(fatal_flight_contact(False,20,10,z,None,airborne_contact=True))
        self.assertFalse(fatal_flight_contact(True,20,10,5.8,6.,airborne_contact=False))

    def test_synthetic_e01_floor_collision_fails_collector_after_valid_birth(self):
        from test_airborne_start import CollectorIntegrationTests
        from motion_fixtures import kinetic_client
        # The fixture has an actual collision plane 2.6 m below the first spawn.
        # Its geometry and view probes are synthetic, not production flight evidence.
        site=self.site
        site['target']['hit_record']['impact_world_ned_m'][2]+=4
        plan=bound(site,'E01');plan['live_route_gate']=SITE_GATE
        def synthetic_controller(manager,avoidance,client,rig):
            avoidance.navigator=None
            avoidance.apply.side_effect=lambda c,states,pos,ground,commands,**kw:(commands,{})
        with tempfile.TemporaryDirectory() as tmp:
            c,collector,q=CollectorIntegrationTests().run_fake(tmp,site_plan=plan,client_factory=kinetic_client,
                                                               configure_fixture=synthetic_controller)
        self.assertIn('fixture_floor',q['error'] or '')
        self.assertFalse(q['pass']); self.assertFalse(q['checks']['execution_completed'])
        event=next(e for e in collector.events if e['name']=='airborne_collision')
        self.assertTrue(c.simIsPause())
        self.assertEqual(event['object_name'],'fixture_floor')
        self.assertLessEqual(abs(event['impact_world_ned_m'][2]-event['position_world_ned_m'][2]),.5)

    def test_missing_bounds_only_removes_pass_by_missing_optical_survey_does_not_gate(self):
        s=self.site; del s['target']['instance_bounds'];p=site_plan(s)
        self.assertNotIn('E03',p['eligible']);self.assertIn('E02',p['eligible']);self.assertIn('E01',p['eligible'])
        self.assertTrue(all('碰撞体边界' in v['reason'] for v in p['skipped'] if v['task_id']=='E03'))
        s['target']['surface_samples'][0]['hit_item']+=1;p=site_plan(s)
        self.assertTrue({'E01','E02'} <= p['eligible'].keys());self.assertTrue(p['specs'])

    def test_distance_is_3d_away_is_not_body_backward(self):
        s=self.site;s['center_world_ned_m'][2]-=5;s['heading_degrees']=-20.
        anchor=s['target']['hit_record']['impact_world_ned_m'];center=s['center_world_ned_m']
        for task in ('E01','E02'):
            plan=bound(s,task);end=lm.centroid(plan['phases'][-1]['targets'].values())
            radial=lm.sub(anchor,center);self.assertAlmostEqual(math.dist(end,anchor),8 if task=='E01' else math.hypot(*radial)+3)
            expected_sign=1 if task=='E01' else -1;self.assertTrue(all((b-a)*d*expected_sign>0 for a,b,d in zip(center,end,radial)))
            self.assertTrue(replay(plan)['pass']);self.assertFalse(replay(plan,stop=False)['pass'])
        s['center_world_ned_m']=list(anchor)
        with self.assertRaises(ValueError):bound(s,'E02')
        s['center_world_ned_m'][1]-=7
        with self.assertRaisesRegex(ValueError,'距离带'):bound(s,'E01')

    def test_sides_relative_to_rotated_heading_and_each_member_crosses(self):
        for side in ('left','right'):
            plan=bound(self.site,'E03',shape='lateral_line',side=side); c=plan['atomic_contract']['site_landmark'];self.assertEqual(len(plan['phases']),2)
            pos=plan['phases'][-1]['targets']; self.assertGreater(abs(c['right'][0]),.9) # east-facing group: side mostly world X.
            self.assertTrue(all(c['side_sign']*(lm.dot(lm.sub(p,c['center']),c['right'])-c['side_edge'])>=1.99 for p in pos.values()))
            report=replay(plan);self.assertTrue(report['pass'],report);self.assertEqual(report['passed_members'],sorted(pos))
            def one_wrong(phase,t,n,p):return [x-18*c['side_sign']*r*(1 if phase else t) for x,r in zip(p,c['right'])] if n=='Drone1' else p
            report=replay(plan,one_wrong);self.assertFalse(report['pass']);self.assertIn('wrong_side',report['errors'])
            def never_crosses(phase,t,n,p):return [x-8*t*f for x,f in zip(p,c['forward'])] if phase==1 and n=='Drone2' else p
            report=replay(plan,never_crosses);self.assertFalse(report['pass']);self.assertNotIn('Drone2',report['passed_members'])
        self.site['heading_degrees']=-95.
        self.assertFalse(replay(bound(self.site,'E03'))['pass'])

    def test_e03_adjusts_before_both_sides_without_changing_spawn_or_shape(self):
        for z,ground,expected_z in [(-1.,6.,2.25),(7.,11.,3.75),(3.,6.,3.)]:
            site=sample(z,ground); original=copy.deepcopy(site)
            for side in ('left','right'):
                with self.subTest(z=z,side=side):
                    plan=bound(site,'E03',shape='v',n=5,side=side); c=plan['atomic_contract']['site_landmark']
                    self.assertEqual(len(plan['phases']),2)  # Same limit as the native route probe.
                    align,passed=[p['targets'] for p in plan['phases']]
                    self.assertEqual('height_alignment' in c,z!=expected_z)
                    for row in plan['request']['spawn_positions_ned_m']:
                        n=row['vehicle_name']; start=[row[k] for k in ('x','y','z')]
                        self.assertEqual(start[2],z);self.assertEqual(align[n][2],expected_z);self.assertEqual(passed[n][2],expected_z)
                        self.assertAlmostEqual(lm.dot(lm.sub(align[n],start),c['forward']),0.)
                        self.assertLess(lm.dot(lm.sub(align[n],c['center']),c['forward']),c['near'])
                    self.assertTrue(replay(plan)['pass']);self.assertEqual(site,original)

    def test_e03_can_align_purely_vertically_and_never_adds_an_empty_leg(self):
        for site in (sample(-1.,6.),sample()):
            # Put the spawn exactly in the right-hand lane (no lateral motion required).
            before=bound(site,'E03',side='right'); c=before['atomic_contract']['site_landmark']
            p=before['phases'][0]['targets']['Drone1']; row=before['request']['spawn_positions_ned_m'][0]
            for i,k in enumerate(('x','y')):
                site['center_world_ned_m'][i]+=p[i]-row[k]
            plan=bound(site,'E03',side='right')
            if site['center_world_ned_m'][2]<0:
                self.assertEqual(len(plan['phases']),2)
                start=plan['request']['spawn_positions_ned_m'][0]; first=plan['phases'][0]['targets']['Drone1']
                self.assertLess(math.dist(first[:2],[start['x'],start['y']]),1e-8);self.assertGreater(first[2],start['z'])
            else:self.assertEqual(len(plan['phases']),1)
            self.assertTrue(replay(plan)['pass'])

    def test_e03_plans_with_bounds_instead_of_spawn_support_height(self):
        self.assertTrue(replay(bound(sample(-3.,3.),'E03'))['pass'])
        with self.assertRaisesRegex(InputError,'支撑面净空'):
            bound(sample(-3.,3.),'E03',legacy_preflight=True)
        b={'min_world_ned_m':[0,0,2],'max_world_ned_m':[1,1,4]}
        self.assertAlmostEqual(lm.pass_height_shift([[0,0,0]],b,4.2,2.),2.1)  # Thin feasible band.
        with self.assertRaisesRegex(InputError,'通过高度'):
            lm.pass_height_shift([[0,0,0],[0,2,3]],b,10.,2.)  # No rigid translation fits both slots.
        site=sample(-1.,6.);site['heading_degrees']=-95.
        self.assertTrue(bound(site,'E03')['phases'])
        site=sample(-1.,6.)
        site['center_world_ned_m'][1]-=90.
        self.assertTrue(bound(site,'E03')['phases'])
        with self.assertRaisesRegex(InputError,'100 m'):bound(site,'E03',legacy_preflight=True)

    def test_e03_rejects_one_member_skipping_the_height_change(self):
        for spawn_z,ground in ((-1.,6.),(7.,11.)):
            plan=bound(sample(spawn_z,ground),'E03')
            result=replay(plan,lambda phase,t,n,p:[*p[:2],spawn_z] if n=='Drone2' else p)
            self.assertFalse(result['pass']);self.assertIn('above_or_below_landmark',result['errors'])

    def test_e03_boundary_crossing_height_is_checked_between_samples(self):
        site=sample(-1.,6.);b=site['target']['instance_bounds']
        for key,dz in [('min_world_ned_m',-.005),('max_world_ned_m',.005)]:b[key][2]=3.+dz
        plan=bound(site,'E03');c=plan['atomic_contract']['site_landmark']
        def drift(phase,t,n,p):
            ahead=lm.dot(lm.sub(p,c['center']),c['forward'])
            if phase==1 and n=='Drone1' and 0<c['near']-ahead<.15:return [*p[:2],p[2]-.16]
            return p  # Every sampled point *inside* the slab is at the correct height.
        result=replay(plan,drift);self.assertFalse(result['pass']);self.assertIn('above_or_below_landmark',result['errors'])

    def test_archived_e03_preflight_checks_both_legs(self):
        plan=bound(sample(-1.,6.),'E03');q,r,starts=live_fixture(plan)
        goals={n:{'goals':[{'p':ph['targets'][n]} for ph in plan['phases']]} for n in starts}
        self.assertIsNone(live.check_swept_legs(goals,r['vehicles'],starts,plan['phases']))
        who='Drone2';leg=r['vehicles'][who]['legs'][0]
        leg['segments'][0][1]=measured_hit(plan['atomic_contract']['site_landmark']['reference_hit'],leg['to'])
        self.assertEqual(live.check_swept_legs(goals,r['vehicles'],starts,plan['phases']),who)
        r['vehicles'][who]['legs'].pop(0)
        with self.assertRaisesRegex(RuntimeError,'航段缺失'):live.check_swept_legs(goals,r['vehicles'],starts,plan['phases'])
        with self.assertRaises(MeasuredGeometryRejection):resolve_surfaces(plan,{n:plan['phases'][0]['targets'][n][2]+1.99 for n in starts})

    def test_long_route_is_not_clipped_by_the_old_preflight_range(self):
        plan=bound(self.site,'E01'); self.assertGreater(math.dist(plan['phases'][0]['targets']['Drone1'],pilot.PilotAudit(plan).first[0]),12.)
        s=self.site;s['center_world_ned_m'][1]-=120.
        extended=bound(s,'E01')
        self.assertGreater(math.dist(extended['phases'][0]['targets']['Drone1'],pilot.PilotAudit(extended).first[0]),100.)
        with self.assertRaisesRegex(ValueError,'100 m'):bound(s,'E01',legacy_preflight=True)
        self.assertLessEqual(math.dist(plan['atomic_contract']['site_landmark']['reference_hit']['impact_world_ned_m'],region(plan)['center_world_ned_m']),region(plan)['radius_m'])

    def test_audit_rejects_reversal_wrong_distance_and_missing_time_evidence(self):
        plan=bound(self.site,'E02'); audit=pilot.PilotAudit(plan);names=plan['atomic_contract']['slot_order']
        with self.assertRaisesRegex(RuntimeError,'同步'):audit.observe(1000,dict(zip(names,audit.first)),dict.fromkeys(names,0.))
        end=plan['phases'][0]['targets']; origin=dict(zip(names,audit.first));vec=lm.sub(end[names[0]],audit.first[0])
        def reversal(phase,t,n,p):return [v+shift*(-.6*math.sin(math.pi*t*2)) for v,shift in zip(p,vec)]
        self.assertFalse(replay(plan,reversal)['pass']);self.assertFalse(replay(plan,lambda phase,t,n,p:origin[n])['pass'])

    def test_native_identity_bounds_and_nonce_are_required(self):
        plan=bound(self.site,'E03'); q,r,_=live_fixture(plan);c=plan['atomic_contract']['site_landmark'];live.check_probe(r,q,c)
        for k,v in [('nonce','old'),('measured',False),('vehicles',{}),('observed',{**r['observed'],'hit_item':77}),
                    ('observed',{**r['observed'],'static':False}),('instance_bounds',{**r['instance_bounds'],'max_world_ned_m':[50.,90.,20.]})]:
            with self.subTest(field=k),self.assertRaises((ValueError,RuntimeError)):live.check_probe({**r,k:v},q,c)

    def test_all_route_segments_native_probe_roundtrip_and_fail_closed(self):
        plan=bound(self.site,'E03');plan['live_route_gate']=SITE_GATE;q,reply,origins=live_fixture(plan)
        xyz=SimpleNamespace(x_val=0,y_val=0,z_val=0); client=Mock();client.simIsPause.return_value=True;client.listVehicles.return_value=list(origins)
        client.getMultirotorState.return_value.kinematics_estimated.position=xyz
        spawn=np.zeros((1,13));spawn[0,0]=1;ref=plan['request']['atomic_spec']['site_ref']
        for mode,exc in [('positive',None),('blocked',MeasuredGeometryRejection),('partial',RuntimeError),('changed',RuntimeError)]:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d,patch('motion_guard.MotionGuard.read',return_value=spawn):
                sf=Path(d)/'stream.json'; stream={'site_ref':ref,'nonce':'b'*32,'coordinate_frame':self.site['coordinate_frame']};sf.write_text(json.dumps(stream))
                state={**stream,'request':str(sf),'streaming_complete':True};ev={'pass':False}
                def native(path,msg):
                    out=copy.deepcopy(reply); out['nonce']=msg['nonce'];leg=out['vehicles']['Drone3']['legs'][-1]
                    if mode=='blocked':leg['segments'][-1][1]=out['observed']
                    if mode=='partial':leg['segments'].pop()
                    if mode=='changed':out['observed']['hit_item']+=1
                    path.with_name('type2-response.json').write_text(json.dumps(out))
                with patch('manual_selection.write_json',native):
                    if exc:
                        with self.assertRaises(exc):live.measure_route(client,plan,origins,state,threading.Event(),ev)
                        self.assertFalse(ev['pass']);self.assertEqual(ev.get('status')=='geometry_blocked',mode=='blocked')
                    else:
                        live.measure_route(client,plan,origins,state,threading.Event(),ev);self.assertTrue(ev['target_verified'] and ev['pass'])
                        self.assertGreater(len(ev['observations']['vehicles']['Drone1']['legs'][-1]['segments']),1)

    def test_views_require_one_real_onboard_view_not_all_and_no_fake_misses(self):
        plan=bound(self.site,'E01'); c=plan['atomic_contract']['site_landmark']; ref=c['reference_hit']; pts=c['surface_points']
        camera=self.site['center_world_ned_m']; yaw=math.pi/2
        cam=dict(body=camera,position=camera,quaternion=[0.,0.,math.sin(yaw/2),math.cos(yaw/2)],fov=90.,width=960,height=540)
        rays=[{'p':p,'hits':[measured_hit(ref,p),measured_hit(ref,p)]} for p in pts]; row=dict(actor_world_ned_m=camera,camera=camera,rays=rays)
        cams={'Drone1':cam,'Drone2':{**cam,'quaternion':[0,0,-math.sin(yaw/2),math.cos(yaw/2)]}}; obs=dict.fromkeys(cams,row)
        vis=live.assess_views(c,cams,obs);self.assertTrue(vis['Drone1']['pass']);self.assertFalse(vis['Drone2']['pass'])
        for ray in rays:ray['hits'][0]['hit_item']+=1
        unclear=live.assess_views(c,cams,obs);self.assertEqual(unclear['Drone1']['status'],'inconclusive')
        for ray in rays:
            ray['hits']=[dict(blocking_hit=False,start_penetrating=False) for _ in range(2)]
        self.assertEqual(live.assess_views(c,cams,obs)['Drone1']['status'],'inconclusive')
        for ray in rays:
            obstructed=[(a+b)/2 for a,b in zip(camera,ray['p'])]
            ray['hits']=[{**measured_hit(ref,obstructed),'hit_item':99} for _ in range(2)]
        self.assertEqual(live.assess_views(c,cams,obs)['Drone1']['status'],'not_visible')
        rays[0]['hits'][0]={}
        with self.assertRaisesRegex(RuntimeError,'响应'): live.assess_views(c,cams,obs)
        with self.assertRaises(RuntimeError):live.assess_views(c,cams,{'overview':row})

    def test_runner_needs_specific_positive_and_consistent_negative_evidence(self):
        plan=bound(self.site,'E01');req=plan['request'];spec=req['atomic_spec'];checks=dict.fromkeys(ac.required_checks(req),True)
        summary={'task_id':'E01','case_id':spec['case_id'],'measured_all_views':True,'views_conclusive':True,'visible_members':['Drone1'],'trajectory':replay(plan)}
        q={'pass':True,'collector_version':lm.NO_PREFLIGHT_COLLECTOR-1,'checks':checks,'site_precontrol_status':'passed','site_type2':summary}
        e={'status':'pending_review','path':'/isolated','quality':q};self.assertTrue(ac.consistent_landmark_report(q,req))
        for k,v in [('visible_members',['overview']),('case_id','other'),('trajectory',{**summary['trajectory'],'last_measured_distance_m':12.})]:
            with self.subTest(field=k),patch.dict(q,site_type2={**summary,k:v}):self.assertFalse(ac.consistent_landmark_report(q,req))
        with patch.dict(q,{'pass':False,'checks':{**checks,'rgb_5hz_timestamps_valid':False}}):
            self.assertFalse(ac.checked_qa_failure(e,req,True)[0])
        q['pass']=False;q['error']='MeasuredGeometryRejection: isolated';q['site_geometry_rejection']={'stage':'initial_visibility','reason':'target_not_in_initial_views','vehicle':'fleet'}
        q['checks']=dict.fromkeys(checks,False);q['checks'].update(site_precontrol_corridor_verified=True,site_landmark_identity_verified=True)
        q['site_type2']={**summary,'visible_members':[],'trajectory':{'task_id':'E01','pass':False,'samples':0}}
        self.assertTrue(ac.checked_qa_failure(e,req,True)[0]);q['site_type2']['measured_all_views']=False
        self.assertFalse(ac.checked_qa_failure(e,req,True)[0]);q['error']='timed out'
        self.assertFalse(ac.checked_qa_failure(e,req,True)[0])

    def test_release_keeps_selected_instance_as_teacher_reference_not_a_policy_input(self):
        self._check_release(self.site)

    def test_adjusted_release_binds_both_sweeps_and_pass_height(self):
        self._check_release(sample(-1.,6.))

    def _check_release(self,site):
        from episode_release import site_landmark_reference
        from manual_selection import write_json
        plan=bound(site,'E03',legacy_preflight=True);req=plan['request'];spec=req['atomic_spec'];audit=replay(plan)
        checks=dict.fromkeys(ac.required_checks(req),True);qa={'checks':checks,'site_type2':{'case_id':spec['case_id'],
            'task_id':'E03','measured_all_views':True,'views_conclusive':True,'trajectory':audit,'visible_members':['Drone2']}}
        q,reply,origins=live_fixture(plan)
        meta={'case_id':spec['case_id'],'site_ref':spec['site_ref'],'pass':True,'target_verified':True}
        q['vehicles']={n:{'goals':[{'p':ph['targets'][n]} for ph in plan['phases']]} for n in origins}
        tick=1_000_000_000; c=plan['atomic_contract']['site_landmark'];names=list(origins)
        client=Mock();client.simGetCameraInfo.return_value.fov=90.;zero=SimpleNamespace(x_val=0.,y_val=0.,z_val=0.)
        with tempfile.TemporaryDirectory() as d:
            source=Path(d); config=source/'config';write_json(config/'site-group.json',site)
            route_file=config/'site-paused-corridor-sweeps.json'
            route={**meta,'request':q,'observations':reply,'paused_starts_world_ned_m':origins};write_json(route_file,route)
            write_json(config/'atomic-window.json',{'atomic_start_timestamp_ns':tick})
            # Only Drone2 faces the surface. Produce real encoded fixture frames with the production gate.
            images=[SimpleNamespace(width=640,height=360,time_stamp=tick,image_data_uint8=bytes(640*360*3),camera_position=zero,
                    camera_orientation=SimpleNamespace(x_val=0.,y_val=0.,w_val=2**-.5,z_val=2**-.5*(1 if n=='Drone2' else -1))) for n in names]
            def observe(client,plan,stream,mode,vehicles,cancel,evidence):
                rows={n:{'actor_world_ned_m':origins[n],'camera':v['camera'],'rays':[{'p':p,'hits':[measured_hit(c['reference_hit'],p) for _ in range(2)]}
                      for p in c['surface_points']]} for n,v in vehicles.items()}
                query={**q,'vehicles':vehicles,'mode':mode};actual={**reply,'vehicles':rows,'mode':mode}
                evidence.update(request=query,observations=actual,target_verified=True);return rows
            v={**meta,'pass':False}; sample={n:{'position_world_ned_m':o} for n,o in origins.items()}
            with patch.object(live,'probe',observe):live.measure_views(client,plan,origins,{},threading.Event(),
                  [('batch',[(n,'0') for n in names],images,0,0)],sample,tick,config,v)
            write_json(config/'site-type2-initial-views.json',v)
            qa['site_type2']['visibility_policy']=v['visibility_policy']
            teacher=site_landmark_reference(source,req,plan,qa,audit)
            self.assertEqual(teacher['instance_bounds'],site['target']['instance_bounds']);self.assertEqual(teacher['side'],'left')
            if 'height_alignment' in c:
                self.assertEqual(teacher['height_alignment'],c['height_alignment'])
                partial=copy.deepcopy(route); partial['request']['vehicles']['Drone1']['goals'].pop(0);write_json(route_file,partial)
                with self.assertRaisesRegex(ValueError,'alignment route'):site_landmark_reference(source,req,plan,qa,audit)
                truncated=copy.deepcopy(route);truncated['observations']['vehicles']['Drone1']['legs'].pop(0);write_json(route_file,truncated)
                with self.assertRaisesRegex(RuntimeError,'航段缺失'):site_landmark_reference(source,req,plan,qa,audit)
                write_json(route_file,route)
                altered=copy.deepcopy(plan);del altered['atomic_contract']['site_landmark']['height_alignment']
                with self.assertRaisesRegex(ValueError,'alignment route'):site_landmark_reference(source,req,altered,qa,audit)
            self.assertNotIn('hit_item',req['atomic_spec']['parameters']);self.assertNotIn('instance_bounds',req['atomic_spec']['parameters'])
            filename=config/'site-type2-initial-views.json'
            write_json(filename,{**v,'case_id':'unrelated'})
            with self.assertRaisesRegex(ValueError,'evidence'):site_landmark_reference(source,req,plan,qa,audit)
            write_json(filename,{**v,'visible_members':['Drone1']}); qa['site_type2']['visible_members']=['Drone1']
            with self.assertRaisesRegex(ValueError,'visibility'):site_landmark_reference(source,req,plan,qa,audit)
            qa['site_type2']['visible_members']=['Drone2'];write_json(filename,{**v,'observations':{**reply,'mode':'views'}})
            with self.assertRaises(RuntimeError):site_landmark_reference(source,req,plan,qa,audit)

    def test_position_drift_with_reported_zero_speed_is_not_a_stable_hold(self):
        plan=bound(self.site,'E02');audit=pilot.PilotAudit(plan);names=plan['atomic_contract']['slot_order'];stamp=1_000_000_000
        starts=dict(zip(names,audit.first));end=plan['phases'][0]['targets'];unit=[v/3 for v in lm.sub(end[names[0]],starts[names[0]])]
        def tick(length,speed):
            nonlocal stamp
            pts={n:[a+length*b for a,b in zip(p,unit)] for n,p in starts.items()}
            audit.observe(stamp,pts,dict.fromkeys(names,speed),0,dict.fromkeys(names,stamp));stamp+=20_000_000
        for i in range(143):tick(i*.02,1.)
        tick(2.84,0.)
        with self.assertRaisesRegex(RuntimeError,'累计位移'):
            for i in range(1,35):tick(2.84+i*.01,0.)
        self.assertFalse(audit.report()['pass'])

    def test_collector_and_release_accept_e02_without_preflight_evidence(self):
        from episode_release import site_landmark_reference
        from manual_selection import write_json
        from motion_fixtures import kinetic_client
        from test_airborne_start import CollectorIntegrationTests
        plan=bound(self.site,'E02');plan['live_route_gate']=SITE_GATE
        req=plan['request']
        def fixture(manager,avoidance,client,rig):
            manager.state['ambient_population']['preview_comparison']['pass']=False
            client.client.call=Mock(side_effect=AssertionError('unexpected startup sweep'))
            client.getLidarData=Mock(side_effect=AssertionError('unexpected startup ground survey'))
            avoidance.navigator=None
            def apply(c,states,pos,ground,commands,**kw):
                self.assertEqual(ground,dict.fromkeys(pos))
                avoidance.stats['sensor_reads']+=len(commands)
                return commands,{}
            avoidance.apply.side_effect=apply
        with (tempfile.TemporaryDirectory() as d,
              patch.object(live,'measure_route',side_effect=AssertionError('unexpected route preflight')),
              patch.object(live,'measure_views',side_effect=AssertionError('unexpected view preflight'))):
            client,_,q=CollectorIntegrationTests().run_fake(d,site_plan=plan,client_factory=kinetic_client,
                                                            configure_fixture=fixture)
            self.assertTrue(q['pass'],q['error'] or q['checks'])
            self.assertTrue(client.armed)
            self.assertEqual(q['site_precontrol_status'],'skipped')
            self.assertTrue(ac.checked_quality({'quality':q},req,True)[0])
            source=Path(d);write_json(source/'config/site-group.json',self.site)
            self.assertFalse((source/'config/site-paused-corridor-sweeps.json').exists())
            audit=q['site_type2']['trajectory'];teacher=site_landmark_reference(source,req,plan,q,audit)
            self.assertEqual(teacher['task_id'],'E02')
            self.assertNotIn('initial_geometric_visibility',teacher)

    def test_measure_views_uses_measured_fpv_frame_and_distinguishes_miss_from_obstruction(self):
        from types import SimpleNamespace as NS
        plan=bound(self.site,'E02'); c=plan['atomic_contract']['site_landmark'];ref=c['reference_hit'];tick=1_000_000_000
        _,_,origins=live_fixture(plan); names=list(origins); sample={n:{'position_world_ned_m':p} for n,p in origins.items()}
        client=Mock();client.simGetCameraInfo.return_value.fov=90.
        for mode in ('positive','blocked','miss','stale'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
                data=bytes(640*360*3); view=NS(width=640,height=360,image_data_uint8=data,time_stamp=tick+(mode=='stale'),
                    camera_position=NS(x_val=0.,y_val=0.,z_val=0.),camera_orientation=NS(x_val=0.,y_val=0.,z_val=2**-.5,w_val=2**-.5))
                groups=[('batch',[(n,'0') for n in names],[view]*len(names),0,0)];ev={'pass':False}
                def native(client,plan,stream,kind,vehicles,cancel,evidence):
                    out={};self.assertEqual(kind,'views')
                    for n,v in vehicles.items():
                        hits=[]
                        for p in c['surface_points']:
                            m=measured_hit(ref,p)
                            if mode=='blocked':m={**m,'hit_item':888,'impact_world_ned_m':[(a+b)/2 for a,b in zip(origins[n],p)]}
                            if mode=='miss':m={'blocking_hit':False,'start_penetrating':False}
                            hits.append({'p':p,'hits':[m,m]})
                        out[n]={'actor_world_ned_m':origins[n],'camera':v['camera'],'rays':hits}
                    return out
                with patch.object(live,'probe',native):
                    call=lambda:live.measure_views(client,plan,origins,{},threading.Event(),groups,sample,tick,Path(d),ev)
                    if mode=='positive':
                        call();self.assertTrue(ev['pass'] and ev['conclusive']);self.assertEqual(set(ev['visible_members']),set(names))
                        frame=ev['cameras'][names[0]]['frame'];self.assertTrue((Path(d)/frame['file']).is_file());self.assertEqual(frame['simulation_timestamp_ns'],tick)
                    elif mode=='blocked':
                        with self.assertRaises(MeasuredGeometryRejection):call()
                        self.assertTrue(ev['conclusive']);self.assertFalse(ev['visible_members'])
                    else:
                        with self.assertRaises(RuntimeError) as err:call()
                        self.assertNotIsInstance(err.exception,MeasuredGeometryRejection);self.assertFalse(ev.get('conclusive',False))
