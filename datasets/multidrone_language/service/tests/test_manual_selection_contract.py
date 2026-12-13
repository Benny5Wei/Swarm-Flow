"""Offline contract checks; synthetic survey fixtures are not UE flight evidence."""
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from automatic_altitude import resolve
from airborne_start import normalize_initial
from initial_visibility import validate_policy
from map_landmark_instruction import load_catalog
from planner import compile_plan, InputError
from runtime import settings_for
from selection_contract import (build_snapshot, digest, selection_ref, validate_snapshot,
                                PREFLIGHT_SCHEMA, PREFLIGHT_SCOPE, APPROACH_SCOPE,
                                ORIENTED_APPROACH_SCOPE, configuration_key)
from semantic_arrival import make_policy, validate_plan
from surface_visibility_samples import measured_samples


def hit(point, *, component='SyntheticSurface.Component', item=7, actor='SyntheticSurface'):
    return {'blocking_hit': True, 'actor_name': actor, 'component_path': component, 'hit_item': item,
            'impact_world_ned_m': list(point), 'impact_normal_world_ned': [0., -1., 0.],
            'trace_start_world_ned_m': [point[0], point[1]-10, point[2]],
            'trace_end_world_ned_m': [point[0], point[1]+1, point[2]]}


def selection_fixture(existing=False):
    session = {'id': 'SEL_0123456789abcdef', 'scene_id': 'citysample', 'drone_count': 3,
               'formation': 'triangle', 'revision': 0}
    point = [-75., 65., 3.]
    samples = [hit([point[0]+x, point[1], point[2]+z]) for x in (-.3, 0, .3) for z in (-.5, 0, .5)]
    landmark = {'name_zh': '手选广告牌可见区域', 'hit_record': hit(point), 'surface_samples': samples,
                'geometry_3d': {'schema': 'landmark-geometry-3d-v1',
                    'status': 'registered_surface_vertical_section',
                    'top_world_ned_z_m': 2.5, 'bottom_world_ned_z_m': 3.5,
                    'middle_world_ned_m': point, 'source_evidence': 'synthetic_test_fixture'}}
    if existing:
        record = next(r for r in load_catalog()['landmarks'] if r['landmark_id'] == 'citysample.junction_v1.tree_planter')
        registration = record['teacher_metadata']['native_surface_registration']
        landmark = {'hit_record': {**registration, 'blocking_hit': True, 'actor_name': 'FastGeoSurrogateActor_0'}}
    result = {'schema': 'manual-selection-ue-result-v1', 'session_id': session['id'],
              'scene_id': 'citysample', 'revision': 1, 'state': 'ready',
              'coordinate_frame': {'origin_ue_cm': [123., 456., 789.], 'world_to_meters': 100.},
              'spawn': {'center_world_ned_m': [-77., 28.5, 3.], 'heading_degrees': 85.,
                        'drone_count': 3, 'formation': 'triangle', 'support_hit': hit([-77., 28.5, 6.])},
              'landmark': landmark,
              'approach': {'world_ned_m': [-75., 60., 6.], 'hit_record': hit([-75., 60., 6.])},
              'preflight': {'pass': True, 'fixture': 'synthetic_not_live',
                            'formation_clearance_pass': True, 'approach_clearance_pass': True,
                            'geometry_complete': True, 'selection_identity_current': True,
                            'streaming_complete': True, 'approach_preview_center_world_ned_m': [-75., 60., 3.]}}
    _, slots = normalize_initial({'mode': 'airborne_formation', 'formation': 'triangle',
                                  'center_world_ned_m': [-77., 28.5, 3.], 'heading_degrees': 85.}, 3)
    for key, delta in [('spawn_slots', [0., 0., 0.]), ('approach_slots', [2., 31.5, 0.])]:
        result['preflight'][key] = []
        for slot in slots:
            point = [slot[k]+delta[i] for i,k in enumerate(('x', 'y', 'z'))]
            result['preflight'][key].append({'vehicle_name': slot['vehicle_name'], 'pass': True,
                'blocking_overlap': False, 'surface_clearance_m': 3., 'envelope_radius_m': .6,
                'position_world_ned_m': point, 'support_hit': hit([point[0], point[1], 6.])})
    return result, session


def selected_request(snapshot):
    return dict(copy.deepcopy(snapshot['request']), safety_confirmed=True, selection_ref=selection_ref(snapshot))


def advisory_selection_fixture():
    """Synthetic v2 measurements; the ordinary fixture remains legacy evidence."""
    result, session = selection_fixture()
    result['preflight'].update(schema=PREFLIGHT_SCHEMA, scope=PREFLIGHT_SCOPE,
        spawn_clearance_scope='mandatory_initial_labelled_formation',
        approach_clearance_scope=APPROACH_SCOPE, point_separation_pass=True,
        route_checked=False, flight_verified=False, route_feasibility='unverified')
    for kind in ('spawn_slots', 'approach_slots'):
        for row in result['preflight'][kind]:
            row.update(support_hit_present=True, support_surface_level=True)
            row['support_hit']['impact_normal_world_ned'] = [0., 0., -1.]
    return result, session


class SelectionContract(unittest.TestCase):
    def test_v3_startup_evidence_ignores_obsolete_arrival_clearance_and_plane(self):
        result, session = advisory_selection_fixture()
        result['approach'].update(world_ned_m=[-75.,64.,4.], hit_record=hit([-75.,64.,4.]),
                                  preview_min_clearance_m=30.)
        p = result['preflight']
        p.update(schema='manual-selection-preflight-v3', scope='startup_geometry_only',
                 spawn_body_clearance_pass=True)
        p.pop('approach_slots')
        for row in p['spawn_slots']:
            support = copy.deepcopy(row['support_hit'])
            support.update(trace_start_world_ned_m=row['position_world_ned_m'], start_penetrating=False)
            row['body_clearance'] = {'pass':True, 'label':'flat', 'sphere_radius_cm':80,
                                     'minimum_clearance_m':2, 'clearance_m':3., 'support_hit':support}
        snapshot = build_snapshot(result, session)
        self.assertTrue(snapshot['ue_evidence']['preflight']['spawn_body_clearance_pass'])
        p['spawn_slots'][0]['body_clearance']['clearance_m'] = 1.56
        with self.assertRaisesRegex(ValueError, '出生机体球扫净空'):
            build_snapshot(result, session)

    def test_extended_spawn_clearance_evidence_cannot_pass_at_1_559_m(self):
        result, session = advisory_selection_fixture()
        p = result['preflight']
        p['spawn_body_clearance_pass'] = True
        for row in p['spawn_slots']:
            support = copy.deepcopy(row['support_hit'])
            support['trace_start_world_ned_m'] = row['position_world_ned_m']
            support['start_penetrating'] = False
            row['body_clearance'] = {'pass': True, 'label': 'flat', 'sphere_radius_cm': 80.,
                                     'minimum_clearance_m': 2., 'clearance_m': 3., 'support_hit': support}
        self.assertTrue(build_snapshot(result, session)['ue_evidence']['preflight']['spawn_body_clearance_pass'])
        p['spawn_slots'][0]['body_clearance']['clearance_m'] = 1.559
        with self.assertRaisesRegex(ValueError, '出生机体球扫净空'):
            build_snapshot(result, session)

    def test_arrival_preview_threshold_changes_only_the_advisory_verdict(self):
        result, session = advisory_selection_fixture()
        preflight = result['preflight']
        row = preflight['approach_slots'][0]
        row['surface_clearance_m'] = 1.82
        row['support_hit']['impact_world_ned_m'][2] = row['position_world_ned_m'][2] + 1.82
        row['pass'] = preflight['approach_clearance_pass'] = False
        old = build_snapshot(result, session)
        key = configuration_key(result)
        result['approach']['preview_min_clearance_m'] = 2.
        self.assertEqual(key, configuration_key(result))
        result['approach']['preview_min_clearance_m'] = 1.8
        with self.assertRaises(ValueError):  # Old verdict must be rechecked.
            build_snapshot(result, session)
        row['pass'] = preflight['approach_clearance_pass'] = True
        updated = build_snapshot(result, session)
        self.assertEqual(updated['ue_evidence']['approach']['preview_min_clearance_m'], 1.8)
        self.assertNotEqual(key, configuration_key(result))
        self.assertEqual(old['request'], updated['request'])
        row['blocking_overlap'] = True
        with self.assertRaises(ValueError):
            build_snapshot(result, session)
        row['blocking_overlap'] = False
        spawn = preflight['spawn_slots'][0]
        spawn['surface_clearance_m'] = 1.82
        spawn['support_hit']['impact_world_ned_m'][2] = spawn['position_world_ned_m'][2] + 1.82
        with self.assertRaises(ValueError):
            build_snapshot(result, session)

    def test_preview_threshold_requires_valid_number_and_advisory_evidence(self):
        result, session = advisory_selection_fixture()
        for value in (True, None, '1.8', float('nan'), float('inf'), .59, 30.1):
            result['approach']['preview_min_clearance_m'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, '净空阈值'):
                build_snapshot(result, session)
        result, session = selection_fixture()
        result['approach']['preview_min_clearance_m'] = 1.8
        with self.assertRaisesRegex(ValueError, '旧版'):
            build_snapshot(result, session)

    def test_selected_approach_heading_bound_to_slots_and_snapshot_not_spawn(self):
        result, session = advisory_selection_fixture()
        old_key = configuration_key(result)
        before = copy.deepcopy(result['spawn'])
        result['approach']['heading_degrees'] = -90.
        with self.assertRaises(ValueError): build_snapshot(result, session)  # legacy scope
        r = result['preflight']; r['approach_clearance_scope'] = ORIENTED_APPROACH_SCOPE
        with self.assertRaisesRegex(ValueError, '槽位'): build_snapshot(result, session)  # stale heading
        _, slots = normalize_initial({'formation':'triangle', 'heading_degrees':-90.,
            'center_world_ned_m':r['approach_preview_center_world_ned_m']}, 3)
        for slot, row in zip(slots, r['approach_slots']):
            point = [slot[k] for k in ('x','y','z')]
            row['position_world_ned_m'] = point
            row['support_hit'] = hit([*point[:2],6.]); row['support_hit']['impact_normal_world_ned'] = [0.,0.,-1.]
        snapshot = build_snapshot(result, session)
        plan = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        self.assertEqual(plan['instruction_resolution']['selected_approach_heading_degrees'], -90.)
        self.assertEqual(snapshot['request']['initial_state']['heading_degrees'], before['heading_degrees'])
        self.assertNotEqual(old_key, configuration_key(result))
        second = copy.deepcopy(result); second['approach']['heading_degrees'] = 90.
        self.assertNotEqual(configuration_key(second), configuration_key(result))
        for invalid in (None, 181, float('nan'), True):
            result['approach']['heading_degrees'] = invalid
            with self.assertRaisesRegex(ValueError, '接近点朝向'): build_snapshot(result, session)

    def test_advisory_overlap_is_preserved_and_enters_production_route_search(self):
        from selection_preview import prepare_plan, preview_route
        from swarm_navigation import SwarmNavigation

        result, session = advisory_selection_fixture()
        result['preflight']['approach_clearance_pass'] = False
        result['preflight']['approach_slots'][0].update(blocking_overlap=True, **{'pass': False})
        before = copy.deepcopy(result)
        snapshot = build_snapshot(result, session)
        self.assertEqual(result, before)
        self.assertEqual(snapshot['ue_evidence'], before)
        self.assertFalse(snapshot['flight_verified'])
        self.assertFalse(snapshot['landmark_record']['teacher_metadata']['approach_path_verified'])
        self.assertFalse(compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)['execution_ready'])
        offsets = {f'Drone{i+1}': [.46, 0., 0.] for i in range(3)}
        plan, _ = prepare_plan(result, session, offsets, Path(__file__).resolve().parents[2])

        class EmptySyntheticSurvey:
            def check_current(self):
                pass

            def query(self, segments):
                return [{'blocked': False, 'start_penetrating': False} for _ in segments]

        with patch.object(SwarmNavigation, '_plan', side_effect=RuntimeError('route search reached')) as search:
            with self.assertRaisesRegex(RuntimeError, 'route search reached'):
                preview_route(plan, EmptySyntheticSurvey())
            search.assert_called_once()

    def test_advisory_low_clearance_and_missing_support_are_measured_failures(self):
        for failure in ('low_clearance', 'missing_support', 'steep_support'):
            result, session = advisory_selection_fixture()
            result['preflight']['approach_clearance_pass'] = False
            row = result['preflight']['approach_slots'][0]
            row['pass'] = False
            if failure == 'low_clearance':
                row['surface_clearance_m'] = 1.
                row['support_hit']['impact_world_ned_m'][2] = row['position_world_ned_m'][2] + 1.
            elif failure == 'missing_support':
                row.pop('support_hit')
                row.update(support_hit_present=False, support_surface_level=False, surface_clearance_m=-1.)
            else:
                row['support_surface_level'] = False
                row['support_hit']['impact_normal_world_ned'] = [0., -.8, -.6]
            with self.subTest(failure=failure):
                snapshot = build_snapshot(result, session)
                self.assertEqual(snapshot['ue_evidence']['preflight'], result['preflight'])
                self.assertFalse(snapshot['ue_evidence']['preflight']['approach_slots'][0]['pass'])
                self.assertFalse(compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)['execution_ready'])

    def test_advisory_mode_keeps_spawn_identity_and_point_separation_mandatory(self):
        for failure in ('spawn_overlap', 'spawn_low_clearance', 'spawn_missing_support',
                        'stale_identity', 'wrong_session', 'incomplete_geometry', 'streaming',
                        'separation_flag', 'landmark_distance', 'spawn_distance'):
            result, session = advisory_selection_fixture()
            preflight = result['preflight']
            row = preflight['spawn_slots'][0]
            if failure == 'spawn_overlap': row['blocking_overlap'] = True
            if failure == 'spawn_low_clearance': row['surface_clearance_m'] = 1.
            if failure == 'spawn_missing_support': row.pop('support_hit')
            if failure == 'stale_identity': preflight['selection_identity_current'] = False
            if failure == 'wrong_session': result['session_id'] = 'SEL_0000000000000000'
            if failure == 'incomplete_geometry': preflight['geometry_complete'] = False
            if failure == 'streaming': preflight['streaming_complete'] = False
            if failure == 'separation_flag': preflight['point_separation_pass'] = False
            if failure in ('landmark_distance', 'spawn_distance'):
                point = (result['landmark']['hit_record']['impact_world_ned_m'] if failure == 'landmark_distance'
                         else result['spawn']['center_world_ned_m'])
                delta = [point[i]-result['approach']['world_ned_m'][i] for i in (0, 1)]
                for value in (result['approach']['world_ned_m'],
                              result['approach']['hit_record']['impact_world_ned_m'],
                              preflight['approach_preview_center_world_ned_m']):
                    value[:2] = point[:2]
                for slot in preflight['approach_slots']:
                    for i in (0, 1):
                        slot['position_world_ned_m'][i] += delta[i]
                        slot['support_hit']['impact_world_ned_m'][i] += delta[i]
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                build_snapshot(result, session)

    def test_advisory_evidence_must_be_complete_consistent_and_versioned(self):
        for failure in ('unknown_version', 'missing_scope', 'missing_approach_scope',
                        'missing_spawn_scope', 'missing_support_flag', 'missing_level_flag',
                        'bad_normal', 'wrong_slots', 'wrong_summary', 'faked_pass',
                        'false_missing_support', 'route_checked', 'flight_verified', 'route_ready'):
            result, session = advisory_selection_fixture()
            preflight = result['preflight']
            row = preflight['approach_slots'][0]
            if failure == 'unknown_version': preflight['schema'] = 'manual-selection-preflight-v3'
            if failure == 'missing_scope': preflight.pop('scope')
            if failure == 'missing_approach_scope': preflight.pop('approach_clearance_scope')
            if failure == 'missing_spawn_scope': preflight.pop('spawn_clearance_scope')
            if failure == 'missing_support_flag': row.pop('support_hit_present')
            if failure == 'missing_level_flag': row.pop('support_surface_level')
            if failure == 'bad_normal': row['support_hit']['impact_normal_world_ned'] = [0., float('nan'), -1.]
            if failure == 'wrong_slots': row['position_world_ned_m'][0] += 1.
            if failure == 'wrong_summary': preflight['approach_clearance_pass'] = False
            if failure == 'faked_pass': row['blocking_overlap'] = True
            if failure == 'false_missing_support': row['support_hit_present'] = False
            if failure == 'route_checked': preflight['route_checked'] = True
            if failure == 'flight_verified': preflight['flight_verified'] = True
            if failure == 'route_ready': preflight['route_feasibility'] = 'ready'
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                build_snapshot(result, session)

    def test_legacy_approach_failures_never_gain_advisory_semantics(self):
        for failure in ('overlap', 'clearance', 'missing_support', 'advisory_marker_without_schema'):
            result, session = selection_fixture()
            row = result['preflight']['approach_slots'][0]
            if failure in ('overlap', 'advisory_marker_without_schema'):
                result['preflight']['approach_clearance_pass'] = False
                row.update(blocking_overlap=True, **{'pass': False})
            if failure == 'clearance': row['surface_clearance_m'] = 1.
            if failure == 'missing_support': row.pop('support_hit')
            if failure == 'advisory_marker_without_schema':
                result['preflight']['approach_clearance_scope'] = APPROACH_SCOPE
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                build_snapshot(result, session)

    def test_camera_decimal_spawn_survives_snapshot_compile_and_settings(self):
        camera_center = [-77.123456, 28.234567, 2.765432]
        camera_yaw = 83.271828
        support_z = 6.246813

        def downward_support(position):
            evidence = hit([position[0], position[1], support_z],
                           component='SyntheticGround.Component', item=1, actor='SyntheticGround')
            evidence.update(impact_normal_world_ned=[0., 0., -1.],
                            trace_start_world_ned_m=list(position),
                            trace_end_world_ned_m=[position[0], position[1], position[2]+50.])
            return evidence

        for count, formation in ((3, 'triangle'), (4, 'v'), (5, 'circle')):
            with self.subTest(drone_count=count, formation=formation):
                result, session = selection_fixture()
                session.update(drone_count=count, formation=formation)
                result['spawn'].update(center_world_ned_m=list(camera_center),
                                       heading_degrees=camera_yaw, drone_count=count,
                                       formation=formation, support_hit=downward_support(camera_center))
                approach_center = [-75., 60., 3.]
                result['approach'].update(world_ned_m=[-75., 60., support_z],
                                          hit_record=downward_support(approach_center))
                _, expected_slots = normalize_initial(
                    {'mode': 'airborne_formation', 'formation': formation,
                     'center_world_ned_m': camera_center, 'heading_degrees': camera_yaw}, count)
                for kind, center in (('spawn_slots', camera_center), ('approach_slots', approach_center)):
                    evidence_rows = []
                    for slot in expected_slots:
                        position = [slot[key]-camera_center[axis]+center[axis]
                                    for axis, key in enumerate(('x', 'y', 'z'))]
                        evidence_rows.append({'vehicle_name': slot['vehicle_name'], 'pass': True,
                            'blocking_overlap': False, 'envelope_radius_m': .6,
                            'position_world_ned_m': position,
                            'surface_clearance_m': support_z-position[2],
                            'support_hit': downward_support(position)})
                    result['preflight'][kind] = evidence_rows

                snapshot = build_snapshot(result, session)
                plan = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
                for request in (snapshot['request'], plan['request']):
                    self.assertEqual(request['initial_state']['center_world_ned_m'], camera_center)
                    self.assertEqual(request['initial_state']['heading_degrees'], camera_yaw)
                    self.assertEqual(request['initial_state']['formation'], formation)
                    self.assertEqual(request['spawn_positions_ned_m'], expected_slots)
                    for axis, key in enumerate(('x', 'y', 'z')):
                        self.assertAlmostEqual(sum(slot[key] for slot in request['spawn_positions_ned_m'])/count,
                                               camera_center[axis], places=10)
                settings = settings_for(plan['request'])
                self.assertEqual(set(settings['Vehicles']), {slot['vehicle_name'] for slot in expected_slots})
                for slot in expected_slots:
                    vehicle = settings['Vehicles'][slot['vehicle_name']]
                    self.assertEqual([vehicle[key] for key in ('X', 'Y', 'Z')],
                                     [slot[key] for key in ('x', 'y', 'z')])
                    self.assertEqual(vehicle['Yaw'], camera_yaw)
                    self.assertEqual([vehicle['Roll'], vehicle['Pitch']], [0., 0.])
                for axis, key in enumerate(('X', 'Y', 'Z')):
                    self.assertAlmostEqual(sum(v[key] for v in settings['Vehicles'].values())/count,
                                           camera_center[axis], places=10)
                self.assertEqual(snapshot['ue_evidence']['spawn']['support_hit']['trace_start_world_ned_m'],
                                 camera_center)
                self.assertFalse(plan['execution_ready'])

    def test_new_surface_compiles_with_existing_runtime_gates(self):
        result, session = selection_fixture()
        snapshot = build_snapshot(result, session)
        req = selected_request(snapshot)
        plan = compile_plan(req, _selection_snapshot=snapshot)
        resolution = plan['instruction_resolution']
        self.assertEqual(resolution['landmark_id'], 'citysample.manual.0123456789abcdef')
        self.assertEqual(resolution['goal_world_ned_xy_m'], [-75., 60.])
        self.assertEqual(plan['request']['instruction'], req['instruction'])
        self.assertEqual(plan['selection_snapshot'], snapshot)
        self.assertFalse(plan['execution_ready'])
        policy = validate_policy(plan)
        self.assertTrue(policy['all_vehicles_required'])
        self.assertEqual(len(policy['surface_samples']['points_world_ned_m']), 9)
        independent = make_policy(plan)
        validate_plan(plan, independent)
        self.assertEqual(independent['expected_centroid_world_ned_xy_m'], [-75., 60.])
        self.assertEqual(plan['terminal_contract']['completion_trigger'], 'complete_fleet_centroid_arrived_and_stopped')

    def test_existing_record_selected_at_new_spawn_and_approach_without_catalog_mutation(self):
        before = load_catalog()
        result, session = selection_fixture(existing=True)
        snapshot = build_snapshot(result, session)
        req = selected_request(snapshot)
        plan = compile_plan(req, _selection_snapshot=snapshot)
        self.assertEqual(plan['instruction_resolution']['landmark_id'], 'citysample.junction_v1.tree_planter')
        self.assertEqual(plan['instruction_resolution']['goal_world_ned_xy_m'], [-75., 60.])
        self.assertEqual(load_catalog(), before)
        self.assertEqual(snapshot['surface_survey']['schema'], 'frozen-registered-surface-survey-v1')
        original = next(r for r in before['landmarks'] if r['landmark_id'] == 'citysample.junction_v1.tree_planter')
        self.assertEqual(snapshot['landmark_record']['teacher_metadata']['geometry_3d'],
                         original['teacher_metadata']['geometry_3d'])

    def test_saved_existing_surface_is_independent_of_modified_or_missing_survey(self):
        result, session = selection_fixture(existing=True)
        catalog = load_catalog()
        original = next(r for r in catalog['landmarks'] if r['landmark_id'] == 'citysample.junction_v1.tree_planter')
        meta = original['teacher_metadata']
        evidence = meta['geometry_3d']['source_evidence']
        source_data = (Path(__file__).resolve().parents[2] / evidence).read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / 'config/landmarks/citysample.json'
            catalog_path.parent.mkdir(parents=True)
            catalog_path.write_text(json.dumps(catalog, ensure_ascii=False))
            source = root / evidence
            source.parent.mkdir(parents=True)
            source.write_bytes(source_data)
            snapshot = build_snapshot(result, session, catalog_root=root)
            saved_path = root / 'saved-selection.json'
            saved_path.write_text(json.dumps(snapshot, ensure_ascii=False))
            snapshot = json.loads(saved_path.read_text())
            frozen = snapshot['surface_survey']
            self.assertEqual(frozen['source_content_utf8'].encode('utf-8'), source_data)
            self.assertEqual(frozen['source_sha256'], hashlib.sha256(source_data).hexdigest())
            request = selected_request(snapshot)
            with patch('surface_visibility_samples.ROOT', root):
                baseline = compile_plan(request, _selection_snapshot=snapshot)
                baseline_samples = validate_policy(baseline)['surface_samples']
                original_samples = measured_samples({
                    'source': 'registered_map_coordinates', 'landmark_id': original['landmark_id'],
                    'landmark_geometry_3d': meta['geometry_3d'],
                    'native_surface_registration': meta['native_surface_registration']})
                self.assertEqual(baseline_samples, original_samples)
                mutated = json.loads(source_data)
                row = next(r for r in mutated['landmarks'] if r['landmark_id'] == original['landmark_id'])
                for profile in row['profiles']:
                    for point in profile['hits_world_ned_m']:
                        point[0] += 1.
                source.write_text(json.dumps(mutated))
                for state in ('modified', 'missing'):
                    if state == 'missing':
                        source.unlink()
                    with self.subTest(external_survey=state):
                        recompiled = compile_plan(request, _selection_snapshot=snapshot)
                        self.assertEqual(recompiled['instruction_resolution'], baseline['instruction_resolution'])
                        self.assertEqual(validate_policy(recompiled)['surface_samples'], baseline_samples)
                        self.assertEqual(recompiled['selection_snapshot'], snapshot)

    def test_incomplete_legacy_snapshot_cannot_read_external_survey(self):
        result, session = selection_fixture(existing=True)
        snapshot = build_snapshot(result, session)
        snapshot['surface_survey'] = None
        snapshot.pop('sha256')
        snapshot['sha256'] = digest(snapshot)
        with self.assertRaisesRegex(ValueError, '缺少原始表面测量'):
            compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)

    def test_distant_hit_on_registered_instance_is_a_new_local_surface(self):
        result, session = selection_fixture()
        registered, _ = selection_fixture(existing=True)
        identity = registered['landmark']['hit_record']
        for row in [result['landmark']['hit_record'], *result['landmark']['surface_samples']]:
            for key in ('component_path', 'hit_item', 'actor_name'):
                row[key] = identity[key]
        self.assertGreater(math.dist(result['landmark']['hit_record']['impact_world_ned_m'],
                                     identity['impact_world_ned_m']), .05)
        snapshot = build_snapshot(result, session)
        plan = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        self.assertEqual(plan['instruction_resolution']['landmark_id'], 'citysample.manual.0123456789abcdef')
        self.assertEqual(snapshot['landmark_record']['selection_origin'], 'new_measured_local_surface')
        self.assertIsNotNone(snapshot['surface_survey'])

    def test_automatic_altitude_recompile_preserves_selected_target(self):
        result, session = selection_fixture()
        snapshot = build_snapshot(result, session)
        plan = compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)
        origins = {p['vehicle_name']: [p[k] for k in ('x', 'y', 'z')] for p in plan['request']['spawn_positions_ned_m']}
        ground = dict.fromkeys(origins, 6.)
        clouds = {n: np.empty((0, 3)) for n in origins}
        sensors = {n: {'motion_compensated': True, 'lidar_timestamp_ns': 1, 'lidar_age_s': 0.} for n in origins}
        resolved = resolve(plan, ground, origins, origins, clouds, sensors, {},
                           camera_offsets={n: [.46, 0., 0.] for n in origins})
        self.assertTrue(resolved['execution_ready'])
        self.assertEqual(resolved['selection_snapshot'], snapshot)
        self.assertEqual(resolved['instruction_resolution']['goal_world_ned_xy_m'], [-75., 60.])
        validate_plan(resolved, make_policy(resolved))

    def test_snapshot_ref_and_initial_configuration_are_bound(self):
        result, session = selection_fixture()
        snapshot = build_snapshot(result, session)
        req = selected_request(snapshot)
        for change in ('hash', 'revision', 'count', 'center', 'heading', 'scene'):
            wrong = copy.deepcopy(req)
            if change == 'hash': wrong['selection_ref']['sha256'] = '0'*64
            if change == 'revision': wrong['selection_ref']['revision'] += 1
            if change == 'count': wrong['drone_count'] = 4
            if change == 'center': wrong['initial_state']['center_world_ned_m'][0] += 1
            if change == 'heading': wrong['initial_state']['heading_degrees'] += 1
            if change == 'scene': wrong['scene_id'] = 'soulcity'
            with self.subTest(change=change), self.assertRaises(ValueError):
                compile_plan(wrong, _selection_snapshot=snapshot)
        wrong = copy.deepcopy(snapshot)
        wrong['landmark_record']['teacher_metadata']['target_world_ned_m'][0] += 1
        with self.assertRaisesRegex(ValueError, '快照已改变'):
            validate_snapshot(wrong)

    def test_reference_cannot_be_injected_or_silently_ignored(self):
        result, session = selection_fixture()
        snapshot = build_snapshot(result, session)
        req = selected_request(snapshot)
        with self.assertRaisesRegex(InputError, '服务端加载'):
            compile_plan(req)
        with self.assertRaisesRegex(InputError, '服务端加载'):
            compile_plan(dict(req, selection_snapshot=snapshot), _selection_snapshot=snapshot)
        for text in ('三角编队，飞到其他区域前方，停止。', '三角编队，向前飞行5米。',
                     '三角编队，飞到手选广告牌可见区域附近，停止。'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compile_plan(dict(req, instruction=text), _selection_snapshot=snapshot)

    def test_capture_change_and_equivalent_language_are_allowed(self):
        result, session = selection_fixture()
        snapshot = build_snapshot(result, session)
        req = selected_request(snapshot)
        req['capture']['third_person_native_resolution'] = '1920×1080'
        req['instruction'] = '三角编队，前往手选广告牌可见区域前方，停止。'
        self.assertEqual(compile_plan(req, _selection_snapshot=snapshot)['request']['instruction'], req['instruction'])
        req['capture']['obstacle_avoidance_enabled'] = False
        with self.assertRaises(ValueError): compile_plan(req, _selection_snapshot=snapshot)

    def test_incomplete_and_mismatched_ue_results_fail_closed(self):
        baseline, session = selection_fixture()
        for kind in ('unready', 'wrong_session', 'no_geometry', 'other_instance', 'duplicate_points',
                     'whole_object_name', 'no_slots', 'wrong_slots', 'no_clearance'):
            result = copy.deepcopy(baseline)
            if kind == 'unready': result['preflight']['pass'] = False
            if kind == 'wrong_session': result['session_id'] = 'SEL_0000000000000000'
            if kind == 'no_geometry': result['landmark']['geometry_3d'] = {}
            if kind == 'other_instance': result['landmark']['surface_samples'][0]['hit_item'] += 1
            if kind == 'duplicate_points': result['landmark']['surface_samples'] = [result['landmark']['surface_samples'][0]] * 9
            if kind == 'whole_object_name': result['landmark']['name_zh'] = '广告牌'
            if kind == 'no_slots': result['preflight'].pop('spawn_slots')
            if kind == 'wrong_slots': result['preflight']['spawn_slots'][0]['position_world_ned_m'][0] += 1
            if kind == 'no_clearance': result['preflight']['approach_slots'][0]['surface_clearance_m'] = 1.
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                snapshot = build_snapshot(result, session)
                compile_plan(selected_request(snapshot), _selection_snapshot=snapshot)

    def test_malformed_ue_sections_report_validation_errors(self):
        baseline, session = selection_fixture()
        for key in ('preflight', 'coordinate_frame', 'spawn', 'landmark', 'approach'):
            for value in (None, [], 'invalid'):
                result = copy.deepcopy(baseline)
                result[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    build_snapshot(result, session)
        baseline['spawn']['formation'] = []
        with self.assertRaises(ValueError):
            build_snapshot(baseline, session)


if __name__ == '__main__':
    unittest.main()
