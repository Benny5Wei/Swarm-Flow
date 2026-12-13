import copy
import unittest

from ambient_population import compare_population, validate_inventory
from landmark_environment import LandmarkEnvironmentError


def inventory():
    counts = dict(parked=2, traffic=0, trailers=0, disturbed=0, pedestrians=0)
    return dict(schema='scene-population-v1', policy='static_parked_no_moving_population_v1',
                pass_=True, fixed_seed=True, startup_policy_enabled=True, moving_population_absent=True,
                center_ue_cm=[0., 0., 0.], radius_ue_cm=10000., global_counts=counts.copy(),
                region_counts=counts.copy(), scope='test region',
                entities=[dict(kind='parked', position_ue_cm=[x, 20., 30.],
                               orientation_xyzw=[0., 0., 0., 1.], scale=[1., 1., 1.]) for x in (10., 500.)],
                **{'pass': True})


class ScenePopulationParityTests(unittest.TestCase):
    def test_measurements_match_independent_of_order_and_quaternion_sign(self):
        a = inventory(); b = copy.deepcopy(a)
        b['entities'].reverse()
        b['entities'][0]['orientation_xyzw'] = [0., 0., 0., -1.]
        report = compare_population(a, b)
        self.assertTrue(report['pass'])
        self.assertEqual(report['matched_entities'], 2)
        self.assertEqual(report['maximum_position_error_m'], 0)

    def test_moved_car_rejected_despite_identical_counts_and_seed(self):
        a = inventory(); b = copy.deepcopy(a)
        b['entities'][0]['position_ue_cm'][0] += 2.
        with self.assertRaisesRegex(LandmarkEnvironmentError, '位置'):
            compare_population(a, b)

    def test_subcentimeter_roundoff_accepted(self):
        a = inventory(); b = copy.deepcopy(a)
        b['entities'][0]['position_ue_cm'][0] += .1
        self.assertAlmostEqual(compare_population(a, b)['maximum_position_error_m'], .001)

    def test_added_car_rejected(self):
        a = inventory(); b = copy.deepcopy(a)
        b['entities'].append(copy.deepcopy(b['entities'][0]))
        b['global_counts']['parked'] += 1
        b['region_counts']['parked'] += 1
        with self.assertRaisesRegex(LandmarkEnvironmentError, 'region_counts'):
            compare_population(a, b)

    def test_residual_crowd_rejected_even_if_pass_flag_claims_success(self):
        a = inventory(); a['global_counts']['pedestrians'] = 5
        with self.assertRaises(LandmarkEnvironmentError):
            validate_inventory(a)

    def test_changed_car_orientation_rejected(self):
        a = inventory(); b = copy.deepcopy(a)
        b['entities'][0]['orientation_xyzw'] = [0., 0., 1., 0.]
        with self.assertRaises(LandmarkEnvironmentError):
            compare_population(a, b)

    def test_missing_entity_or_nonfinite_position_rejected(self):
        for change in ('missing', 'nan'):
            a = inventory()
            if change == 'missing': a['entities'].pop()
            else: a['entities'][0]['position_ue_cm'][0] = float('nan')
            with self.assertRaises(LandmarkEnvironmentError):
                validate_inventory(a)

    def test_changing_region_cannot_hide_difference(self):
        a = inventory(); b = copy.deepcopy(a); b['radius_ue_cm'] += 1.
        with self.assertRaisesRegex(LandmarkEnvironmentError, 'radius'):
            compare_population(a, b)

    def test_no_preview_is_not_reported_as_a_match(self):
        with self.assertRaises(LandmarkEnvironmentError):
            compare_population(None, inventory())

    def test_disabling_all_cars_cannot_pass_as_preserving_parked_vehicles(self):
        a = inventory()
        a['entities'] = []
        a['region_counts']['parked'] = a['global_counts']['parked'] = 0
        with self.assertRaises(LandmarkEnvironmentError):
            validate_inventory(a)

    def test_legacy_selection_rejected_before_creating_failed_collection(self):
        from unittest.mock import Mock
        from server import App, InputError
        app = Mock()
        app.compile.return_value = {'request': {'scene_id': 'citysample', 'selection_ref': {'id': 'old'}}}
        app.selections.load_snapshot.return_value = {'ue_evidence': {'preflight': {'pass': True}}}
        with self.assertRaisesRegex(InputError, 'Enter'):
            App.submit(app, {})
        app.store.create.assert_not_called()
        app.scenes.ensure.assert_not_called()


if __name__ == '__main__':
    unittest.main()
