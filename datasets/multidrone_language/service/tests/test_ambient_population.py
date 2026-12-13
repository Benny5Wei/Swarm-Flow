"""Ensure population startup never force-despawns live Chaos actors."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ambient_population_ue as policy


class Spawner:
    def __init__(self, kind, scale=.5):
        self.kind, self.scale = kind, scale
        self.calls = []

    def get_class(self):
        return SimpleNamespace(get_path_name=lambda: self.kind)

    def get_name(self):
        return self.kind

    def get_count(self):
        return 100

    def get_spawning_count_scale(self):
        return self.scale

    def scale_spawning_count(self, value):
        self.calls.append('scale')
        self.scale = value

    def do_despawning(self):
        self.calls.append('despawn')


class PopulationPolicyTest(unittest.TestCase):
    def fake_unreal(self, actors, density=1.):
        variables = {'ai.mass.scalability.SpawnDensityMultiplier': density,
                     'MassTraffic.NumTrafficVehiclesScale': 0.,
                     'MassTraffic.NumParkedVehiclesScale': 1.}
        return SimpleNamespace(
            SystemLibrary=SimpleNamespace(get_console_variable_float_value=variables.__getitem__),
            GameplayStatics=SimpleNamespace(get_all_actors_of_class=lambda *_: actors),
            MassSpawner=object)

    def test_only_moving_population_is_changed(self):
        actors = [Spawner(kind) for kind in (policy.CROWD, policy.TRAFFIC, policy.TRAILERS, policy.PARKED, '/UnrelatedSpawner')]
        result = policy.apply_policy(self.fake_unreal(actors), object())
        self.assertTrue(result['parked_vehicles_preserved'])
        for actor in actors[:3]:
            self.assertEqual(actor.scale, 0.)
            self.assertEqual(actor.calls, ['scale'])
        self.assertTrue(all('despawn' not in actor.calls for actor in actors))
        for actor in actors[3:]:
            self.assertEqual(actor.scale, .5)
            self.assertEqual(actor.calls, [])

    def test_global_disable_rejected_before_mutating_actors(self):
        actors = [Spawner(kind) for kind in (policy.CROWD, policy.TRAFFIC, policy.PARKED)]
        with self.assertRaisesRegex(RuntimeError, 'preserve parked'):
            policy.apply_policy(self.fake_unreal(actors, density=0.), object())
        self.assertTrue(all(not a.calls for a in actors))

    def test_unrecognized_map_fails_before_mutation(self):
        actors = [Spawner(policy.CROWD), Spawner(policy.TRAFFIC)]
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            policy.apply_policy(self.fake_unreal(actors), object())
        self.assertTrue(all(not a.calls for a in actors))


if __name__ == '__main__':
    unittest.main()
