import tempfile
import unittest
from pathlib import Path

from manual_selection import SelectionStore


class SelectionStoreTests(unittest.TestCase):
    def test_scene_only_input_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            value = SelectionStore(d).create({'scene_id': 'citysample'}, 'operator')
            self.assertEqual(SelectionStore(d).get(value['id']), value)
            self.assertTrue((Path(d)/'system/console/selections'/value['id']/'session.json').is_file())
            self.assertFalse(value['flight_verified'])
            self.assertNotIn('instruction', value)

    def test_invalid_scenes_combinations_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            store = SelectionStore(d)
            for value in ({}, {'scene_id':'soulcity'}, {'scene_id':'citysample','drone_count':True},
                          {'scene_id':'citysample','drone_count':4,'formation':'triangle'}):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    store.create(value)
            with self.assertRaises(ValueError):
                store.get('../../other')


    def test_candidate_cannot_create_a_picker_in_either_mode(self):
        with tempfile.TemporaryDirectory() as d:
            store = SelectionStore(d)
            for mode in ({}, {'mode': 'site_auto'}):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    store.create({'scene_id': 'rural_australia', **mode})
            self.assertFalse(store.root.exists())


if __name__ == '__main__':
    unittest.main()
