"""Final UI state must reflect drained media, not throttled flight progress."""
from pathlib import Path
import copy
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import final_capture_progress


class FinalCaptureProgressTests(unittest.TestCase):
    def report(self):
        return {'pass': True, 'streams': {n: {'frames': 16678} for n in ('Drone1','Drone2','overview')},
                'checks': {'landed_and_disarmed': True}, 'wall_elapsed_s': 6614.8,
                'simulation_elapsed_s': 275.288}

    def test_completed_snapshot_replaces_stale_counts_and_landing_stage(self):
        report = self.report(); before = copy.deepcopy(report)
        state = {'frames':16670, 'landing_stage':'descending', 'simulation_elapsed_s':275.26}
        state.update(final_capture_progress(report))
        self.assertEqual(state['frames'], 16678)
        self.assertEqual(state['streams'], report['streams'])
        self.assertEqual(state['landing_stage'], 'landed_and_disarmed')
        self.assertEqual(state['simulation_elapsed_s'], 275.288)
        self.assertEqual(state['wall_elapsed_s'], 6614.8)
        self.assertIn('人工复核', state['phase'])
        self.assertNotIn('status', state); self.assertEqual(report,before)

    def test_failed_unequal_streams_do_not_invent_complete_groups(self):
        report=self.report();report['pass']=False
        report['streams']['Drone2']['frames']=16673
        report['checks']['landed_and_disarmed']=False
        state=final_capture_progress(report)
        self.assertEqual(state['frames'],16673)
        self.assertEqual(state['landing_stage'],'not_verified')
        self.assertIn('质检未通过',state['phase'])
        self.assertEqual(state['streams']['Drone1']['frames'],16678)

    def test_failure_before_first_frame_is_zero_not_unbound(self):
        report=self.report()
        report['pass']=False;report['streams']={};report['simulation_elapsed_s']=0.
        report['checks']['landed_and_disarmed']=False
        state=final_capture_progress(report)
        self.assertEqual(state['frames'],0);self.assertEqual(state['simulation_elapsed_s'],0.)
        self.assertEqual(state['landing_stage'],'not_verified')

    def test_media_failure_does_not_erase_actual_landing_or_claim_success(self):
        report=self.report();report['pass']=False
        state=final_capture_progress(report)
        self.assertEqual(state['landing_stage'],'landed_and_disarmed')
        self.assertIn('质检未通过',state['phase'])


if __name__ == '__main__': unittest.main()
