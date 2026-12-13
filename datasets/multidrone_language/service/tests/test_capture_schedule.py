"""Offline sampling invariants and a real small MP4 round trip; no simulator."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capture_schedule import CaptureSchedule, normalize_sampling, PERIOD_NS
from runtime import VideoSink
import av


class ScheduleTests(unittest.TestCase):
    def replay(self, elapsed):
        schedule = CaptureSchedule(['Drone1','overview'])
        saved = {'Drone1':[], 'overview':[]}
        for ns in elapsed:
            if schedule.advance(1_000_000_000+ns):
                row = schedule.record(dict.fromkeys(saved, schedule.last), 0)
                for n in saved:
                    saved[n].append(row['image_timestamps_ns'][n])
        return schedule, saved

    def test_irregular_control_ticks_do_not_accumulate_sampling_drift(self):
        schedule, saved = self.replay(range(0,60_000_000_000,17_000_000))
        report = schedule.report(saved)
        self.assertEqual(len(schedule.rows),300)
        self.assertGreater(report['control_samples'],3500)
        self.assertTrue(all(report['checks'].values()))
        self.assertLess(report['max_lateness_ns'],17_000_000)
        self.assertEqual([r['scheduled_timestamp_ns'] for r in schedule.rows],
                         [1_000_000_000+i*PERIOD_NS for i in range(300)])

    def test_end_boundary_and_short_episode_keep_no_extra_terminal_image(self):
        for end, expected in ((0,1),(199_000_000,1),(200_000_000,2),(399_000_000,2),(400_000_000,3)):
            ticks=list(range(0,end+1,1_000_000))
            schedule,saved=self.replay(ticks)
            with self.subTest(end=end):
                self.assertEqual(len(schedule.rows),expected)
                self.assertTrue(all(schedule.report(saved)['checks'].values()))

    def test_long_gap_fails_without_fabricated_catch_up_frames(self):
        schedule,saved=self.replay([0,20_000_000,610_000_000])
        self.assertEqual([r['slot_index'] for r in schedule.rows],[0,3])
        self.assertFalse(schedule.report(saved)['checks']['rgb_5hz_schedule_complete'])

    def test_clock_regression_duplicate_and_off_grid_submission_are_rejected(self):
        for stamp in (1_000_000_000,999_999_999):
            schedule,saved=self.replay([0])
            with self.assertRaises(RuntimeError):schedule.advance(stamp)
        schedule,saved=self.replay([0,20_000_000])
        with self.assertRaises(RuntimeError):schedule.record(dict.fromkeys(saved,schedule.last),0)

    def test_late_stale_unsynchronized_and_unsaved_samples_fail(self):
        schedule,saved=self.replay([0,270_000_000])
        self.assertFalse(schedule.report(saved)['checks']['rgb_5hz_timestamps_valid'])
        schedule,saved=self.replay([0,200_000_000])
        schedule.rows[-1]['image_timestamps_ns']['overview']-=40_000_000
        saved['overview'][-1]-=40_000_000
        report=schedule.report(saved)
        self.assertFalse(report['checks']['rgb_5hz_timestamps_valid'])
        self.assertFalse(report['checks']['rgb_streams_synchronized'])
        saved['Drone1'].pop()
        self.assertFalse(schedule.report(saved)['checks']['rgb_5hz_schedule_complete'])

    def test_new_requests_normalize_old_drafts_to_explicit_five_hz(self):
        self.assertEqual(normalize_sampling({'min_fps':30})['rgb_hz'],5)
        for hz in (True,30,0,'5',None):
            with self.assertRaises(ValueError):normalize_sampling({'rgb_hz':hz})

    def test_legacy_quality_gates_do_not_approve_new_sampling_contract(self):
        from rgb_visual_task import full_flight_safety_pass
        common=dict.fromkeys(('execution_completed','all_streams','landed_and_disarmed',
            'encoded_all_frames','visual_shadow_healthy','rgb_visual_artifacts_valid'),True)
        old=dict(common,native_fps_at_least_30=True,max_gap_within_30fps=True)
        new=dict(common,rgb_5hz_schedule_complete=True,rgb_5hz_timestamps_valid=True,
                 rgb_streams_synchronized=True,on_demand_rendering_verified=True)
        legacy={'capture':{'min_fps':30}}
        current={'capture':normalize_sampling({})}
        self.assertTrue(full_flight_safety_pass(old,legacy))
        self.assertFalse(full_flight_safety_pass(old,current))
        self.assertTrue(full_flight_safety_pass(new,current))
        self.assertFalse(full_flight_safety_pass(new,legacy))
        for key in set(new)-set(common):
            self.assertFalse(full_flight_safety_pass({**new,key:False},current))
            self.assertFalse(full_flight_safety_pass({**new,key:1},current))

    def test_mp4_preserves_real_five_hz_pts_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink=VideoSink(Path(tmp)/'video',64,48,nominal_hz=5)
            stamps=[1_000_000_000+i*200_000_000 for i in range(11)]
            for i,stamp in enumerate(stamps):
                sink.add(bytes([i*20,40,60])*(64*48),stamp,stamps[0],raw_rgb=True)
            sink.close()
            with av.open(str(sink.path)) as video:
                frames=list(video.decode(video=0))
                self.assertEqual(len(frames),11)
                self.assertEqual([round(float(f.pts*f.time_base),6) for f in frames], [i/5 for i in range(11)])
            with (sink.path.parent/'timestamps.csv').open() as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual([int(r['simulation_timestamp_ns']) for r in rows],stamps)
            self.assertEqual(sink.metrics()['source_simulation_fps'],5)


if __name__=='__main__':unittest.main()
