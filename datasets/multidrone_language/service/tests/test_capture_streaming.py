"""Region and freshness contracts, no claims of real UE or flight verification."""
import copy
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from capture_streaming import region, assess, wait_ready
from runtime import launch_args_for, SCENES
from test_manual_selection_contract import selection_fixture
from selection_preview import prepare_plan


class CaptureStreamingTests(unittest.TestCase):
    def test_region_covers_spawn_slots_and_selected_target_with_detour_margin(self):
        result,session=selection_fixture()
        plan,_=prepare_plan(result,session,{f'Drone{i+1}':[.46,0.,0.] for i in range(3)},
                            Path(__file__).resolve().parents[2])
        before=copy.deepcopy(plan)
        bounds=region(plan)
        points=[[p[k] for k in ('x','y','z')] for p in plan['request']['spawn_positions_ned_m']]
        points += [p for phase in plan['phases'] for p in phase['targets'].values()]
        points.append(plan['instruction_resolution']['native_surface_registration']['impact_world_ned_m'])
        for p in points:
            self.assertLessEqual(math.dist(p,bounds['center_world_ned_m'])+60.,bounds['radius_m']+1e-8)
        self.assertEqual(plan,before)

    def test_wrong_stale_partial_or_unloaded_response_rejected(self):
        request=dict(schema='capture-region-streaming-v1',nonce='new',center_world_ned_m=[1.,2.,3.],radius_m=70.)
        response=dict(request,streaming_complete=True,complete_frames=4,updated_at_unix_s=100.)
        self.assertTrue(assess(request,response,101.))
        for field,value in [('nonce','old'),('radius_m',60.),('center_world_ned_m',[0,0,0]),
                            ('complete_frames',2),('streaming_complete',False),('updated_at_unix_s',90.),
                            ('updated_at_unix_s',float('nan'))]:
            self.assertFalse(assess(request,dict(response,**{field:value}),101.))

    def test_offscreen_launch_keeps_main_capture_mode_and_owns_streaming_request(self):
        args=launch_args_for(SCENES['citysample'],'/tmp/settings.json','/tmp/log',streaming_request='/tmp/region.json')
        self.assertIn('-RenderOffscreen',args)
        self.assertIn('-CaptureStreamingRequest=/tmp/region.json',args)
        with self.assertRaises(ValueError):
            launch_args_for(SCENES['citysample'],'/tmp/settings.json','/tmp/log',
                            streaming_request='/tmp/region.json',selection_request='/tmp/picker.json')

    def test_missing_readiness_cannot_fall_back_to_rpc_alive(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'request.json'
            path.write_text(json.dumps({'result_path':str(Path(temp)/'missing.json')}))
            with self.assertRaisesRegex(RuntimeError,'未完成'):
                wait_ready(path,SimpleNamespace(poll=lambda:None),timeout=0.)

if __name__=='__main__':unittest.main()
