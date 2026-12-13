"""Collision diagnostics must expose actor/physics divergence, never mask a hit."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import collision_state_evidence


def vec(x,y,z):
    return NS(x_val=x,y_val=y,z_val=z)


class CollisionEvidenceTests(unittest.TestCase):
    def test_logs_actual_positions_not_estimates(self):
        c=Mock()
        c.simGetObjectPose.side_effect=[NS(position=vec(0,0,-3)),NS(position=vec(0,1,-3))]
        states={n:NS(kinematics_estimated=NS(linear_velocity=vec(0,1,0))) for n in ('Drone1','Drone2')}
        positions={'Drone1':[0,0,-3],'Drone2':[0,4,-3]}
        result=collision_state_evidence(c,states,positions)
        self.assertEqual(result['actor_estimate_errors_m']['Drone2'],3)
        self.assertEqual(result['estimated_positions_world_ned_m']['Drone2'],[0,4,-3])
        self.assertEqual(result['actor_positions_world_ned_m']['Drone2'],[0,1,-3])
        self.assertEqual(result['actor_read_errors'],{})
        self.assertEqual([call[0] for call in c.mock_calls],['simGetObjectPose','simGetObjectPose'])

    def test_diagnostic_failure_preserves_original_evidence(self):
        c=Mock();c.simGetObjectPose.side_effect=[RuntimeError('RPC failure'),NS(position=vec(float('nan'),0,0))]
        states={n:NS(kinematics_estimated=NS(linear_velocity=vec(0,0,0))) for n in ('Drone1','Drone2')}
        positions={'Drone1':[0,0,-3],'Drone2':[0,4,-3]}
        result=collision_state_evidence(c,states,positions)
        self.assertEqual(result['estimated_positions_world_ned_m'],positions)
        self.assertEqual(len(result['actor_read_errors']),2)
        self.assertEqual(result['actor_positions_world_ned_m'],{})
