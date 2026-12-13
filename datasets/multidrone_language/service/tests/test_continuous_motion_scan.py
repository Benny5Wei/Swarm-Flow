from pathlib import Path
import sys,unittest
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motion_guard import MotionGuard

class ContinuousMotionScanTests(unittest.TestCase):
    def setup_guard(self,count=5):
        guard=MotionGuard();names=[f'Drone{i+1}' for i in range(count)]
        guard.ready.update(names);calls=[];observed=[]
        positions={n:[0.,float(i*3),-10.] for i,n in enumerate(names)}
        states={n:NS(kinematics_estimated=NS(position=NS(x_val=0.,y_val=0.,z_val=0.))) for n in names}
        def read(client,name,offsets):
            calls.append((name,np.asarray(offsets)))
            rows=np.zeros((len(offsets),13));rows[:,0]=1
            rows[0,1]=1;rows[0,2:5]=[2.,0.,0.]
            return rows
        guard.read=read
        nav=NS(enabled=True,path=np.array([[0.,0.,-10.],[6.,0.,-10.]]),remember_obstacles=lambda pts:observed.extend(pts))
        return guard,states,positions,nav,calls,observed
    def test_scans_surroundings_while_following_valid_route(self):
        g,s,p,n,c,o=self.setup_guard();g.scan(None,s,p,n,10.)
        self.assertEqual(len(c),5);self.assertEqual(len(o),5)
        self.assertEqual(g.stats['local_environment_scans'],1)
        for name,offsets in c:
            self.assertEqual(offsets.shape,(26,3));self.assertLessEqual(np.linalg.norm(offsets,axis=1).max(),12.)
            self.assertTrue(any(np.allclose(v,[0.,-10.,0.]) for v in offsets))
            self.assertTrue(any(np.allclose(v,[0.,0.,-10.]) for v in offsets))
    def test_scan_remains_rate_and_vehicle_count_bounded(self):
        for count in (1,4,5,10):
            g,s,p,n,c,o=self.setup_guard(count);g.scan(None,s,p,n,10.)
            g.scan(None,s,p,n,10.49);self.assertEqual(len(c),count)
            g.scan(None,s,p,n,10.5);self.assertEqual(len(c),2*count)
    def test_inactive_navigation_does_not_scan(self):
        g,s,p,n,c,o=self.setup_guard();n.enabled=False;g.scan(None,s,p,n,10.)
        self.assertEqual(c,[]);self.assertEqual(o,[])
    def test_replanning_still_scans(self):
        g,s,p,n,c,o=self.setup_guard();n.path=None;g.scan(None,s,p,n,10.)
        self.assertEqual(len(c),5)
if __name__=='__main__':unittest.main()
