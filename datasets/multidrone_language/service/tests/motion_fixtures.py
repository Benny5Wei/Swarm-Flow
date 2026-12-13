"""Synthetic, clocked slot measurements for offline tests only. No UE / HTTP."""
import math
from atomic_pilot import PilotAudit

DT_NS = 20_000_000


def replay_motion(plan, transform=None):
    audit=PilotAudit(plan); mot=audit.motion; starts=mot.starts; prev=None; tick=0
    # Unequal surfaces: the controller must never assume a shared ground Z.
    if mot.task=='M06':mot.ground={n:p[2]+2.5+.1*i for i,(n,p) in enumerate(starts.items())}
    for phase,leg in enumerate(plan['phases']):
        begin=starts if not phase else plan['phases'][phase-1]['targets']
        end={n:[*p[:2],mot.ground[n]-.2] for n,p in starts.items()} if mot.task=='M06' else leg['targets']
        count=max(60,math.ceil(max(math.dist(begin[n],p) for n,p in end.items())/.02))
        for i in range(count+36):
            u=min(1.,i/count); u=u*u*(3-2*u)
            pos={n:[a+u*(b-a) for a,b in zip(begin[n],p)] for n,p in end.items()}
            if transform:pos=transform(pos,phase,u)
            speeds={n:0. if prev is None else math.dist(prev[n],p)/.02 for n,p in pos.items()}
            stamp=1_000_000_000+tick*DT_NS; tick+=1
            audit.observe(stamp,pos,speeds,phase,dict.fromkeys(pos,stamp),dict.fromkeys(pos,1.))
            prev=pos
    landing={}
    if mot.task=='M06':
        landing={n:dict(position=p,ground_contact_timestamp_ns=stamp-30*DT_NS,disarm_acknowledged=True,
                 speed_mps=0.,body_tilt_deg=1.,contact_normal_z=-1.,contact_body_world_ned_m=list(p),contact_impact_world_ned_m=[*p[:2],mot.ground[n]],
                 post_disarm_stable_s=.5,post_disarm_drift_m=0.) for n,p in prev.items()}
    return audit,landing


def kinetic_client(req):
    """Clocked local-NED test adapter with first-order velocity lag and a measured floor."""
    import cosysairsim as airsim
    from types import SimpleNamespace as NS
    from test_airborne_start import FakeClient
    from test_landing import grid
    class Kinetic(FakeClient):
        def __init__(self,r):
            super().__init__(r);self.loc={p['vehicle_name']:[0.,0.,0.] for p in r['spawn_positions_ned_m']}
            self.vel={n:[0.]*3 for n in self.loc};self.cmd={n:[0.]*3 for n in self.loc};self.contact={}
            self.floor={n:2.6+.05*i for i,n in enumerate(self.loc)}
        def listVehicles(self):return list(self.loc)
        def rpc(self,method,offsets,name):
            return [[*r[:10],*self.loc[name]] for r in super().rpc(method,offsets,name)]
        def getMultirotorState(self,vehicle_name):
            s=super().getMultirotorState(vehicle_name);s.kinematics_estimated.position=airsim.Vector3r(*self.loc[vehicle_name]);s.kinematics_estimated.linear_velocity=airsim.Vector3r(*self.vel[vehicle_name]);return s
        def getLidarData(self,lidar_name,vehicle_name):
            return grid(center=self.loc[vehicle_name][:2],plane=self.floor[vehicle_name],stamp=self.stamp)
        def moveByVelocityAsync(self,*args,vehicle_name,**kw):self.cmd[vehicle_name]=args[:3]
        def simGetCollisionInfo(self,vehicle_name):return self.contact.get(vehicle_name,NS(has_collided=False,time_stamp=0))
        def simContinueForTime(self,seconds):
            self.stamp+=round(seconds*1e9)
            for n,pos in self.loc.items():
                if n not in self.armed:continue
                v=self.vel[n]=[.8*a+.2*b for a,b in zip(self.vel[n],self.cmd[n])];p=self.loc[n]=[a+b*seconds for a,b in zip(pos,v)]
                if p[2]>=self.floor[n]-.2:
                    p[2]=self.floor[n]-.2;v[2]=0.
                    if n not in self.contact:self.contact[n]=NS(has_collided=True,time_stamp=self.stamp,normal=airsim.Vector3r(0,0,-1),object_name='fixture_floor',
                        impact_point=airsim.Vector3r(*p[:2],self.floor[n]),position=airsim.Vector3r(*p))
    return Kinetic(req)
