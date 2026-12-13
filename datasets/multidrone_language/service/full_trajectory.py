"""Native Swarm-Formation polynomial optimizer and independent acceptance gates.

This is an adapted MINCO/L-BFGS/SwarmGraph backend, not a ROS FSM. It is opt-in;
rejected optimization is NEVER relabelled as a successful A* optimization.
"""
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from formation_motion import MAP_CLEARANCE_M, rotate_slots, wrap

NATIVE = Path(__file__).resolve().parents[3] / 'swarmcv/expert/swarm_formation/native_optimizer'
BACKEND = 'swarmformation-polynomial-v1'


class TrajectoryRejected(RuntimeError):
    pass


class PolynomialFleet:
    def __init__(self, durations, coefficients, evidence=None):
        self.durations = np.asarray(durations, dtype=float).copy()
        self.coefficients = np.asarray(coefficients, dtype=float).copy()
        if (self.durations.ndim != 2 or not 3 <= len(self.durations) <= 5
                or not 2 <= self.durations.shape[1] <= 64
                or self.coefficients.shape != (*self.durations.shape, 3, 6)
                or not np.isfinite(self.durations).all() or not np.isfinite(self.coefficients).all()
                or np.any(self.durations <= 0) or np.max(self.durations.sum(axis=1)) > 360):
            raise TrajectoryRejected('Invalid native polynomial arrays or duration budget')
        # A discontinuity is not covered by any velocity/acceleration bound.
        for durations_i, pieces in zip(self.durations,self.coefficients):
            for j in range(len(pieces)-1):
                for axis in range(3):
                    left=np.polynomial.Polynomial(pieces[j,axis,::-1])
                    right=np.polynomial.Polynomial(pieces[j+1,axis,::-1])
                    for order in range(3):
                        if abs(left.deriv(order)(durations_i[j])-right.deriv(order)(0.))>1e-5:
                            raise TrajectoryRejected('Polynomial is not C2-continuous')
            for axis in range(3):
                last=np.polynomial.Polynomial(pieces[-1,axis,::-1])
                if max(abs(last.deriv(order)(durations_i[-1])) for order in (1,2))>1e-6:
                    raise TrajectoryRejected('Terminal polynomial must stop before holding')
        self.ends = np.cumsum(self.durations, axis=1)
        self.duration = float(self.ends.max())
        self.evidence = dict(evidence or {})

    def evaluate(self, times, derivative=0):
        times = np.atleast_1d(np.asarray(times, dtype=float))
        if not np.isfinite(times).all() or derivative not in (0, 1, 2):
            raise TrajectoryRejected('Invalid trajectory evaluation')
        out = np.zeros((len(times), len(self.durations), 3))
        for i, ends in enumerate(self.ends):
            clipped = np.clip(times, 0, ends[-1])
            indices = np.minimum(np.searchsorted(ends, clipped, side='right'), len(ends)-1)
            local = clipped - np.r_[0., ends[:-1]][indices]
            coeff = self.coefficients[i, indices].copy()
            for order in range(derivative):
                coeff = coeff[:, :, :-1] * np.arange(5-order, 0, -1)
            values = np.zeros((len(times), 3))
            for k in range(coeff.shape[-1]):
                values = values*local[:, None]+coeff[:, :, k]
            if derivative:
                values[times > ends[-1]] = 0
            out[:, i] = values
        return out

    def bounds(self):
        """Convex-hull bounds on polynomial derivatives (not sparse samples)."""
        vmax = amax = 0.
        for times, pieces in zip(self.durations, self.coefficients):
            for duration, coeff in zip(times, pieces):
                powers = coeff[:, ::-1] * duration**np.arange(6)
                b = np.array([sum(powers[:, k]*math.comb(i,k)/math.comb(5,k)
                                 for k in range(i+1)) for i in range(6)])
                v = 5*np.diff(b,axis=0)/duration
                a = 4*np.diff(v,axis=0)/duration
                vmax = max(vmax, float(np.linalg.norm(v,axis=1).max()))
                amax = max(amax, float(np.linalg.norm(a,axis=1).max()))
        return vmax, amax

    def retime(self, factor):
        if not math.isfinite(factor) or factor < 1:
            raise TrajectoryRejected('Retiming must slow all vehicles together')
        return PolynomialFleet(self.durations*factor,
            self.coefficients/factor**np.arange(5,-1,-1),
            {**self.evidence, 'common_time_scale':float(factor)})

    def wire(self):
        return {'backend':BACKEND, 'durations_s':self.durations.tolist(),
                'coefficients_descending_ned':self.coefficients.tolist(), **self.evidence}


def load_library():
    try:
        manifest = json.loads((NATIVE/'build/build-manifest.json').read_text())
        if manifest['abi'] != 1:
            raise ValueError('ABI mismatch')
        for filename, expected in manifest['files'].items():
            if hashlib.sha256((NATIVE/filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Source differs from compiled optimizer: {filename}')
        binary = NATIVE/'build/libswarmformation_optimizer.so'
        if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest['binary_sha256']:
            raise ValueError('Optimizer binary differs from manifest')
        lib = ctypes.CDLL(str(binary))
        if lib.swarmformation_optimizer_abi() != 1:
            raise ValueError('Native ABI mismatch')
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        integers = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        lib.swarmformation_optimize.argtypes = [ctypes.c_int, ctypes.c_int, array, array,
            array, ctypes.c_int, ctypes.c_int, ctypes.c_double, array, array, integers]
        lib.swarmformation_optimize.restype = ctypes.c_int
        return lib, manifest['binary_sha256']
    except (OSError, KeyError, ValueError) as exc:
        raise TrajectoryRejected(f'Native optimizer unavailable: {exc}') from exc


def optimize_native(seeds, durations, points, final_heading, sweeps=5):
    seeds, durations, points = (np.ascontiguousarray(a, dtype=np.float64) for a in (seeds,durations,points))
    if (seeds.ndim != 3 or seeds.shape[2] != 3 or not 3 <= len(seeds) <= 5
            or not 3 <= seeds.shape[1] <= 65 or durations.shape != (seeds.shape[1]-1,)
            or points.ndim != 2 or points.shape[1] != 3 or len(points)>1000000
            or not all(np.isfinite(a).all() for a in (seeds,durations,points))
            or np.any(durations < .1) or durations.sum()>360
            or sweeps not in range(1,6) or not math.isfinite(final_heading)):
        raise TrajectoryRejected('Malformed optimizer input')
    lib, digest = load_library()
    fleet, knots, _ = seeds.shape
    times = np.zeros((fleet, knots-1))
    coeff = np.zeros((fleet, knots-1, 3, 6))
    status = np.zeros((fleet, 2), dtype=np.int32)
    result = lib.swarmformation_optimize(fleet, knots, seeds, durations, points, len(points),
        sweeps, math.radians(final_heading), times, coeff, status)
    if result != 0:
        raise TrajectoryRejected(f'Native optimizer rejected candidate: code={result}, solver={status.tolist()}')
    trajectory = PolynomialFleet(times, coeff, {'native_binary_sha256':digest,
        'solver_status_evaluations':status.tolist(), 'peer_sweeps':sweeps,
        'all_final_solvers_converged':bool(np.all(status[:,0]>=0)),
        'upstream_revision':'967a4bdfae949e994691f8ffc87dbb0147cbebb7',
        'full_horizon_costs':True, 'global_optimality_claimed':False})
    vmax, amax = trajectory.bounds()
    return trajectory.retime(max(1., vmax/1., math.sqrt(amax/.5)))


def optimize_isolated(seeds, durations, points, final_heading, timeout=25.):
    """Hard wall timeout and crash isolation for native optimization; no network."""
    with tempfile.TemporaryDirectory(prefix='swarm-polynomial-') as directory:
        source, result = Path(directory)/'input.npz', Path(directory)/'output.json'
        np.savez(source, seeds=seeds, durations=durations, points=points, final_heading=final_heading)
        try:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(source), str(result)],
                capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TrajectoryRejected('Native optimization wall-time budget exhausted') from exc
        if completed.returncode or not result.exists():
            raise TrajectoryRejected('Native optimization worker failed: '+completed.stderr[-2000:])
        data = json.loads(result.read_text())
        return PolynomialFleet(data.pop('durations_s'), data.pop('coefficients_descending_ned'), data)


def frame_angles(positions, base, reference):
    slots = positions-positions.mean(axis=1, keepdims=True)
    base = np.asarray(base)
    dot = (slots[:, :, :2]*base[None, :, :2]).sum(axis=(1,2))
    cross = (base[None, :, 0]*slots[:, :, 1]-base[None, :, 1]*slots[:, :, 0]).sum(axis=1)
    return np.degrees(np.unwrap(np.arctan2(cross,dot)))+reference


def validate_trajectory(traj, starts, goal, motion, geometry_clear, *, final_radius=0., max_climb=30., geometry_from_s=0., required_course=None, smooth_descent=False):
    """Independent hard acceptance; soft optimizer costs never authorize a flight.

    Obstacles and peers use continuous chord tubes with A*dt^2/8 curvature
    bounds. Shape, heading and terminal descent are sampled conservatively;
    live tracking/map/physics gates remain mandatory.
    """
    starts, goal = np.asarray(starts), np.asarray(goal)
    if not 0 <= geometry_from_s <= traj.duration:
        raise TrajectoryRejected("Invalid geometry revalidation start time")
    vmax, amax = traj.bounds()
    if vmax>1.00001 or amax>.50001:
        raise TrajectoryRejected('Polynomial dynamic bound exceeds collection limits')
    if np.max(np.linalg.norm(traj.evaluate([0])[0]-starts,axis=1))>1e-6:
        raise TrajectoryRejected('Optimizer moved measured start')
    endpoint = traj.evaluate([traj.duration])[0]
    angles = frame_angles(endpoint[None],motion.base,motion.reference)
    expected = goal+motion.nominal_slots_at(float(angles[0]))
    if (np.max(np.linalg.norm(endpoint-expected,axis=1))>1e-6
            or np.max(np.linalg.norm(traj.evaluate([0,traj.duration],1),axis=2))>1e-6):
        raise TrajectoryRejected('Original centroid/labelled nominal endpoint or stop velocity changed')
    # Include every knot from every aircraft; each interval lies in one polynomial piece.
    times = np.unique(np.r_[np.linspace(0,traj.duration,int(math.ceil(traj.duration/.1))+1), traj.ends.ravel(), geometry_from_s])
    p, v = traj.evaluate(times), traj.evaluate(times,1)
    centers, velocities = p.mean(axis=1), v.mean(axis=1)
    headings = frame_angles(p,motion.base,motion.reference)
    if smooth_descent:
        from formation_motion import MAX_LANDMARK_DESCENT_GRADE
        if np.any(velocities[:,2] > np.linalg.norm(velocities[:,:2],axis=1)*MAX_LANDMARK_DESCENT_GRADE+1e-6):
            raise TrajectoryRejected('Landmark descent exceeds the bounded forward glide slope')
    if required_course is not None:
        from approach_course import suffix_matches, error, PLAN_TOLERANCE_DEG
        if not suffix_matches(centers,required_course) or error(headings[-1],required_course)>PLAN_TOLERANCE_DEG:
            raise TrajectoryRejected('优化后的编队中心末段或终点队形不符合选定接近朝向')
    max_shape = 0.
    for k, angle in enumerate(headings):
        residual = p[k]-centers[k]-motion.nominal_slots_at(angle)
        max_shape=max(max_shape,float(np.linalg.norm(residual,axis=1).max()))
    if max_shape>.15:
        raise TrajectoryRejected(f'Labelled formation deformation {max_shape:.4f}m exceeds .15m')
    if np.max(np.abs(np.diff(headings)/np.diff(times))) > motion.MAX_RATE_DEG_S+1e-5:
        raise TrajectoryRejected('Formation heading rate exceeds bound')
    moving = np.linalg.norm(velocities[:,:2],axis=1)>.1
    tangent = np.degrees(np.arctan2(velocities[:,1],velocities[:,0]))
    errors=np.abs((headings-tangent+180)%360-180)
    if np.any(errors[moving]>8.):
        raise TrajectoryRejected('Formation heading does not follow centroid tangent')
    if np.any(centers[:,2]<min(starts.mean(axis=0)[2],goal[2])-max_climb-1e-6):
        raise TrajectoryRejected('Temporary climb budget exceeded')
    if np.any(centers[:,2]>max(starts.mean(axis=0)[2],goal[2])+.4):
        raise TrajectoryRejected('Trajectory descends below collection floor')
    for k,(a,b) in enumerate(zip(p,p[1:])):
        dt=times[k+1]-times[k];tube=amax*dt*dt/8.
        for i in range(len(a)):
            if times[k+1] >= geometry_from_s and not geometry_clear(a[i],b[i],radius=MAP_CLEARANCE_M+tube,slots=np.zeros((1,3))):
                raise TrajectoryRejected(f'Whole-horizon obstacle tube rejected at t={times[k]:.3f}s vehicle={i}')
            for j in range(i):
                r=a[i]-a[j];dr=(b[i]-b[j])-r
                f=np.clip(-r@dr/max(float(dr@dr),1e-12),0,1)
                if np.linalg.norm(r+f*dr)-2*tube<2.1:
                    raise TrajectoryRejected('Whole-horizon peer clearance below 2.1m')
        if final_radius:
            ca,cb=centers[k:k+2];delta=cb[:2]-ca[:2]
            f=np.clip((goal[:2]-ca[:2])@delta/max(float(delta@delta),1e-12),0,1)
            near=np.linalg.norm(ca[:2]+f*delta-goal[:2])<=final_radius+tube
            if near:
                # Sum z-velocity polynomials in a COMMON local time interval.
                # All fleet knots are in times, so no piece boundary lies inside.
                combined=np.polynomial.Polynomial([0.])
                for i,ends in enumerate(traj.ends):
                    if times[k]>=ends[-1]: continue
                    index=min(int(np.searchsorted(ends,times[k],side='right')),len(ends)-1)
                    local=times[k]-(0. if index==0 else ends[index-1])
                    curve=np.polynomial.Polynomial(traj.coefficients[i,index,2,::-1]).deriv()
                    combined+=curve(np.polynomial.Polynomial([local,1.]))/len(a)
                roots=combined.deriv().roots()
                candidates=[0.,dt]+[float(r.real) for r in roots if abs(r.imag)<1e-9 and 0<r.real<dt]
                if max(float(combined(t)) for t in candidates)>1e-6:
                    raise TrajectoryRejected('Terminal zone contains planned descent')
    return {'samples':len(times),'maximum_shape_error_m':max_shape,
        'maximum_tangent_error_degrees':float(errors[moving].max()) if moving.any() else 0.,
        'centroid_endpoint_error_m':float(np.linalg.norm(endpoint.mean(axis=0)-goal)),
        'continuous_obstacle_and_peer_tubes':True,'maximum_speed_bound_mps':vmax,
        'maximum_acceleration_bound_mps2':amax,'final_heading_degrees':float(headings[-1])}


if __name__ == '__main__':
    with np.load(sys.argv[1],allow_pickle=False) as source:
        trajectory=optimize_native(source['seeds'],source['durations'],source['points'],float(source['final_heading']))
    Path(sys.argv[2]).write_text(json.dumps(trajectory.wire()))
