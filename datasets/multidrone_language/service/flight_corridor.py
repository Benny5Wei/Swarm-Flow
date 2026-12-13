"""Bounded memory of completed REAL flights, never scripted or assumed routes.

A reversed corridor is only a candidate: every segment is checked against the
current obstacle map before use; normal real-actor sweeps/peer guards still run.
"""
import numpy as np

MAX_TRACE_POINTS = 4096
TRACE_STEP_M = .5


class FlightCorridor:
    def __init__(self):
        self.completed = None
        self.current = None

    def begin(self, names, slots, phase):
        self.current = {'names':list(names), 'slots':np.array(slots, copy=True),
                        'phase':phase, 'points':[], 'valid':True}

    def record(self, positions, force=False):
        trace = self.current
        if trace is None or not trace['valid']:
            return
        actual = np.asarray([positions[n] for n in trace['names']], dtype=float)
        center = actual.mean(axis=0)
        if (not np.isfinite(actual).all() or
                np.max(np.linalg.norm(actual-center-trace['slots'],axis=1)) > .25):
            trace['valid'] = False
            return
        points = trace['points']
        if not points or np.linalg.norm(center-points[-1]) >= TRACE_STEP_M or (force and np.linalg.norm(center-points[-1])>1e-6):
            if len(points) >= MAX_TRACE_POINTS:
                trace['valid'] = False  # Native planning remains available.
                return
            points.append(center.copy())

    def finish(self, positions):
        self.record(positions, force=True)
        trace = self.current
        if trace and trace['valid'] and len(trace['points']) >= 2:
            self.completed = trace
        else:
            self.completed = None
        self.current = None

    def reverse_candidate(self, center, goal, names, slots, clear):
        trace = self.completed
        if (not trace or trace['names'] != list(names) or
                np.asarray(slots).shape != trace['slots'].shape or
                not np.allclose(slots,trace['slots'],atol=1e-3,rtol=0)):
            return None
        points = trace['points']
        # This only applies to return-to-origin requests, never a new endpoint.
        if np.linalg.norm(np.asarray(goal)-points[0]) > .4:
            return None
        distances = np.linalg.norm(np.asarray(points)-center,axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 2.:
            return None
        raw = [np.asarray(center), *reversed(points[:index+1]), np.asarray(goal)]
        raw = [p for i,p in enumerate(raw) if i==0 or np.linalg.norm(p-raw[i-1])>1e-6]
        if len(raw)<2 or not all(clear(a,b) for a,b in zip(raw,raw[1:])):
            return None
        # Bound each commanded leg to the existing <=6 m waypoint envelope.
        # Check any shortcut continuously, not just its endpoints.
        result=[raw[0]];i=0
        while i<len(raw)-1:
            chosen=None
            for j in range(i+1,len(raw)):
                if np.linalg.norm(raw[j]-raw[i])>6.:
                    break
                if clear(raw[i],raw[j]):
                    chosen=j
            if chosen is None:
                return None
            result.append(raw[chosen]);i=chosen
        return np.asarray(result)
