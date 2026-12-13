# Full polynomial optimization core — experimental normal-collector backend

This is an explicitly adapted native port of the pinned Swarm-Formation
`PolyTrajOptimizer`, `MinJerkOpt` (MINCO), `lbfgs.hpp` and `SwarmGraph`, **not just
A***. Original source hashes/revision and all adaptations are in `UPSTREAM.json`.
GPL-3.0 applies; see `COPYING`. The upstream checkout is unchanged.

“Full” here names the trajectory optimization core. This does **not** run the
upstream ROS FSM, ROS grid-map ingestion, assignment, or trajectory server.
The existing collector supplies sensed obstacles and fixed labelled 3–5 vehicle
states, executes the result and retains its RPC/physics guards.

## Build and test

From workspace root:

```sh
bash swarmcv/expert/swarm_formation/native_optimizer/build.sh
.venv-airsim/bin/python -m unittest discover \
  -s datasets/multidrone_language/service/tests -p 'test_full_trajectory.py' -v
```

Source/binary hashes and ABI are checked before arming and in the isolated
optimizer worker. A worker has a 25s timeout, the candidate search a 120s nominal
budget, and every trajectory a 360 simulation-second cap. Candidate-generation
native grid calls have their own bounded search/capacity gates. There is no
permission to overwrite a loaded library during a live collection.

## Main-collector integration

New server-compiled formation contracts can opt in with the service environment:

```sh
SWARMCV_TRAJECTORY_BACKEND=swarmformation-polynomial-v1
```

Default/unset retains the existing A* backend. Existing archived plans are not
rewritten. **Not enabled in the running service by this implementation.** Do not
enable general collection until real rendered simulator validation succeeds.
An explicit backend failure stops the task; it never silently reverts to A*.

Code path: `single_target_task.finalize_plan` → `SwarmNavigation.configure_motion_frame`
→ `full_navigation.plan_full/update_full` → isolated `full_trajectory` worker.
The normal `ObstacleAvoidance`, map braking envelope, peer checks and `MotionGuard`
remain after every returned command. The preview sweeps actual polynomial
vehicle curves, not projected rigid centroid paths.

## What is jointly optimized and what remains bounded

The upstream block-coordinate peer trajectory optimization varies intermediate
positions and piece times, with smoothness, obstacle/peer clearance, feasibility,
graph-shape and added labelled tangent/scale costs. All peers use one frozen
planning epoch; execution uses one shared clock. Arbitrary labelled slots replace
the upstream seven-agent preset. Terminal positions are fixed and velocity/
acceleration zero; their mean is the original registered goal.

Terminal heading/approach are a **finite outer seed search**, not free continuous
terminal-angle decision variables in one monolithic solver. Centroid-only A* may
provide unsafe initializers; it NEVER certifies fleet clearance. Global shortest
paths and successful routing for every registered landmark are NOT claimed.

Graph gradients were normalized in upstream; the native adaptation uses the
actual derivative and has finite-difference tests. All obstacle/peer/graph costs
now cover the full horizon (upstream omitted the final third). The tangent term
vanishes smoothly at zero centroid speed; a hard speed switch was rejected after
line-search failures. Iteration-limit/rounding stops retain only upstream's last
accepted iterate, with the original status recorded and convergence explicitly
false. Those candidates still require all hard checks.

## Hard acceptance and execution

- Exact start, nominal labelled endpoint, original centroid, C2 continuity,
  final zero velocity and acceleration.
- Bernstein derivative bounds, common fleet-wide retiming; no independent
  aircraft retiming that could invalidate peer clearance.
- Every vehicle curve: continuous swept chord tube with `A*dt²/8` curvature
  allowance and unchanged **1.45m** map clearance; continuous relative peer
  tubes require **2.1m** separation.
- Formation residual ≤.15m, frame/tangent error ≤8° and frame rate ≤8°/s at
  checked samples. These are sampled shape/heading checks, not a formal
  continuous formation proof. No free deformation or compression in this backend.
- Original climb/floor bounds; polynomial extrema reject descent within the
  existing final target zone.
- Virtual time pauses for tracking error or actual body-heading lag >5°.
  Large tracking error/new obstacles cause coordinated braking and replanning.
- Completion requires the **measured fleet centroid**, all body endpoints and
  speeds, not elapsed trajectory time or the first aircraft. Existing final
  camera/terminal checks still decide collection acceptance.
- No return, landing, teleportation, goal displacement or margin reduction.

## Current evidence / release gate

Evidence: `datasets/multidrone_language/system/full_optimizer_20261117/`.
Synthetic straight 3–5 aircraft, gentle curved joint optimization, main update,
preview, endpoint/gradient/late-obstacle tests run. These are not simulator flights.
Saved final-state/map replays for advertisement, bench and tree-pool remain
rejected by obstacle/formation gates. Full optimization alone has **not** solved
these failures. Keep experimental opt-in until the constrained planning gaps are
resolved and real main-collector trajectories pass. No new collection sample was
created in this integration run.

The native objective does not yet include a per-camera target-visibility field.
Existing camera/visibility/quality gates are retained, not replaced by a claim
that a geometry-safe curve keeps every target visible throughout flight.
