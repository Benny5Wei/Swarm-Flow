# Embedded collection path search

This adapter compiles the pinned **Swarm-Formation AStar path-search core**
(revision and source SHA256 in `UPSTREAM.json`) into a small C ABI library.
It is **not** the ROS polynomial trajectory optimizer, nor a replay of the
three-drone fixture demonstration. Derived upstream code retains GPL-3.0;
see `COPYING` and the explicit modification list in `UPSTREAM.json`.

## Build

From this directory run `bash build.sh`. Requires a C++17 compiler, Eigen3
headers at `/usr/include/eigen3`, and Python3. ROS is not required: the shims
supply only monotonic time, logging and injected occupancy needed by search.
The output is `build/libswarmformation_collection.so` with source/binary hash
manifest `build/build-manifest.json`. Rebuild after **any** native source or
provenance change. The collector checks these hashes and ABI before arming.
The library is replaced atomically; already-running jobs retain their loaded
version. Deploy/restart the collector only when no collection is active.

## Integration and boundaries

`datasets/multidrone_language/service/swarm_navigation.py` owns a persistent
world-coordinate LiDAR map and expands obstacles by every configured formation
slot (1–10 aircraft), plus body/tracking clearance. Native search runs in this
shared configuration space. The original goal must remain clear; neither
the C++ core nor Python silently relocates a blocked mission goal. ABI 3 retains an
explicit, world-aligned grid origin: replanning no longer shifts voxel boundaries
with the moving start. If the stopped exact start is geometrically safe but
conservatively raster-inflated, Python may prepend a verified flown connector
(up to 2m, at least 1.45m clearance for every formation slot) to a free cell.
It does not erase occupied cells, teleport, or relax any hard safety boundary.
Physically blocked starts still fail closed; connector evidence is recorded. Python checks
every returned/simplified edge before following it. Newly observed obstacles
cause coordinated braking and replanning, not independent formation breakup.

Formation-preserving translations now compare a planar route with bounded 3-D
routing. With the user's permission, temporary ascent is limited to **30 m above
the original cruise height**. Every final target keeps its original XYZ. The
volume grid uses 1 m cells, at most 800,000 cells, contiguous node storage and a
0.5 s native search deadline (0.2 s for the existing planar entry point). All
axis AND face cells must be clear on 3-axis diagonals. Exact endpoint connectors
are physically flown and geometrically checked, never a relocated destination.

Unknown point-cloud space is not proof of safe flight. `motion_guard.py` requires
`simSweepVehicleMotionV1` **before arming**. This local sensor starts only at the
real pawn; it checks simple AND complex physics collision using a fixed 1 m
sphere, at most 32 offsets of at most 12 m. A first sweep includes peers; if a
configured drone is the nearest hit, a second geometry-only sweep checks behind
all configured peers, so a moving drone cannot hide a wall or roof. Other pawns
(e.g. traffic) remain obstacles. Peer-only projected hits do not halt synchronized
translations; the mandatory relative actual/commanded velocity guards still
protect inter-drone clearance before any command is sent. The controller
checks the next flown leg, desired-command horizon and actual braking drift;
geometry hits enter the persistent map, peer hits do not. A blocked leg brakes
the whole group and replans rather than flying through a roof. Returned real
actor coordinates must agree with the physics estimate within 0.25 m.

Both the AirLib static library and the UE plugin must be rebuilt with the UE
matching toolchain when the RPC/base API changes; rebuilding only the plugin is
NOT sufficient. Missing/old/malformed interfaces fail closed. Takeoff/reformation
keep their existing controller and guards. Landing retains the separately
verified physics-swept safe-site checks and authorized 4 m local adjustment.

Routes, original goals, offsets, native binary hash, activated/completed phases
and final goal errors are recorded in the collection's
`config/swarm-navigation.json` and quality report. Enabling this feature remains
the checkbox in the original scenario/collection form—no separate page.

Offline tests (from workspace root):

```
.venv-airsim/bin/python -m unittest discover \
  -s datasets/multidrone_language/service/tests -p 'test_swarm_navigation.py'
```

Passing offline search tests is not evidence that an arbitrary City mission is
physically feasible; real simulator trajectories and collection quality reports
are required for end-to-end acceptance.

## Bounded execution and audit

The original 100s phase / 240s task simulation budgets stay unchanged when
navigation is inactive. For an active routed translation, the phase budget is
computed from elapsed time plus remaining path length and waypoint settling
cost, capped at 360s; a task that activates routing is capped at 600 simulation
seconds. The 2-hour wall-clock cap and all sensor/collision constraints remain.
A longer budget never changes completion: every original final target still
has to be reached, with landing/contact/disarm verified separately. Search
failure is bounded, and reports retain the last start/goal occupancy diagnosis.

The final persistent map is also written to `config/swarm-obstacle-map.json`.
Exact known peer actor labels are excluded from static mapping; anonymous
geometry near peers is not erased. Actual and commanded relative peer motion
are checked separately, rather than assuming co-moving vehicles stand still.

## Physics/render step fence

Rendered validation exposed a simulator timing race unrelated to AStar search:
`GFrameNumber` can advance before vehicle actor ticks finish. The revised
`ASimModeWorldBase::continueForTime` waits for physics to pause, then for two
completed actor ticks (pose application followed by collision feedback), before
pausing the game thread. Waiting sleeps and has a bounded timeout. Collisions,
image resolution, real timestamps and the original goals are not weakened.
NullRHI-only passes are insufficient; validate the compiled plugin with actual
rendering and native image reads. These probes are still not full encoded-video
collection or manual approval.

## Separate full-optimizer backend (experimental, 2026-11-17)

The normal collector also has an explicit opt-in polynomial backend implemented
in `../native_optimizer`. This library remains the A* seed/search component;
its scope must not be confused with the new MINCO/L-BFGS/SwarmGraph library.
See that backend's README for acceptance gaps and deployment gating.
