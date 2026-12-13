# Why a project-owned three-drone patch is required

The verified upstream `normal_hexagon.launch` is a seven-vehicle configuration.
The locked upstream source exposes only these optimizer formation modes:

- `0`: no formation;
- `1`: regular hexagon with seven slots.

Its optimizer constructs seven desired positions for mode `1` and waits for a
trajectory array at least as large as that formation. Starting only planner IDs
`0`, `1`, and `2` with mode `1` therefore cannot establish a valid three-agent
formation cost. It must not be reported as such.

`patches/0001-add-triangle-formation.patch` adds mode `2`: an explicit,
2.5-m-side equilateral triangle. The patch is applied only inside the separate
integration Docker image; it is not applied to the upstream checkout. The
existing FSM still reads seven relative-slot keys, so the project configuration
keeps harmless explicit placeholders for slots `3` through `6`; only vehicles
`0`–`2` are launched.

This is a new, project-owned adaptation to be evaluated separately from the
already reproduced upstream demo. It is not a claim that the upstream repository
ships a three-drone implementation.
