"""Small, explicitly synthetic collector evidence for archive/HTTP regression tests."""
import csv
import json


def write_timelines(directory, names):
    origin = 1_000_000_000
    trajectory = directory/'trajectory'
    trajectory.mkdir(exist_ok=True)
    with (trajectory/'all_drones.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('simulation_timestamp_ns simulation_elapsed_s wall_timestamp_ns drone_id x_ned_m y_ned_m z_ned_m vx_mps vy_mps vz_mps qx qy qz qw landed_state phase'.split())
        for offset in (0, 100_000_000, 200_000_000, 220_000_000):
            for i, n in enumerate(names):
                w.writerow([origin+offset, offset/1e9, 0, n, i*3, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0])
    with (directory/'actions.jsonl').open('w') as f:
        for offset in (0, 100_000_000, 200_000_000):
            print(json.dumps({'simulation_timestamp_ns': origin+offset, 'phase': 0,
                              'velocity_commands_ned_mps': {n:[0,0,0] for n in names},
                              'obstacle_avoidance': {'private_debug':True}}), file=f)
    with (directory/'rgb_samples.jsonl').open('w') as f:
        for i in range(2):
            stamp = origin+i*200_000_000
            print(json.dumps({'sample_index': i, 'slot_index': i, 'scheduled_timestamp_ns': stamp,
                              'state_timestamp_ns': stamp, 'phase': 0,
                              'image_timestamps_ns': {n:stamp for n in [*names,'overview']}}), file=f)
