"""Record a City Sample bridge pier left bypass and verify its synchronized streams."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import tempfile

from task import DATA, TASK_ID, make_task, write_json
from bench_job import BenchJob
from city_pier_capture import owned_city_pier, probe_pier
from flight import capture
from verify import verify_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job-root", type=Path, default=DATA)
    parser.add_argument("--graphics-adapter", type=int)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--settle-seconds", type=float, default=20.0)
    parser.add_argument("--rpc-timeout", type=float, default=300)
    args = parser.parse_args()

    now = datetime.now()
    output = args.output or DATA / "runs" / now.date().isoformat() / now.strftime("cofly_l1_4_bypass_%H%M%S_%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Run already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".cofly-l1-4-", dir=output.parent))
    print(f"Capture workspace: {work}", flush=True)

    task = make_task()
    with BenchJob(args.job_root, TASK_ID, task["title"], output) as job:
        job.stage("加载桥墩场景并核验左侧通路")
        with owned_city_pier(
            task, work, graphics_adapter=args.graphics_adapter, port=args.port,
            startup_timeout=args.startup_timeout, settle_seconds=args.settle_seconds, rpc_timeout=args.rpc_timeout,
        ) as (client, spawn, coordinate_frame):
            probe = probe_pier(client, task, work)
            job.stage("采集三机左侧绕行轨迹")
            capture(client, task, work, spawn)
            shutil.copyfile(work / "airsim-settings.json", work / "episode" / "airsim-settings.json")
            write_json(work / "episode" / "scene.json", {
                "site": task["site"], "map": task["map"], "coordinate_frame": coordinate_frame,
                "spawn_origins_ned_m": spawn, "probe": probe,
            })
        episode = work / "episode"
        job.stage("复核轨迹与视频")
        verify_recording(episode, episode / "start_finish.jpg", require_demo=True)
        job.publish(episode)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
