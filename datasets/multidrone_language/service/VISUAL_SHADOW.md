> **历史文档（v17/RGB-D，已被新视觉路径取代）**
>
> 2026-10-28 按最新需求，新采集视觉只使用 RGB。当前入口、配置与判定见
> [RGB_VISUAL_TASKS.md](RGB_VISUAL_TASKS.md)。下面的 RGB-D replay/配准说明仅用于
> 复验旧证据，不是 v18 新视觉采集的操作步骤；不要再用下面的 capture 配置启动视觉任务。

# RGB-D visual ingress and static acceptance

This stage connects immutable RGB-D packets to a detector, writes replayable
per-capture diagnostics and overlays, and has no simulator/control client. The
built-in baselines are the saturated-green component detector and native
OpenCV ArUco decoder. Both are narrow diagnostic detectors, not learned or
general-purpose models. A frame cannot establish that a target is physically
static; the test scene must establish that independently. The green detector's
component-fill score is a heuristic, not a probability. Detector implementation,
configuration, labels and runtime identity are recorded; learned weights are
explicitly absent.

Run from the dataset project root:

```sh
python3 tools/visual_shadow_replay.py \
  --packet /path/to/episode/policy/rgbd/00000000 \
  --instruction 'observe the green static marker' \
  --output-root /path/to/new-shadow-output
```

The tool verifies archive hashes, rebuilds the allowlisted policy observation,
uses the packet's latest source timestamp as its replay cutoff, and passes only
RGB plus instruction to the detector. It writes `<output-root>/<capture_id>/`
with `record.json` and per-vehicle `*.overlay.png`. The record hashes the capture configuration and each camera metadata snapshot; deployment identity remains explicitly unbound because the packet has no deployment manifest. These hashes identify recorded inputs but do not certify the camera model or registration. Existing capture output is
never overwritten. Results are marked `shadow_only`; diagnostic RGB-D points are
not calibrated localization, and reference/control outputs remain null/disabled.

This does not certify RGB-D registration, a static UE marker scene, or detector
accuracy. No learned weights/dependencies are installed or assumed. Those are
separate acceptance milestones.

## Static detector acceptance

`verify_static_visual_capture.py` uses manifest schema v2. It requires an
explicit detector, a canonical detector-identity SHA-256, a frozen target-label
set, and a positive or negative annotation for every referenced capture,
camera and target label. ArUco IDs are separate labels, so an ID 0 hit does not
count as an ID 1 hit or absence. Inspect and pin the identity before evaluation:

```sh
python3 tools/verify_static_visual_capture.py \
  --detector aruco-native \
  --aruco-binary /path/to/aruco_marker_detector \
  --print-detector-identity
```

Then run the verifier with `--archive`, `--manifest`, and a new `--report`
path. Use `--detector green-marker` for the green baseline. Numerical
plane/edge/motion checks only report sensor evidence: they never set
`physical_registration_verified`. Visual reference generation remains disabled
unless a separately configured trusted deployment verifier accepts the signed
registration evidence and matching deployment.

## Collection-time integration (collector v17, 2026-10-28)

Vision is now called by the **real `runtime.Collector.run()` packet commit path**,
not only by the replay tools above. The console exposes **静态标记视觉 · 只读诊断**.
The default remains unchanged/off. Enabling it explicitly selects the existing
RGB-D capture profile; it does not add a new calibration procedure or authorize
visual control. The public visual instruction is separate from the flight
instruction, and the flight phases remain unchanged.

The normalized request's `capture` object accepts this explicit fragment:

```json
{
  "profile": "swarmflow_rgbd_visual_v1",
  "rgbd": {
    "depth_min_m": 0.1,
    "depth_max_m": 100,
    "max_timestamp_spread_ns": 0
  },
  "visual": {
    "mode": "shadow_only",
    "detector": "aruco-native",
    "target_id": 0,
    "instruction": "检测公开指定的 ArUco ID 0 标记",
    "sample_every_n_packets": 1,
    "min_confidence": 0.5,
    "min_valid_fraction": 0.8
  }
}
```

These are explicit transport/filter/diagnostic choices, **not independent
acceptance thresholds**. A missing option or an unsupported mode is rejected,
not silently ignored. `target_id` selects one public ID in `DICT_6X6_1000`.
The detector cannot identify arbitrary people, vehicles, buildings, or objects.
It does not create markers in City Sample/Soul City: a frame without the selected
marker produces `not_found`. There are no learned weights to download.

### Runtime and artifacts

1. Before obtaining a simulator client or arming, the collector verifies the
   locally registered native binary SHA-256 and snapshots it into the episode.
   Requests cannot supply executable paths. Detector startup failure rejects the
   collection before arming.
2. After each successful `RGBDArchive.append`, only the committed capture ID is
   submitted to a single bounded vision worker. It has **no simulator client,
   control callback, scene-truth input, or overview input**. The detector receives
   only onboard RGB and the public visual instruction.
3. The worker verifies packet files and constructs the existing allowlisted
   observation. Diagnostic localization consumes existing depth/pose metadata.
   Recorded scene/settings/camera fingerprints identify the inputs, not prove
   their physical calibration. Detector/source/camera changes fail closed.
4. Two pending packet paths are allowed. Overflow, configured sampling skips,
   invalid depth, absence, ambiguity, and processing errors are reported rather
   than silently counted as successful localization. Inference errors do not
   issue any control command or alter the collector's planned trajectory.
5. When collection ends, the simulator is paused and the worker is drained.
   The episode contains:
   - `config/visual/session.json`: detector identity, runtime binding and source hashes;
   - `config/visual/`: detector binary and implementation snapshots;
   - `diagnostics/visual/index.jsonl`: per-packet outcomes, including skips/errors;
   - `diagnostics/visual/records/<capture_id>/record.json` and `DroneN.overlay.png`;
   - `diagnostics/visual/summary.json`, also summarized in `quality_report.json.visual`.

The live console shows counters. Completed samples' review cards link to the
summary, index, frozen detector configuration, latest record, and per-camera
latest overlays. Raw RGB images and executable files remain unavailable through
the artifact HTTP route. Draft/template round-trips retain the visual options.

`visual.healthy` means the selected packets were processed without worker,
queue, or storage errors; **it is not detector accuracy, physical registration,
or dataset acceptance**. `not_found` can be a healthy processing result.
`execution_enabled`, `physical_registration_verified`, and `research_ready`
remain false. The existing qualification verifier is an injection boundary;
no production independent verifier/signature-validation service has been
configured. Research packets are not approved by the old video-only gate.
Frozen automatic-batch catalog/source approvals are not rewritten by this
integration; incompatible snapshots remain rejected.

Verification evidence: `system/validation/visual-collection-ingress-20261028-01/`.
The native smoke there uses **previously captured simulator packets**, not a new
live collection. Collector wiring is additionally exercised with a fake simulator;
its test does not launch UE or fly a vehicle. A fresh, scene-bound collection is
still needed to claim end-to-end live validation.
