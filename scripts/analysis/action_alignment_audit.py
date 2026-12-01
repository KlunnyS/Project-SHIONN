"""Read-only, bounded action/observation timeline; never selects training labels."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import statistics
from pathlib import Path

import cv2
import numpy as np

from scripts.analysis.analyze_recording_timing import summarize_rows
from models.imitation.visual_targets import sha256

OFFSETS = (0, 1, 2)
KEYS = (
    "move_w",
    "move_a",
    "move_s",
    "move_d",
    "jump",
    "use",
    "fire_left",
    "fire_right",
)


def candidate_index(rows, frame, offset):
    """Positive k means image[t] -> action[t+k], never the previous label.

    No padding/wrapping, discard crossing or episode/session crossing is allowed.
    Each CLI episode is loaded independently; identity checks also protect callers
    supplying multiple logical segments in a synthetic trace.
    """
    if offset not in OFFSETS or not 0 <= frame < len(rows):
        raise ValueError("Invalid frame or candidate offset")
    target = frame + offset
    if target >= len(rows):
        return None
    for i in range(frame, target + 1):
        if (
            int(rows[i]["frame_idx"]) != int(rows[frame]["frame_idx"]) + i - frame
            or rows[i]["input_discard_count"] != rows[frame]["input_discard_count"]
            or any(
                rows[i].get(k) != rows[frame].get(k)
                for k in ("episode_id", "session_id")
            )
        ):
            return None
    return target


def timing_candidates(rows):
    """Bracket interval ownership using snapshot call bounds, not exposure time."""
    result = {}
    for offset in OFFSETS:
        values = []
        for t, observation in enumerate(rows):
            j = candidate_index(rows, t, offset)
            if j is None or j == 0 or candidate_index(rows, j - 1, 1) != j:
                continue
            previous, target = rows[j - 1], rows[j]
            received = float(observation["frame_received_monotonic"])
            sampled = float(observation["frame_sampled_monotonic"])
            values.append(
                {
                    "observation_row": t,
                    "target_row": j,
                    "possible_mouse_interval_relative_to_image_receipt_ms": [
                        1000
                        * (
                            float(previous["input_snapshot_started_monotonic"])
                            - received
                        ),
                        1000
                        * (
                            float(target["input_snapshot_finished_monotonic"])
                            - received
                        ),
                    ],
                    "possible_mouse_interval_relative_to_observation_sample_ms": [
                        1000
                        * (
                            float(previous["input_snapshot_started_monotonic"])
                            - sampled
                        ),
                        1000
                        * (
                            float(target["input_snapshot_finished_monotonic"]) - sampled
                        ),
                    ],
                    "certain_mouse_interval_relative_to_observation_sample_ms": [
                        1000
                        * (
                            float(previous["input_snapshot_finished_monotonic"])
                            - sampled
                        ),
                        1000
                        * (float(target["input_snapshot_started_monotonic"]) - sampled),
                    ],
                }
            )
        result[str(offset)] = {
            "available_intervals": len(values),
            "median_possible_interval_start_ms": statistics.median(
                v["possible_mouse_interval_relative_to_observation_sample_ms"][0]
                for v in values
            )
            if values
            else None,
            "median_possible_interval_end_ms": statistics.median(
                v["possible_mouse_interval_relative_to_observation_sample_ms"][1]
                for v in values
            )
            if values
            else None,
            "median_possible_interval_start_after_receipt_ms": statistics.median(
                v["possible_mouse_interval_relative_to_image_receipt_ms"][0]
                for v in values
            )
            if values
            else None,
            "median_possible_interval_end_after_receipt_ms": statistics.median(
                v["possible_mouse_interval_relative_to_image_receipt_ms"][1]
                for v in values
            )
            if values
            else None,
            "fully_after_receipt_intervals": sum(
                v["possible_mouse_interval_relative_to_image_receipt_ms"][0] >= 0
                for v in values
            ),
            "fully_after_sample_intervals": sum(
                v["possible_mouse_interval_relative_to_observation_sample_ms"][0] >= 0
                for v in values
            ),
            "fully_before_sample_intervals": sum(
                v["possible_mouse_interval_relative_to_observation_sample_ms"][1] <= 0
                for v in values
            ),
            "intervals": values,
        }
    return result


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def consecutive_image_pair(rows, first, second):
    """IDs count delivered camera images; reused/skipped pairs confound motion lag."""
    a, b = rows[first].get('frame_id'), rows[second].get('frame_id')
    return False if a is None or b is None else int(b) == int(a) + 1


def motion_comparisons(rows, motion):
    # Identical observation cohort for all candidate offsets. Motion into t is a
    # response proxy; its correlation with a future label is NOT causality proof.
    common = [
        t
        for t in range(1, len(rows))
        if all(candidate_index(rows, t, k) is not None for k in OFFSETS)
        and candidate_index(rows, t - 1, 1) == t
        and consecutive_image_pair(rows, t - 1, t)
    ]
    candidates = {
        str(k): {
            "common_observation_rows": len(common),
            "incoming_horizontal_flow_vs_mouse_dx_correlation": correlation(
                [-motion[t][0] for t in common],
                [float(rows[t + k]["mouse_dx"]) for t in common],
            ),
            "incoming_flow_magnitude_vs_W_correlation": correlation(
                [motion[t][2] for t in common],
                [int(rows[t + k]["move_w"]) for t in common],
            ),
        }
        for k in OFFSETS
    }
    # A separate direction of comparison: input at t -> motion at t+lag.
    # Isolate no-keyboard horizontal motion on a fixed cohort across lags 0..4.
    cohort = [
        t
        for t in range(1, len(rows) - 4)
        if all(candidate_index(rows, t, k) is not None for k in OFFSETS)
        and all(
            rows[q]["input_discard_count"] == rows[t]["input_discard_count"]
            and not any(int(rows[q].get(key, 0)) for key in (*KEYS, "crouch"))
            and all(candidate_index(rows, r, 1) == r + 1 and consecutive_image_pair(rows, r, r + 1) for r in range(t - 1, t + 4))
            and abs(float(rows[q]["mouse_dy"])) < 5
            for q in range(t - 1, t + 5)
        )
    ]
    response = {
        str(lag): {
            "common_input_rows": len(cohort),
            "input_dx_vs_later_horizontal_motion_correlation": correlation(
                [float(rows[t]["mouse_dx"]) for t in cohort],
                [-motion[t + lag][0] for t in cohort],
            ),
        }
        for lag in range(5)
    }
    return {
        "candidate_label_correlations_response_proxy_only": candidates,
        "input_to_visible_response_lag_rows": response,
    }


def validate_trace(rows):
    timing = summarize_rows(rows)
    for previous, current in zip(rows, rows[1:]):
        if float(current["frame_sampled_monotonic"]) <= float(
            previous["frame_sampled_monotonic"]
        ):
            raise ValueError("Nonincreasing sample time")
        if float(current["frame_received_monotonic"]) < float(
            previous["frame_received_monotonic"]
        ):
            raise ValueError("Backwards frame receipt time")
    for row in rows:
        for key in (*KEYS, "mouse_dx", "mouse_dy", "crouch"):
            value = float(row.get(key, 0))
            if not math.isfinite(value) or (
                key in (*KEYS, "crouch") and value not in (0, 1)
            ):
                raise ValueError("Invalid action")
    return timing


def live_latency_summary(records):
    ticks = [
        r
        for r in records
        if r.get("type") == "tick" and r.get("action_applied") is True
    ]
    groups = {"all_applied": ticks, "after_first_three_applied": ticks[3:]}
    result = {}
    for name, selected in groups.items():
        delays = []
        ages = []
        missing = 0
        for tick in selected:
            timing = tick.get("frame_timing", {})
            values = [
                timing.get("sampled_monotonic"),
                timing.get("received_monotonic"),
                tick.get("action_started_monotonic"),
            ]
            if any(v is None for v in values):
                missing += 1
                continue
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise ValueError("Invalid live timestamp")
            sampled, received, submitted = values
            if submitted < sampled or sampled < received:
                raise ValueError("Invalid live timestamp order")
            delays.append(1000 * (submitted - sampled))
            ages.append(1000 * (submitted - received))

        def stats(values):
            return (
                dict(
                    zip(
                        ("median", "p95", "maximum"),
                        map(float, np.percentile(values, [50, 95, 100])),
                    )
                )
                if values
                else None
            )

        result[name] = {
            "applied_ticks": len(selected),
            "missing_timestamps": missing,
            "sample_to_submission_ms": stats(delays),
            "receipt_to_submission_ms": stats(ages),
        }
    return result


def analyze_episode(episode, max_rows):
    csv_path, video_path = episode / "actions.csv", episode / "video.mp4"
    if csv_path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("CSV exceeds 8 MiB diagnostic bound")
    rows = []
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
            if len(rows) > max_rows:
                raise ValueError("Episode exceeds row budget; no silent truncation")
    if len(rows) < 3:
        raise ValueError("At least three frames required for candidate comparison")
    timing = validate_trace(rows)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video_path))
    previous = None
    motion = []
    images = []
    try:
        for _ in rows:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video shorter than actions")
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if previous is None:
                motion.append([0.0, 0.0, 0.0])
            else:
                field = cv2.calcOpticalFlowFarneback(
                    previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )[20:150, 30:290]
                median = np.median(field.reshape(-1, 2), axis=0)
                motion.append(
                    [
                        float(median[0]),
                        float(median[1]),
                        float(np.mean(np.linalg.norm(field, axis=2))),
                    ]
                )
            previous = gray
            ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 55])
            if not ok:
                raise ValueError("Thumbnail encoding failed")
            images.append(base64.b64encode(jpeg).decode())
        if cap.read()[0]:
            raise ValueError("Video longer than actions")
    finally:
        cap.release()
    transitions = []
    for i in range(1, len(rows)):
        if candidate_index(rows, i - 1, 1) != i:
            continue
        previous, current = rows[i - 1], rows[i]
        changes = []
        for key in ("move_w",):
            if current[key] != previous[key]:
                changes.append("W press/latched" if int(current[key]) else "W release")
        for axis in ("mouse_dx", "mouse_dy"):
            a, b = float(previous[axis]), float(current[axis])
            if abs(a) < 5 <= abs(b):
                changes.append(axis + " onset >=5")
            elif abs(a) >= 5 > abs(b):
                changes.append(axis + " stopping <5")
            elif a * b < 0:
                changes.append(axis + " reversal")
        if changes:
            transitions.append({"row": i, "changes": changes})
    report = {
        "episode": str(episode.resolve()),
        "actions_sha256": sha256(csv_path),
        "video_sha256": sha256(video_path),
        "rows": len(rows),
        "timing": timing,
        "candidate_intervals": timing_candidates(rows),
        "comparisons": motion_comparisons(rows, motion),
        "action_change_boundaries": transitions,
    }
    payload = {"report": report, "rows": rows, "motion": motion, "images": images}
    return report, payload


PAGE = """<!doctype html><meta charset="utf-8"><title>SHIONN action alignment</title>
<style>body{font:15px system-ui;margin:24px;background:#fafafa;color:#18202b}canvas{width:100%;border:1px solid #ccd}pre{white-space:pre-wrap}img{width:640px;max-width:100%;image-rendering:auto}input{width:100%}</style>
<h1>Read-only action alignment diagnostic</h1><p>+k means image[t] paired with action[t+k]. No labels are changed. Receipt is not exposure; optical flow is not engine yaw or causal target evidence. Blue: dx counts; green: W; orange: negative incoming flow x. Each trace has its own normalized scale. Gray: action-change boundaries; red: selected frame.</p>
<select id="episode"></select><canvas id="plot" width="1400" height="300"></canvas>
<input id="slider" type="range" min="0" value="0"><img id="frame"><pre id="detail"></pre>
<script>const data=PAYLOAD;
const select=document.getElementById('episode'),slider=document.getElementById('slider'),canvas=document.getElementById('plot');
data.forEach((d,i)=>{let o=document.createElement('option');o.value=i;o.textContent=d.report.episode;select.append(o)});
function render(){let d=data[+select.value],n=d.rows.length;slider.max=n-1;let t=Math.min(+slider.value,n-1),r=d.rows[t],ctx=canvas.getContext('2d');ctx.clearRect(0,0,1400,300);
for(let v of d.report.action_change_boundaries){ctx.strokeStyle='#ddd';ctx.beginPath();ctx.moveTo(v.row/(n-1)*1400,0);ctx.lineTo(v.row/(n-1)*1400,300);ctx.stroke()}
let traces=[d.rows.map(r=>+r.mouse_dx),d.rows.map(r=>+r.move_w),d.motion.map(v=>-v[0])];traces.forEach((v,k)=>{let scale=Math.max(1e-6,...v.map(Math.abs));ctx.strokeStyle=['#2466cb','#168047','#d87617'][k];ctx.beginPath();v.forEach((y,i)=>{let x=i/(n-1)*1400,z=k*100+50-y/scale*40;i?ctx.lineTo(x,z):ctx.moveTo(x,z)});ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.fillText(['dx','W','-flow x'][k]+' max abs '+scale.toFixed(3),8,k*100+12)});
ctx.strokeStyle='red';ctx.beginPath();ctx.moveTo(t/(n-1)*1400,0);ctx.lineTo(t/(n-1)*1400,300);ctx.stroke();document.getElementById('frame').src='data:image/jpeg;base64,'+d.images[t];
let candidates={};[0,1,2].forEach(k=>{let v=d.report.candidate_intervals[k].intervals.find(x=>x.observation_row===t);candidates['+'+k]=v?{...v,action:d.rows[v.target_row]}:'Unavailable: episode/reset boundary or unknown first interval'});
document.getElementById('detail').textContent=JSON.stringify({row:t,frame_id:r.frame_id,received:r.frame_received_monotonic,sampled:r.frame_sampled_monotonic,snapshot:[r.input_snapshot_started_monotonic,r.input_snapshot_finished_monotonic],incoming_flow_proxy:d.motion[t],boundaries:d.report.action_change_boundaries.filter(x=>x.row===t),candidates},null,2)}
slider.oninput=render;select.onchange=()=>{slider.value=0;render()};render();</script>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, action="append", default=[])
    parser.add_argument("--max-rows", type=int, default=1500)
    args = parser.parse_args()
    if not 1 <= len(args.episode) <= 8 or not 3 <= args.max_rows <= 2000:
        raise ValueError("Bound: 1..8 episodes, 3..2000 rows each")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if len(args.attempt) > 8:
        raise ValueError("At most eight live logs")
    live = []
    for path in args.attempt:
        if path.stat().st_size > 40 * 1024 * 1024:
            raise ValueError("Live log exceeds 40 MiB bound")
        records = []
        with path.open() as handle:
            for line in handle:
                records.append(json.loads(line))
                if len(records) > 10000:
                    raise ValueError("Live record bound exceeded")
        live.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "latency": live_latency_summary(records),
            }
        )
    reports = []
    payload = []
    for episode in args.episode:
        report, item = analyze_episode(episode, args.max_rows)
        reports.append(report)
        payload.append(item)
    output = {
        "schema": "shionn_action_alignment_diagnostic_v1",
        "offset_definition": "image[t] -> action[t+k]",
        "selected_training_offset": None,
        "live_submission_latency": live,
        "episodes": reports,
        "limitations": [
            "No exact hardware event, render exposure or human perception timestamps",
            "Optical flow measures incoming scene displacement, not intended future action",
            "Keyboard held-or-latched labels are not instantaneous press/release times",
            "No training, membership, cache or source-data changes",
        ],
    }
    if any(
        args.output_dir.resolve().is_relative_to(ep.resolve()) for ep in args.episode
    ):
        raise ValueError("Diagnostic output must stay outside source recordings")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "report.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    (args.output_dir / "timeline.html").write_text(PAGE.replace("PAYLOAD", encoded))
    print(
        json.dumps(
            {
                "episodes": len(reports),
                "output": str(args.output_dir),
                "selected_offset": None,
            }
        )
    )


if __name__ == "__main__":
    main()
