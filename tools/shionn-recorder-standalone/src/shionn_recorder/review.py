"""Local video and synchronized action review with no external dependencies."""

import csv
from html import escape
import json
from pathlib import Path
from urllib.parse import quote
import os

from .review_puzzle_capture import review_episode
from .validation import validate


def build_review(episode: Path, output: Path) -> dict:
    report = validate(episode)
    data = {"validation": report}
    metadata = episode / "metadata.json"
    if metadata.is_file():
        data["metadata"] = json.loads(metadata.read_text())
    events = episode / "events.json"
    if events.is_file():
        data["events"] = json.loads(events.read_text())
    if data.get("metadata", {}).get("puzzle_events"):
        try:
            data["puzzle_review"] = review_episode(episode)
        except (KeyError, OSError, ValueError, TypeError) as error:
            data["puzzle_review_error"] = str(error)
    actions = episode / "actions.csv"
    rows = []
    if actions.is_file():
        with actions.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    fps = data.get("metadata", {}).get("capture_config", {}).get("fps") or 24
    capture = quote(os.path.relpath(episode.resolve() / "video.mp4", output.resolve().parent))
    payload = json.dumps(rows, ensure_ascii=True).replace("<", "\\u003c")
    details = escape(json.dumps(data, indent=2))
    with output.open("x", encoding="utf-8") as handle:
        handle.write(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SHIONN recording review</title>
<style>
body{{font:16px system-ui;margin:2rem auto;max-width:78rem;padding:0 1rem}}
main{{display:grid;grid-template-columns:2fr 1fr;gap:1rem}}
video{{width:100%;background:#222}} pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
@media(max-width:700px){{main{{grid-template-columns:1fr}}}}
</style>
<h1>{escape(episode.name)}</h1>
<main><video controls preload="metadata" src="{capture}"></video>
<section><h2>Matched action</h2><pre id="action"></pre></section></main>
<h2>Capture, validation and events</h2><pre>{details}</pre>
<script type="application/json" id="rows">{payload}</script>
<script>
const video = document.querySelector("video");
const action = document.getElementById("action");
const rows = JSON.parse(document.getElementById("rows").textContent);
const fps = {float(fps)!r};
function update() {{
  const frame = Math.min(rows.length - 1, Math.max(0, Math.floor(video.currentTime * fps)));
  action.textContent = rows.length ? JSON.stringify(rows[frame], null, 2) : "No action rows";
}}
video.addEventListener("timeupdate", update);
video.addEventListener("seeked", update);
if (video.requestVideoFrameCallback) {{
  const tick = () => {{ update(); video.requestVideoFrameCallback(tick); }};
  video.requestVideoFrameCallback(tick);
}}
update();
</script></html>
""")
    return report
