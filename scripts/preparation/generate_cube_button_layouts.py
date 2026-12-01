"""Generate source-hash-pinned cube-button layout candidates from an existing chamber VMF."""

import argparse
import hashlib
import json
from pathlib import Path
import re

ENTITY = re.compile(r"(?m)^entity\n\{\n.*?^\}", re.S | re.M)
SEP = "\x1b"
SCRIPT = "shionn_event_script"


def connection(output, target, command, parameter):
    return f'\t\t"{output}" "{SEP.join((target, command, parameter, "0", "-1"))}"'


def replace_entity(vmf, name, edit):
    matches = [
        match for match in ENTITY.finditer(vmf)
        if f'\t"targetname" "{name}"\n' in match[0]
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one source entity named {name}")
    match = matches[0]
    return vmf[:match.start()] + edit(match[0]) + vmf[match.end():]


def make_prop(block, instance, classname, origin, fields, outputs):
    if f'\t"file" "instances/p2editor/{instance}.vmf"\n' not in block:
        raise ValueError(f"Expected the {instance} source instance")
    if '"connections"' in block or "\n\tconnections\n" in block:
        raise ValueError(f"Unexpected source wiring on {instance}")
    block = block.replace('"classname" "func_instance"', f'"classname" "{classname}"')
    block = re.sub(r'\n\t"file" "[^"]+"', "", block)
    block = re.sub(r'\n\t"origin" "[^"]+"', f'\n\t"origin" "{origin}"', block)
    properties = "\n".join(f'\t"{key}" "{value}"' for key, value in fields.items())
    wiring = "\n".join(connection(*output) for output in outputs)
    return block.replace("\n\teditor\n", f"\n{properties}\n\tconnections\n\t{{\n{wiring}\n\t}}\n\teditor\n")


def make_puzzle(vmf, *, cube_xy=(192, 448), button_xy=(448, 448)):
    def configure_door(block):
        for previous, replacement in (("$connectioncount 0", "$connectioncount 1"),
                                      ("$start_open 1", "$start_open 0")):
            if block.count(previous) != 1:
                raise ValueError(f"Unexpected exit instance setting for {previous}")
            block = block.replace(previous, replacement)
        return block

    def progress(output, function):
        return output, SCRIPT, "RunScriptCode", f"{function}()"

    vmf = replace_entity(vmf, "doorexit2", configure_door)
    vmf = replace_entity(vmf, "cube12301", lambda block: make_prop(
        block, "cube_standard", "prop_weighted_cube", f"{cube_xy[0]} {cube_xy[1]} 40",
        {"allowfunnel": "1", "NewSkins": "1", "PaintPower": "4"},
        [progress("OnPlayerPickup", "SignalCubePickedUp")],
    ))
    vmf = replace_entity(vmf, "button13331", lambda block: make_prop(
        block, "floor_button_white_intact", "prop_floor_cube_button", f"{button_xy[0]} {button_xy[1]} 6",
        {"AcceptsBall": "0"},
        [("OnPressed", "doorexit2-counter", "Add", "1"),
         ("OnUnPressed", "doorexit2-counter", "Subtract", "1"),
         progress("OnPressed", "SignalButtonActivated"),
         progress("OnUnPressed", "SignalButtonReleased")],
    ))
    vmf = replace_entity(vmf, SCRIPT, lambda block: block.replace(
        '"shionn_events.nut shionn_waypoints.nut"', '"shionn_layout_events.nut"'
    ))
    # Drop the exploration markers and retain the existing ready and exit brushes.
    return ENTITY.sub(
        lambda match: "" if re.search(r'SignalWaypoint[AB]\(\)', match[0]) else match[0], vmf
    )


def load_layout_config(path, source_hash):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema") != "shionn_cube_button_layouts_v1":
        raise ValueError("Unsupported layout configuration schema")
    if config.get("source_sha256") != source_hash:
        raise ValueError("Source VMF hash does not match the layout manifest")
    layouts = config.get("layouts")
    if not isinstance(layouts, list) or not layouts:
        raise ValueError("Layout configuration must contain at least one layout")
    names = set()
    for layout in layouts:
        if not isinstance(layout, dict):
            raise ValueError("Every layout entry must be a JSON object")
        name = layout.get("map_name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name):
            raise ValueError(f"Invalid map_name: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate map_name: {name}")
        names.add(name)
        for key in ("cube_xy", "button_xy"):
            point = layout.get(key)
            if (
                not isinstance(point, list) or len(point) != 2
                or any(type(value) is not int or not 0 <= value <= 640 for value in point)
            ):
                raise ValueError(f"{name}: {key} must be two integer coordinates in [0, 640]")
        cube, button = layout["cube_xy"], layout["button_xy"]
        if (cube[0] - button[0]) ** 2 + (cube[1] - button[1]) ** 2 < 128 ** 2:
            raise ValueError(f"{name}: cube and button centers must be at least 128 units apart")
        if layout.get("role") not in {"development", "heldout_reserved"}:
            raise ValueError(f"{name}: role must be development or heldout_reserved")
    return config


def generate_layouts(source, output_dir, config_path):
    source = Path(source)
    source_text = source.read_text(encoding="utf-8")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    config = load_layout_config(config_path, source_hash)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    collisions = [
        output_dir / f"{layout['map_name']}{suffix}"
        for layout in config["layouts"] for suffix in (".vmf", ".layout.json")
        if (output_dir / f"{layout['map_name']}{suffix}").exists()
    ]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite generated layouts: {collisions[0]}")
    generated = []
    for layout in config["layouts"]:
        name = layout["map_name"]
        vmf = make_puzzle(
            source_text, cube_xy=layout["cube_xy"], button_xy=layout["button_xy"]
        )
        output = output_dir / f"{name}.vmf"
        with output.open("x", encoding="utf-8") as stream:
            stream.write(vmf)
        record = {
            "schema": "shionn_cube_button_layout_record_v1",
            "status": "generated_unvalidated",
            "map_name": name,
            "role": layout["role"],
            "source_path": str(source.resolve()),
            "source_sha256": source_hash,
            "vmf_sha256": hashlib.sha256(vmf.encode("utf-8")).hexdigest(),
            "cube_xy": layout["cube_xy"],
            "button_xy": layout["button_xy"],
            "start_id": layout.get("start_id"),
        }
        sidecar = output_dir / f"{name}.layout.json"
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
        generated.append(record)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--layout-config", type=Path,
        help="Generate a reproducible candidate family from a source-hash-pinned JSON manifest",
    )
    args = parser.parse_args()
    if args.layout_config:
        records = generate_layouts(args.source, args.output, args.layout_config)
        print(json.dumps({"generated": records}, indent=2))
    else:
        result = make_puzzle(args.source.read_text(encoding="utf-8"))
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(result)


if __name__ == "__main__":
    main()
