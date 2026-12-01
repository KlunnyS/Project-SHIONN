"""Derive the cube-button VMF from SHIONN's existing goal-choice chamber."""

import argparse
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


def make_puzzle(vmf):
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
        block, "cube_standard", "prop_weighted_cube", "192 448 40",
        {"allowfunnel": "1", "NewSkins": "1", "PaintPower": "4"},
        [progress("OnPlayerPickup", "SignalCubePickedUp")],
    ))
    vmf = replace_entity(vmf, "button13331", lambda block: make_prop(
        block, "floor_button_white_intact", "prop_floor_cube_button", "448 448 6",
        {"AcceptsBall": "0"},
        [("OnPressed", "doorexit2-counter", "Add", "1"),
         ("OnUnPressed", "doorexit2-counter", "Subtract", "1"),
         progress("OnPressed", "SignalButtonActivated"),
         progress("OnUnPressed", "SignalButtonReleased")],
    ))
    vmf = replace_entity(vmf, SCRIPT, lambda block: block.replace(
        '"shionn_events.nut shionn_waypoints.nut"', '"shionn_puzzle.nut"'
    ))
    # Drop the exploration markers and retain the existing ready and exit brushes.
    return ENTITY.sub(
        lambda match: "" if re.search(r'SignalWaypoint[AB]\(\)', match[0]) else match[0], vmf
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = make_puzzle(args.source.read_text(encoding="utf-8"))
    with args.output.open("x", encoding="utf-8") as destination:
        destination.write(result)


if __name__ == "__main__":
    main()
