import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.preparation.generate_cube_button_layouts import generate_layouts, load_layout_config, make_puzzle


def source_vmf():
    def entity(name, file, origin, extra=""):
        return (
            "entity\n{\n"
            '\t"classname" "func_instance"\n'
            f'\t"file" "instances/p2editor/{file}.vmf"\n'
            f'\t"targetname" "{name}"\n'
            f'\t"origin" "{origin}"\n'
            f"{extra}\n"
            "\teditor\n\t{\n\t}\n}\n"
        )
    return "".join((
        entity("doorexit2", "door_exit_2", "320 704 0",
               '\t"$connectioncount 0" "1"\n\t"$start_open 1" "1"'),
        entity("cube12301", "cube_standard", "192 448 64"),
        entity("button13331", "floor_button_white_intact", "448 448 64"),
        entity("shionn_event_script", "logic_script", "40 8 443",
               '\t"vscripts" "shionn_events.nut shionn_waypoints.nut"'),
    ))


class PrepareCubeButtonMapTests(unittest.TestCase):
    def test_parameterized_transformation_keeps_interaction_wiring(self):
        output = make_puzzle(source_vmf(), cube_xy=(320, 320), button_xy=(192, 576))
        self.assertIn('"origin" "320 320 40"', output)
        self.assertIn('"origin" "192 576 6"', output)
        self.assertIn('"classname" "prop_weighted_cube"', output)
        self.assertIn('SignalButtonActivated()', output)
        self.assertIn('"$start_open 0" "1"', output)
        self.assertIn('"vscripts" "shionn_layout_events.nut"', output)

    def test_manifest_requires_source_identity_and_separated_objects(self):
        source_hash = hashlib.sha256(b"source").hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "layouts.json"
            config = {
                "schema": "shionn_cube_button_layouts_v1",
                "source_sha256": source_hash,
                "layouts": [{"map_name": "layout_dev01", "role": "development",
                             "cube_xy": [192, 448], "button_xy": [448, 448]}],
            }
            path.write_text(json.dumps(config))
            self.assertEqual(load_layout_config(path, source_hash), config)
            config["layouts"][0]["button_xy"] = [256, 448]
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "at least 128"):
                load_layout_config(path, source_hash)
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                load_layout_config(path, "0" * 64)

    def test_generation_emits_hash_pinned_unvalidated_records_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.vmf"
            source.write_text(source_vmf())
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            config = root / "layouts.json"
            config.write_text(json.dumps({
                "schema": "shionn_cube_button_layouts_v1",
                "source_sha256": digest,
                "layouts": [{"map_name": "layout_dev01", "role": "development",
                             "cube_xy": [192, 448], "button_xy": [448, 448]}],
            }))
            out = root / "generated"
            records = generate_layouts(source, out, config)
            self.assertEqual(records[0]["status"], "generated_unvalidated")
            self.assertTrue((out / "layout_dev01.vmf").is_file())
            sidecar = json.loads((out / "layout_dev01.layout.json").read_text())
            self.assertEqual(sidecar["vmf_sha256"], records[0]["vmf_sha256"])
            with self.assertRaises(FileExistsError):
                generate_layouts(source, out, config)


if __name__ == "__main__":
    unittest.main()
