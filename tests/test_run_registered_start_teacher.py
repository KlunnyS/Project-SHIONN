import types
import unittest
import hashlib
import tempfile
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.diagnostics.run_registered_start_teacher import (
    DEFAULT_RUNNER_START_CONFIG,
    authorize_development_pickup,
    parse_adapter_args,
    redirect_named_start,
    verify_frozen_sources,
)
from run_imitation import parse_args, validate_cube_pickup_start_scope


class RegisteredStartTeacherAdapterTests(unittest.TestCase):
    def test_current_runner_and_start_helper_match_adapter_source_pins(self):
        verify_frozen_sources()

    def test_parse_preserves_runner_args_and_enables_start_hook(self):
        options, args, map_name = parse_adapter_args([
            "--start-config", "starts.json", "--registered-start", "north",
            "--map=shionn_cube_button_v1", "--no-launch", "--max-seconds", "5",
        ])
        self.assertEqual(options.start_config, Path("starts.json"))
        self.assertEqual(options.registered_start, "north")
        self.assertEqual(map_name, "shionn_cube_button_v1")
        self.assertIn("--cube-door-start", args)
        self.assertIn("--no-launch", args)
        self.assertIn("--max-seconds", args)

    def test_existing_start_hook_is_not_duplicated(self):
        _options, args, _map = parse_adapter_args([
            "--registered-start", "north", "--map", "chamber", "--cube-door-start",
        ])
        self.assertEqual(args.count("--cube-door-start"), 1)

    def test_redirect_only_replaces_frozen_hook_lookup(self):
        calls = []
        selected = {"id": "north", "map": "chamber", "config_sha256": "abc"}

        def loader(path, start_id, map_name):
            calls.append((path, start_id, map_name))
            result = {"id": start_id, "map": map_name}
            if Path(path) == Path("starts.json"):
                result["config_sha256"] = "abc"
            return result

        module = types.SimpleNamespace(load_start=loader)
        redirect_named_start(module, "starts.json", "north", "chamber")
        from_adapter = module.load_start(
            DEFAULT_RUNNER_START_CONFIG, "cube_closed_door_v2", "chamber"
        )
        from_other_call = module.load_start(Path("other.json"), "south", "chamber")
        self.assertEqual(from_adapter, selected)
        self.assertEqual(from_other_call, {"id": "south", "map": "chamber"})
        self.assertEqual(calls, [
            (Path("starts.json"), "north", "chamber"),
            (Path("other.json"), "south", "chamber"),
        ])

    def test_missing_map_is_rejected(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_adapter_args(["--registered-start", "north"])

    def test_duplicate_map_forms_are_rejected_before_authorization(self):
        for runner_args in (
            ["--map", "shionn_cube_button_v1", "--map", "other"],
            ["--map=shionn_cube_button_v1", "--map=other"],
            ["--map", "shionn_cube_button_v1", "--map=other"],
        ):
            with self.subTest(runner_args=runner_args), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit):
                parse_adapter_args([
                    "--registered-start", "north", *runner_args,
                ])

    def test_development_pickup_requires_explicit_bounded_runner_scope(self):
        options, args, map_name = parse_adapter_args([
            "--registered-start", "north", "--allow-development-pickup",
            "--map", "shionn_cube_button_v1", "--max-seconds", "20",
            "--cube-approach", "detector.pt", "--cube-sustained",
            "--cube-pickup-aim", "--cube-close-in", "--cube-autonomous-pickup",
        ])
        self.assertTrue(options.allow_development_pickup)
        selected = {
            "eligibility": "development_pending",
            "map_bsp_sha256": hashlib.sha256(b"map bytes").hexdigest(),
        }
        with tempfile.TemporaryDirectory() as directory:
            bsp = Path(directory) / "shionn_cube_button_v1.bsp"
            bsp.write_bytes(b"map bytes")
            authorize_development_pickup(options, args, map_name, selected, bsp)
        self.assertNotIn("--cube-registered-start-pickup", args)

    def test_development_pickup_requires_bsp_pin_and_matching_map(self):
        options = SimpleNamespace(allow_development_pickup=True)
        args = [
            "--map", "shionn_cube_button_v1", "--max-seconds", "20", "--cube-approach", "x.pt",
            "--cube-sustained", "--cube-pickup-aim", "--cube-close-in",
            "--cube-autonomous-pickup",
        ]
        with tempfile.TemporaryDirectory() as directory:
            bsp = Path(directory) / "shionn_cube_button_v1.bsp"
            bsp.write_bytes(b"different map")
            with self.assertRaisesRegex(ValueError, "BSP-pinned"):
                authorize_development_pickup(options, args, "shionn_cube_button_v1", {"eligibility": "development_pending"}, bsp)
            with self.assertRaisesRegex(ValueError, "does not match"):
                authorize_development_pickup(
                    options, args, "shionn_cube_button_v1",
                    {"eligibility": "development_pending", "map_bsp_sha256": hashlib.sha256(b"expected").hexdigest()},
                    bsp,
                )

    def test_development_pickup_rejects_placement_and_unbounded_runs(self):
        options = SimpleNamespace(allow_development_pickup=True)
        flags = [
            "--map", "shionn_cube_button_v1", "--max-seconds", "20", "--cube-approach", "x.pt",
            "--cube-sustained", "--cube-pickup-aim", "--cube-close-in",
            "--cube-autonomous-pickup",
        ]
        selected = {"eligibility": "development_pending", "map_bsp_sha256": "0" * 64}
        with tempfile.TemporaryDirectory() as directory:
            bsp = Path(directory) / "shionn_cube_button_v1.bsp"
            bsp.write_bytes(b"map")
            selected["map_bsp_sha256"] = hashlib.sha256(b"map").hexdigest()
            unbounded = flags.copy()
            unbounded[3] = "46"
            with self.assertRaisesRegex(ValueError, "45"):
                authorize_development_pickup(options, unbounded, "shionn_cube_button_v1", selected, bsp)
            equals_form = flags.copy()
            max_index = equals_form.index("--max-seconds")
            equals_form[max_index : max_index + 2] = ["--max-seconds=20"]
            equals_form.extend(["--max-seconds", "46"])
            for duplicate in (
                flags + ["--max-seconds", "46"],
                equals_form,
            ):
                with self.subTest(duplicate=duplicate), self.assertRaisesRegex(
                    ValueError, "exactly one"
                ):
                    authorize_development_pickup(
                        options, duplicate, "shionn_cube_button_v1", selected, bsp
                    )
            with self.assertRaisesRegex(ValueError, "does not permit"):
                authorize_development_pickup(
                    options, flags + ["--cube-place"], "shionn_cube_button_v1", selected, bsp
                )

    def test_development_pickup_is_restricted_to_authorized_pilot_map(self):
        options = SimpleNamespace(allow_development_pickup=True)
        with self.assertRaisesRegex(ValueError, "authorized only"):
            authorize_development_pickup(
                options, [], "unapproved_map",
                {"eligibility": "development_pending", "map_bsp_sha256": "0" * 64},
                Path("unused.bsp"),
            )

    def test_runner_keeps_registered_pickup_guarded_by_adapter_opt_in(self):
        base = dict(
            cube_door_start=True, cube_close_in=True, cube_sustained=True,
            cube_pickup_aim=True,
            cube_autonomous_pickup=True, cube_place=False, cube_staged_contact=False,
            cube_button_loss_probe=False, cube_target_loss_probe=False,
            cube_verify_exit=None, cube_traverse_exit=False,
        )
        with self.assertRaisesRegex(ValueError, "original spawn"):
            validate_cube_pickup_start_scope(SimpleNamespace(**base))
        base["cube_door_start"] = False
        validate_cube_pickup_start_scope(SimpleNamespace(**base))
        base["cube_door_start"] = True
        validate_cube_pickup_start_scope(SimpleNamespace(**base), registered_start_authorized=True)
        base["cube_close_in"] = False
        with self.assertRaisesRegex(ValueError, "requires close-in"):
            validate_cube_pickup_start_scope(
                SimpleNamespace(**base), registered_start_authorized=True
            )

    def test_runner_has_no_cli_bypass_for_registered_pickup_authorization(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--cube-registered-start-pickup"])

    def test_runner_rejects_abbreviated_scope_options(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--max=100"])


if __name__ == "__main__":
    unittest.main()
