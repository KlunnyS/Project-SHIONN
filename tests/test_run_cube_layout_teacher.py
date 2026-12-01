import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.diagnostics.run_cube_layout_teacher import (
    authorize_development_layout,
    prepare_runner_source,
    GUARD,
)


class CubeLayoutTeacherLauncherTests(unittest.TestCase):
    def test_layout_allowlist_checks_role_status_and_installed_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bsp = root / "layout.bsp"
            script = root / "events.nut"
            bsp.write_bytes(b"compiled candidate")
            script.write_bytes(b"visual event handlers")
            record = {
                "map_name": "layout_dev01",
                "role": "development",
                "status": "compiled_installed_pending_live_validation",
                "installed_bsp": str(bsp),
                "bsp_sha256": hashlib.sha256(bsp.read_bytes()).hexdigest(),
                "event_script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            }
            report = root / "report.json"
            report.write_text(json.dumps({"records": [record]}))
            self.assertTrue(authorize_development_layout(
                "layout_dev01", report_path=report, event_script_path=script
            ))
            record["role"] = "heldout_reserved"
            report.write_text(json.dumps({"records": [record]}))
            self.assertFalse(authorize_development_layout(
                "layout_dev01", report_path=report, event_script_path=script
            ))
            record["role"] = "development"
            record["bsp_sha256"] = "0" * 64
            report.write_text(json.dumps({"records": [record]}))
            self.assertFalse(authorize_development_layout(
                "layout_dev01", report_path=report, event_script_path=script
            ))

    def test_runner_adapter_changes_only_the_specific_map_admission_check(self):
        source = f"before\n{GUARD} or not args.virtual_policy_input)\nafter"
        adapted = prepare_runner_source(source)
        self.assertNotIn(GUARD, adapted)
        self.assertIn("authorize_development_layout(args.map_name)", adapted)
        with self.assertRaisesRegex(RuntimeError, "guard changed"):
            prepare_runner_source("unrecognized runner source")


if __name__ == "__main__":
    unittest.main()
