import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.diagnostics.record_timing_calibration as runner


class TimingCalibrationRunnerTests(unittest.TestCase):
    def test_plan_only_never_creates_files_or_runs_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'unused'
            with patch.object(runner.subprocess,'run') as run,patch('builtins.print'):
                self.assertEqual(runner.main(['--plan-only','--recording-root',str(root)]),0)
            run.assert_not_called();self.assertFalse(root.exists())

    def test_user_run_uses_fresh_paths_and_safe_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(runner.subprocess,'run') as run,patch('builtins.print'):
                run.return_value.returncode=0
                self.assertEqual(runner.main(['--recording-root',tmp]),0)
                self.assertEqual(runner.main(['--recording-root',tmp]),0)
            first,second=[c.args[0] for c in run.call_args_list]
            self.assertNotEqual(first[first.index('--result-file')+1],second[second.index('--result-file')+1])
            self.assertIn('--load-map',first);self.assertIn('--input-timing-trace',first)
            self.assertEqual(first[first.index('--max-seconds')+1],'30')
