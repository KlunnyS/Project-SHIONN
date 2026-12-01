import unittest
from unittest.mock import patch

import wrapper


class PortalLaunchTests(unittest.TestCase):
    @patch("wrapper.time.sleep")
    @patch("wrapper.time.monotonic", side_effect=[0.0, 0.0, 1.0])
    @patch("wrapper.netconsole_available", side_effect=[False, True])
    @patch("wrapper.subprocess.Popen")
    def test_launch_waits_for_netconsole_not_process_detection(
        self, popen, available, monotonic, sleep
    ):
        self.assertTrue(wrapper.launch_game(port=8123, startup_timeout=5))
        popen.assert_called_once_with(
            ["steam", "-applaunch", "620", "-netconport", "8123"]
        )
        self.assertEqual(available.call_count, 2)
        sleep.assert_called_once_with(1)

    @patch("wrapper.time.sleep")
    @patch("wrapper.time.monotonic", side_effect=[0.0, 0.0, 2.0])
    @patch("wrapper.netconsole_available", return_value=False)
    @patch("wrapper.subprocess.Popen")
    def test_launch_fails_if_port_never_opens(
        self, popen, available, monotonic, sleep
    ):
        self.assertFalse(wrapper.launch_game(port=8123, startup_timeout=1))
        available.assert_called_once_with(8123)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
