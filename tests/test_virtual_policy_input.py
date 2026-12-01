from unittest import TestCase
from unittest.mock import Mock, patch

from evdev import ecodes as e

from wrapper import Portal2Controller


class VirtualPolicyInputTests(TestCase):
    def test_virtual_devices_detach_before_menu_while_sequence_owned_mouse_survives(self):
        controller = Portal2Controller(log_file=None)
        mouse = controller.ui = Mock()
        keyboard = controller.policy_keyboard = Mock()
        controller.policy_virtual_keys = {"use": (keyboard, e.KEY_E)}

        result = controller.close_virtual_input_devices(preserve_mouse=True)

        keyboard.close.assert_called_once()
        mouse.close.assert_not_called()
        self.assertIsNone(controller.ui)
        self.assertIsNone(controller.policy_keyboard)
        self.assertEqual(controller.policy_virtual_keys, {})
        self.assertEqual(result["mouse"], "preserved_by_sequence")

    def test_disconnect_closes_socket_even_when_virtual_device_close_fails(self):
        controller = Portal2Controller(log_file=None)
        controller.ui = Mock()
        controller.ui.close.side_effect = OSError("device close failed")
        sock = controller.sock = Mock()

        with self.assertRaisesRegex(RuntimeError, "device close failed"):
            controller.disconnect()

        sock.close.assert_called_once()
        self.assertIsNone(controller.sock)

    def test_stopping_policy_rejects_new_actions_and_explicitly_releases_virtual_keys(self):
        controller = Portal2Controller(log_file=None)
        controller.ui = Mock()
        controller.send_command = Mock(return_value=True)
        keyboard = Mock()
        with patch("evdev.UInput", return_value=keyboard):
            controller.init_virtual_policy_input()

        self.assertTrue(controller.apply_action({"move_w": 1, "use": 1}))
        controller.stop_policy_actions()
        self.assertFalse(controller.apply_action({"move_w": 1, "use": 1}))
        self.assertTrue(controller.clear_replay_inputs())

        self.assertEqual(
            [call.args for call in keyboard.write.call_args_list],
            [(e.EV_KEY, e.KEY_W, 1), (e.EV_KEY, e.KEY_E, 1),
             (e.EV_KEY, e.KEY_W, 0), (e.EV_KEY, e.KEY_A, 0),
             (e.EV_KEY, e.KEY_S, 0), (e.EV_KEY, e.KEY_D, 0),
             (e.EV_KEY, e.KEY_SPACE, 0), (e.EV_KEY, e.KEY_E, 0)],
        )
        self.assertEqual(controller.last_replay_release["virtual_keys"], {
            "move_w": True, "move_a": True, "move_s": True,
            "move_d": True, "jump": True, "use": True,
        })
        controller.disconnect()

    def test_virtual_keys_and_buttons_hold_until_release(self):
        controller = Portal2Controller(log_file=None)
        mouse = controller.ui = Mock()
        keyboard = Mock()
        controller.send_command = Mock()
        with patch("evdev.UInput", return_value=keyboard):
            controller.init_virtual_policy_input()

        action = {"move_w": 1, "use": 1, "fire_left": 1}
        self.assertTrue(controller.apply_action(action))
        self.assertTrue(controller.apply_action(action))
        controller.release_policy_actions()
        self.assertEqual(
            [call.args for call in keyboard.write.call_args_list],
            [(e.EV_KEY, e.KEY_W, 1), (e.EV_KEY, e.KEY_E, 1),
             (e.EV_KEY, e.KEY_W, 0), (e.EV_KEY, e.KEY_E, 0)],
        )
        self.assertEqual(
            [call.args for call in mouse.write.call_args_list],
            [(e.EV_KEY, e.BTN_LEFT, 1), (e.EV_KEY, e.BTN_LEFT, 0)],
        )
        controller.send_command.assert_not_called()
        controller.disconnect()
        keyboard.close.assert_called_once()
        mouse.close.assert_called_once()

    def test_failed_transition_is_retried(self):
        controller = Portal2Controller(log_file=None)
        controller.ui = Mock()
        keyboard = Mock()
        keyboard.write.side_effect = [OSError("device busy"), None]
        with patch("evdev.UInput", return_value=keyboard):
            controller.init_virtual_policy_input()
        self.assertFalse(controller.apply_action({"use": 1}))
        self.assertTrue(controller.apply_action({"use": 1}))
        self.assertEqual(keyboard.write.call_count, 2)
