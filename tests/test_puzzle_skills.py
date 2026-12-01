import unittest

from models.imitation.puzzle_skills import PuzzleSkills, PuzzleView


class PuzzleSkillsTests(unittest.TestCase):
    def test_interaction_requires_visual_confirmation_in_both_stages(self):
        policy = PuzzleSkills()
        pickup = PuzzleView(cube_x=.5, holding=False, pickup_ready=True)
        self.assertEqual([policy.step(pickup) for _ in range(3)], [{}, {}, {"use": 1}])
        self.assertEqual(policy.step(PuzzleView(holding=True)), {})
        self.assertEqual(policy.stage, "verify_pickup")
        for _ in range(2):
            policy.step(PuzzleView(holding=True))
        self.assertEqual(policy.stage, "carry")
        placement = PuzzleView(button_x=.5, holding=True, placement_ready=True)
        self.assertEqual([policy.step(placement) for _ in range(3)], [{}, {}, {"use": 1}])
        for _ in range(3):
            self.assertEqual(policy.step(PuzzleView(holding=True, activation_visible=True)), {})
        self.assertEqual(policy.stage, "verify_placement")
        for _ in range(3):
            policy.step(PuzzleView(holding=False, activation_visible=True))
        self.assertEqual(policy.stage, "ready_for_exit")

    def test_uncertain_readiness_stops_forward_and_target_loss_latches(self):
        policy = PuzzleSkills()
        self.assertEqual(policy.step(PuzzleView(cube_x=.5, holding=False, pickup_ready=False)), {"move_w": 1})
        self.assertEqual(policy.step(PuzzleView(cube_x=.5, holding=False)), {})
        self.assertEqual(policy.step(PuzzleView(holding=False)), {})
        self.assertEqual(policy.stop_reason, "target_lost")

    def test_pickup_retries_at_most_once(self):
        policy = PuzzleSkills()
        view = PuzzleView(cube_x=.5, holding=False, pickup_ready=True)
        actions = [policy.step(view) for _ in range(40)]
        self.assertEqual(actions.count({"use": 1}), 2)
        self.assertEqual(policy.stop_reason, "pickup_unconfirmed")

    def test_stall_has_a_forward_limit(self):
        policy = PuzzleSkills()
        view = PuzzleView(cube_x=.5, holding=False, pickup_ready=False, approach_progress=False)
        actions = [policy.step(view) for _ in range(20)]
        self.assertEqual(actions.count({"move_w": 1}), 8)
        self.assertEqual(policy.stop_reason, "stalled_or_forward_budget")

    def test_exit_motion_waits_for_visible_open_door_and_stops_if_lost(self):
        policy = PuzzleSkills()
        policy.stage = "ready_for_exit"
        self.assertEqual(policy.step(PuzzleView(holding=False, exit_x=.5)), {})
        self.assertEqual(policy.step(PuzzleView(holding=False, exit_x=.5, exit_open=True)), {"move_w": 1})
        self.assertEqual(policy.step(PuzzleView(holding=False, exit_x=.5)), {})
        self.assertEqual(policy.stop_reason, "exit_uncertain")
