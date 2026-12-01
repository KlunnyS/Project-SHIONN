import unittest

from models.imitation.visual_memory import BoundedVisualReacquirer, VisualObjectMemory


class VisualObjectMemoryTests(unittest.TestCase):
    def test_visible_object_is_remembered_but_confidence_decays(self):
        memory = VisualObjectMemory(confidence_decay=.5)
        memory.observe("button", .2, .8, category="pressure_button", state="active")
        memory.advance()
        record = memory.get("button")
        self.assertEqual(record.category, "pressure_button")
        self.assertEqual(record.state, "active")
        self.assertFalse(record.visible)
        self.assertAlmostEqual(record.confidence, .4)
        self.assertAlmostEqual(memory.actionable_bearing("button"), .2)

    def test_state_update_preserves_last_visual_evidence(self):
        memory = VisualObjectMemory()
        memory.observe("cube", -.15, .85, state="grounded")
        memory.advance({"mouse_dx": 20})
        record = memory.update_state("cube", "held")
        self.assertEqual(record.state, "held")
        self.assertIsNone(record.bearing)
        self.assertEqual(record.search_direction, -1)
        self.assertEqual(record.last_seen_tick, 0)

    def test_uncalibrated_yaw_invalidates_bearing_and_requests_reacquisition(self):
        memory = VisualObjectMemory()
        memory.observe("cube", -.25, 1.0, state="grounded")
        memory.advance({"mouse_dx": 40})
        record = memory.get("cube")
        self.assertEqual(record.state, "grounded")
        self.assertIsNone(record.bearing)
        self.assertEqual(record.search_direction, -1)
        self.assertTrue(memory.needs_reacquisition("cube"))
        self.assertIsNone(memory.actionable_bearing("cube"))

    def test_uncalibrated_turn_hint_guides_search_back_toward_last_view(self):
        memory = VisualObjectMemory()
        memory.observe("button", .2, .9)
        memory.advance({"mouse_dx": -24})
        reacquirer = BoundedVisualReacquirer(mouse_step=12)
        self.assertEqual(reacquirer.step(memory, "button"), {"mouse_dx": 12})

    def test_calibrated_yaw_updates_relative_bearing_with_uncertainty(self):
        memory = VisualObjectMemory(mouse_dx_to_bearing=.001)
        memory.observe("button", .3, .9)
        memory.advance({"mouse_dx": 50})
        self.assertAlmostEqual(memory.actionable_bearing("button"), .25)
        self.assertGreater(memory.get("button").uncertainty, .02)

    def test_translation_increases_uncertainty_and_eventually_abstains(self):
        memory = VisualObjectMemory(confidence_decay=.8, max_age=5)
        memory.observe("button", .1, .8)
        memory.advance({"move_w": 1})
        self.assertGreater(memory.get("button").uncertainty, .02)
        for _ in range(6):
            memory.advance()
        self.assertIsNone(memory.actionable_bearing("button"))
        self.assertTrue(memory.needs_reacquisition("button"))

    def test_rejects_invalid_observations_and_calibration(self):
        with self.assertRaises(ValueError):
            VisualObjectMemory(mouse_dx_to_bearing=0)
        memory = VisualObjectMemory()
        with self.assertRaises(ValueError):
            memory.observe("cube", float("nan"), .8)
        with self.assertRaises(ValueError):
            memory.observe("cube", .2, 1.1)

    def test_reacquirer_uses_last_direction_then_bounded_stationary_sweep(self):
        memory = VisualObjectMemory(mouse_dx_to_bearing=.001)
        memory.observe("button", .2, 1.0)
        memory.advance({"move_w": 1})
        reacquirer = BoundedVisualReacquirer(max_updates=3, mouse_step=12)
        self.assertEqual(reacquirer.step(memory, "button"), {"mouse_dx": 12})
        memory.advance({"mouse_dx": 12})
        self.assertEqual(reacquirer.step(memory, "button"), {"mouse_dx": 12})
        self.assertEqual(reacquirer.step(memory, "button"), {"mouse_dx": 12})
        self.assertEqual(reacquirer.step(memory, "button"), {})
        self.assertEqual(reacquirer.stop_reason, "target_lost")
        # When bearing is unknown, the same component scans in place.
        blind = BoundedVisualReacquirer(max_updates=2, mouse_step=8)
        self.assertEqual(blind.step(VisualObjectMemory(), "button"), {"mouse_dx": -8})
        self.assertEqual(blind.step(VisualObjectMemory(), "button"), {"mouse_dx": -8})

    def test_visible_observation_resets_reacquisition_budget(self):
        memory = VisualObjectMemory()
        reacquirer = BoundedVisualReacquirer(max_updates=1)
        self.assertEqual(reacquirer.step(memory, "cube"), {"mouse_dx": -32})
        memory.advance({"mouse_dx": 32})
        memory.observe("cube", 0, 1)
        self.assertIsNone(reacquirer.step(memory, "cube"))
        self.assertEqual(reacquirer.updates, 0)


if __name__ == "__main__":
    unittest.main()
