import unittest

from episode_events import EpisodeEvent, EpisodeEventStream
from score_puzzle_attempt import score


class PuzzleAttemptTests(unittest.TestCase):
    def test_console_event_survives_chunk_boundary(self):
        stream = EpisodeEventStream()
        stream.feed("EVT|puzzle_progress|cube_")
        self.assertIsNone(stream.pop())
        stream.feed("picked_up\n")
        self.assertEqual(stream.pop(), EpisodeEvent("puzzle_progress", "cube_picked_up"))

    def test_requires_ordered_mechanic_before_exit(self):
        pickup, press, release = (
            {"type": "puzzle_progress", "milestone": milestone}
            for milestone in ("cube_picked_up", "button_activated", "button_released")
        )
        goal = {"type": "terminal", "outcome": "goal_reached"}
        for events, expected in (
            ([pickup, press, goal], True),
            ([press, pickup, goal], False),
            ([pickup, press, release, goal], False),
            ([pickup, press, release, press, goal], True),
            ([pickup, press], False),
            ([goal, pickup, press], False),
        ):
            with self.subTest(events=events):
                self.assertEqual(score(events)["mechanic_completed"], expected)
