import copy
import unittest

from playdiffusion import voice_cast as cast


class CastUpdateTests(unittest.TestCase):
    def setUp(self):
        self.index = {"source": "dialogue.wav", "sentences": {
            "first": ("Hello.", (0, 1)), "reply": ("Hello.", (2, 3)),
            "again": ("Where?", (4, 5)), "last": ("Here.", (6, 7)),
        }}
        self.plan = cast.new_cast(self.index, {
            "first": "Speaker 1", "reply": "Speaker 2", "again": "Speaker 1", "last": "Uncertain",
        })

    def test_auto_names_fill_gaps_and_ignore_case(self):
        plan = cast.new_cast(self.index)
        plan = cast.add_speaker(plan)
        plan = cast.add_speaker(plan, "SPEAKER   3")
        plan = cast.add_speaker(plan, "")
        plan = cast.add_speaker(plan, None)
        self.assertEqual(plan["speakers"], ["Speaker 1", "SPEAKER 3", "Speaker 2", "Speaker 4"])
        self.assertEqual(cast.add_speaker(self.plan)["speakers"][-1], "Speaker 3")

    def test_rename_retains_sentence_identity_order_and_references(self):
        plan, chosen = cast.set_speaker_target(self.plan, [], "Speaker 1", True, "guest.wav", "upload", 0, 0)
        plan["targets"]["Speaker 2"] = (None, (2, 3))
        original = copy.deepcopy(plan)
        updated = cast.rename_speaker(plan, "Speaker 1", "  First   guest ")
        self.assertEqual(plan, original)
        self.assertEqual(updated["speakers"], ["First guest", "Speaker 2"])
        self.assertEqual(updated["labels"], {
            "first": "First guest", "reply": "Speaker 2", "again": "First guest", "last": "Uncertain",
        })
        self.assertEqual(updated["targets"], {"First guest": ("guest.wav", None), "Speaker 2": (None, (2, 3))})
        self.assertEqual(cast.sentence_targets(updated, chosen), cast.sentence_targets(plan, chosen))
        self.assertEqual(updated["sentences"], original["sentences"])
        with self.assertRaisesRegex(ValueError, "changed"):
            cast.check_cast(updated, plan["version"])
        self.assertEqual(cast.add_speaker(updated)["speakers"][-1], "Speaker 1")
        self.assertIs(cast.rename_speaker(updated, "First guest", "First guest"), updated)
        renamed = cast.rename_speaker(updated, "Speaker 2", "SPEAKER 2")
        self.assertEqual(renamed["targets"]["SPEAKER 2"], (None, (2, 3)))

    def test_rename_validation_and_unassigned_slot(self):
        for invalid in ("", " ", None, 42, "  speaker  2 ", "UnCertain", "UNASSIGNED", "x" * 61):
            with self.subTest(name=invalid), self.assertRaises(ValueError):
                cast.rename_speaker(self.plan, "Speaker 1", invalid)
        for unknown in ("Missing", "Uncertain", "Unassigned"):
            with self.subTest(name=unknown), self.assertRaises(ValueError):
                cast.rename_speaker(self.plan, unknown, "New name")
        update = cast.rename_speaker(cast.add_speaker(self.plan), "Speaker 3", "Narrator")
        self.assertEqual(update["speakers"][-1], "Narrator")
        self.assertEqual(update["labels"], self.plan["labels"])
        self.assertEqual(update["targets"], {})

    def test_uncertain_deselects_only_moved_lines_and_can_be_reassigned(self):
        plan, chosen = cast.set_speaker_target(self.plan, ["reply", "last"], "Speaker 1", True,
                                                "guest.wav", "upload", 0, 0)
        updated, chosen = cast.move_lines(plan, chosen, ["again", "last"], "Uncertain")
        self.assertEqual(chosen, ["first", "reply"])
        self.assertEqual(plan["labels"]["again"], "Speaker 1")
        self.assertEqual(updated["labels"]["again"], "Uncertain")
        self.assertEqual(updated["speakers"], plan["speakers"])
        self.assertEqual(updated["targets"], plan["targets"])
        self.assertEqual(cast.sentence_targets(updated, chosen), {(0, 1): ("guest.wav", None)})
        updated, chosen = cast.move_lines(updated, chosen, ["again"], "Speaker 1")
        self.assertEqual(chosen, ["first", "reply", "again"])
        with self.assertRaisesRegex(ValueError, "older"):
            cast.move_lines(updated, chosen, ["missing"], "Uncertain")
        with self.assertRaises(ValueError):
            cast.move_lines(updated, chosen, ["first"], "Missing")
