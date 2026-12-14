import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from playdiffusion.voice_cast import new_cast
from playdiffusion.voice_samples import build_sample, build_samples, suggest_all, suggest_sentences, zip_samples


class VoiceSampleTests(unittest.TestCase):
    rate = 16000

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "conversation.wav"
        self.output = root / "sample.wav"
        self.plan = new_cast({"source": str(self.source), "sentences": {
            "a": ("Hi.", (0, 1)), "b": ("There.", (1, 1.4)),
            "other": ("Hello!", (1.4, 3)), "c": ("Again.", (3, 5)),
            "maybe": ("Hm.", (5, 6)), "short": ("Ah.", (6, 6.2)),
        }}, dict(a="One", b="One", other="Two", c="One", maybe="Uncertain", short="One"))
        audio = (.15 * np.cos(.04 * np.arange(7 * self.rate))).astype("float32")
        # A much louder intervening voice must never enter the sample.
        audio[round(1.4 * self.rate):3 * self.rate] = .9
        self.audio = np.column_stack((audio, .5 * audio))
        sf.write(self.source, self.audio, self.rate, subtype="FLOAT")

    def test_noncontiguous_turns_use_only_selected_audio_in_recording_order(self):
        result = build_sample(self.plan, ["c", "a", "b"], "One", self.output)
        self.assertEqual(result, {"count": 3, "seconds": 3.46})
        samples, rate = sf.read(self.output, dtype="float32")
        self.assertEqual(rate, self.rate)
        self.assertEqual(sf.info(self.output).subtype, "FLOAT")
        self.assertLess(np.abs(samples).max(), .16)
        left, right = round(1.4 * rate), round(1.46 * rate)
        fade = round(.005 * rate)
        np.testing.assert_array_equal(samples[:left - fade], self.audio[:left - fade])
        np.testing.assert_array_equal(samples[right + fade:], self.audio[3 * rate + fade:5 * rate])
        self.assertFalse(samples[left - 1:right + 1].any())
        np.testing.assert_array_equal(sf.read(self.source, dtype="float32")[0], self.audio)

    def test_adjacent_mono_sentences_are_copied_exactly(self):
        sf.write(self.source, self.audio[:, 0], self.rate, subtype="FLOAT")
        build_sample(self.plan, ["b", "a"], "One", self.output)
        np.testing.assert_array_equal(sf.read(self.output, dtype="float32")[0],
                                      self.audio[:round(1.4 * self.rate), 0])

    def test_refuses_to_overwrite_the_recording(self):
        with self.assertRaises(ValueError):
            build_sample(self.plan, ["a"], "One", self.source)
        np.testing.assert_array_equal(sf.read(self.source, dtype="float32")[0], self.audio)

    def test_rejects_stale_mixed_duplicate_and_uncertain_selections(self):
        for speaker, selection in [("One", []), ("One", ["a", "old"]), ("One", ["a", "other"]),
                                   ("One", ["a", "a"]), ("One", ["maybe"]), ("Uncertain", ["maybe"]),
                                   ("Two", ["c"]), ("One", [["a"]])]:
            with self.subTest(speaker=speaker, selection=selection), self.assertRaises(ValueError):
                build_sample(self.plan, selection, speaker, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_spans_and_inaudible_speech(self):
        for span in [(-1, .2), (.5, .8), (2, 20), (1, 1), (1, float("nan"))]:
            self.plan["sentences"]["b"] = ("Bad.", span)
            with self.subTest(span=span), self.assertRaises(ValueError):
                build_sample(self.plan, ["a", "b"], "One", self.output)
        for value in (0., np.nan):
            self.audio[:self.rate] = value
            sf.write(self.source, self.audio, self.rate, subtype="FLOAT")
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_sample(self.plan, ["a"], "One", self.output)

    def test_suggestions_fit_whole_lines_and_budget_for_separators(self):
        self.assertEqual(suggest_sentences(self.plan, "One", 3.46), ["a", "b", "c"])
        self.assertEqual(suggest_sentences(self.plan, "One", 3.05), ["c"])
        self.assertEqual(suggest_sentences(self.plan, "One", 1.4), ["a", "b"])
        self.assertEqual(suggest_sentences(self.plan, "One", 10), ["a", "b", "c"])
        self.assertEqual(suggest_sentences(self.plan, "Two", 1), [])
        self.assertEqual(suggest_sentences(self.plan, "Two", 2), ["other"])
        self.assertEqual(suggest_sentences(self.plan, "Uncertain", None), [])
        self.assertEqual(suggest_sentences(None, "One", 5), [])

    def test_no_extra_pause_when_short_line_connects_two_longer_ones(self):
        self.plan["sentences"]["c"] = ("Again.", (1.4, 3.4))
        self.plan["sentences"].pop("other")
        self.assertEqual(suggest_sentences(self.plan, "One", 3.4), ["a", "b", "c"])

    def test_suggest_all_budgets_are_per_speaker_and_results_keep_transcript_order(self):
        self.assertEqual(suggest_all(self.plan, 2), ["other", "c"])
        self.assertEqual(suggest_all(self.plan, 10), ["a", "b", "other", "c"])
        self.assertEqual(suggest_all(None, 10), [])

    def test_batch_groups_only_checked_lines_in_roster_order(self):
        # Give the intervening second voice its own audible waveform.
        start, stop = round(1.4 * self.rate), 3 * self.rate
        self.audio[start:stop] = .7 * np.sin(.07 * np.arange(stop - start))[:, None]
        sf.write(self.source, self.audio, self.rate, subtype="FLOAT")
        self.plan["speakers"].insert(1, "Unused")
        samples = build_samples(self.plan, ["other", "c", "a"], self.output.parent)
        self.assertEqual(list(samples), ["One", "Two"])
        first, second = samples.values()
        self.assertEqual((first["count"], first["seconds"]), (2, 3.06))
        self.assertEqual((second["count"], second["seconds"]), (1, 1.6))
        self.assertIn("conversation", Path(first["path"]).name)
        self.assertLess(np.abs(sf.read(first["path"])[0]).max(), .16)
        np.testing.assert_array_equal(sf.read(second["path"])[0], self.audio[start:stop])
        one = build_samples(self.plan, ["other"], self.output.parent / "subset")
        self.assertEqual(list(one), ["Two"])
        self.assertEqual(Path(one["Two"]["path"]).name, Path(second["path"]).name)

    def test_batch_rejects_bad_rows_before_writing_any_samples(self):
        directory = self.output.parent / "batch"
        for checked in [[], ["a", "a"], ["a", "old"], ["a", ["b"]], "a", ["a", "maybe"]]:
            with self.subTest(checked=checked), self.assertRaises(ValueError):
                build_samples(self.plan, checked, directory)
        for label in ["Unassigned", "Old speaker", None]:
            self.plan["labels"]["maybe"] = label
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "line 5"):
                build_samples(self.plan, ["a", "maybe"], directory)
        self.assertFalse(directory.exists())

    def test_download_archive_contains_only_the_two_raw_wavs_with_distinct_safe_names(self):
        directory = self.output.parent / "batch"
        first, second = "../../Žofie / 1", r"..\..\Žofie : 1"
        labels = {key: first if key in ("a", "b") else second for key in self.plan["sentences"]}
        plan = dict(self.plan, speakers=[first, second], labels=labels)
        samples = build_samples(plan, ["a", "c"], directory)
        (directory / "preview.wav").write_bytes(b"not a raw sample")
        archive = zip_samples(samples, directory / "samples.zip")
        paths = [Path(row["path"]) for row in samples.values()]
        self.assertEqual(len(set(paths)), 2)
        with ZipFile(archive) as wavs:
            self.assertEqual(wavs.namelist(), [path.name for path in paths])
            for path in paths:
                self.assertEqual(path.parent, directory)
                self.assertIn("Žofie", path.name)
                self.assertNotRegex(path.name, r"[/\\:]|\.\.")
                self.assertEqual(wavs.read(path.name), path.read_bytes())

    def test_archive_rejects_unsafe_or_ambiguous_names(self):
        for samples in [{}, {"a": {"path": r"..\escape.wav"}}, {"a": {"path": "speech.mp3"}},
                        {"a": {"path": "one/x.wav"}, "b": {"path": "two/X.wav"}}]:
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                zip_samples(samples, self.output.parent / "samples.zip")
