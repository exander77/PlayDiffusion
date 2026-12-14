import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from playdiffusion import sample_table, voice_cast
from playdiffusion.voice_reference import prepare_reference
from playdiffusion.voice_workflow import _reference_target


@unittest.skipUnless(importlib.util.find_spec("gradio"), "requires demo dependencies")
class SampleEditorTests(unittest.TestCase):
    def setUp(self):
        from playdiffusion import sample_editor, voice_editor
        self.ui, self.editor = sample_editor, voice_editor
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = str(self.root / "Dialogue.wav")
        sf.write(self.path, .2 * np.sin(.1 * np.arange(16 * 16000)), 16000)
        self.plan = voice_cast.new_cast(dict(source=self.path, text="A B C", words=[], sentences={
            "a": ("First.", (0, 6)), "b": ("Second.", (6, 9)), "c": ("Third.", (9, 15)),
        }), {"a": "One", "b": "Two", "c": "One"})
        self.plan.update(roster_id="source", targets={"One": ("another.wav", None)})
        self.rows = sample_table.render(self.plan, ["a", "b", "c"])[0]

        def cache(path):
            cached = self.root / Path(path).name
            cached.write_bytes(Path(path).read_bytes())
            return str(cached)

        self.enterContext(patch.object(self.ui, "_cache", cache))

    def test_copy_transfers_all_assigned_checked_lines_and_no_targets(self):
        _, _, _, plan, rows, *_ = self.ui.copy_source(self.path, self.plan, self.rows)
        self.assertNotEqual(plan["roster_id"], "source")
        self.assertNotEqual(plan["version"], self.plan["version"])
        self.assertEqual(plan["targets"], {})
        self.assertEqual(self.editor.read_lines(plan, rows)[1], ["a", "b", "c"])
        self.plan["labels"]["b"] = self.editor.UNCERTAIN
        mixed = self.editor._sentence_table(self.plan, ["a", "b"])[0]
        _, _, _, plan, rows, *_ = self.ui.copy_source(self.path, self.plan, mixed)
        self.assertEqual(self.editor.read_lines(plan, rows)[1], ["a"])
        self.assertIsNone(self.ui.copy_source("new.wav", self.plan, mixed)[3])

    def test_suggest_preserves_other_speakers_and_suggest_all_limits_each_independently(self):
        for action, speaker in [("suggest", "One"), ("suggest-all", None)]:
            plan, rows, *_ = self.ui.edit(action, self.plan, self.rows, speaker, "", "cosyvoice")
            self.assertEqual(self.editor.read_lines(plan, rows)[1], ["a", "b"])

    def test_each_raw_download_survives_the_model_limit_and_can_be_an_independent_target(self):

        def preview(raw, interval, backend, trim):
            return prepare_reference(raw, self.root / "prepared.wav", limit=10, skip_silence=trim)

        batch = self.ui.assemble(self.plan, self.rows, self.path)
        _, choice, archive, message, _ = self.ui.publish_samples(batch, self.path, self.rows)
        self.assertIn("2 voice samples", message)
        first, second = batch["voices"]
        self.assertEqual(choice["value"], first)
        self.assertIn("One · 2 lines", choice["choices"][0][0])
        self.assertIn("Two · 1 line", choice["choices"][1][0])
        staged = self.ui.preview_sample(batch, first, "cosyvoice", True, preview)
        prepared, note, _ = self.ui.publish_preview(staged, batch, first, "cosyvoice", True)
        download = batch["voices"][first]["raw"]
        self.assertEqual(sf.info(download).duration, 12.06)
        self.assertEqual(sf.info(prepared).duration, 10)
        self.assertIn("10 s", note)
        self.assertEqual(self.editor.sample_path(batch, self.path, self.rows, first), download)
        path = self.editor.sample_path(batch, self.path, self.rows, second)
        self.assertEqual(sf.info(path).duration, 3)
        with ZipFile(archive["value"]) as files:
            self.assertEqual(len(files.namelist()), 2)
            for wav in map(Path, (download, path)):
                self.assertEqual(files.read(wav.name), wav.read_bytes())
        for key, model, trim in [(second, "cosyvoice", True), (first, "seed-vc", True), (first, "cosyvoice", False)]:
            self.assertEqual(self.ui.publish_preview(staged, batch, key, model, trim), self.ui.gr.skip())
        source = voice_cast.new_cast({"source": "other.wav", "sentences": {"id": ("X", (1, 2))}}, {"id": "A"})
        cast, selected = voice_cast.set_speaker_target(source, [], "A", True, path, "upload", None, None)
        target = voice_cast.sentence_targets(cast, selected)[(1, 2)]
        self.assertEqual(_reference_target(2., target), (path, None))

    def test_rejects_stale_recordings_selections_and_keys_even_after_identical_rebuild(self):
        single = sample_table.render(self.plan, ["a"])[0]
        with self.assertRaisesRegex(ValueError, "current"):
            self.ui.assemble(self.plan, single, "new.wav")
        sample = self.ui.assemble(self.plan, single, self.path)
        self.assertIsNone(sample["archive"])
        key, = sample["voices"]
        for audio, rows in [(self.path, self.rows), ("new.wav", single)]:
            with self.assertRaises(self.ui.gr.Error):
                self.editor.sample_path(sample, audio, rows, key)
            self.assertEqual(self.ui.publish_samples(sample, audio, rows), self.ui.gr.skip())
        rebuilt = self.ui.assemble(self.plan, single, self.path)
        for invalid in [key, None, "One", self.path]:
            with self.assertRaises(self.ui.gr.Error):
                self.editor.sample_path(rebuilt, self.path, single, invalid)
