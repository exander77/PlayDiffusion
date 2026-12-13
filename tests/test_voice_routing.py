import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion.voice_workflow import convert_selection


class VoiceRoutingTests(unittest.TestCase):
    rate = 16000
    turns = [(1, 2), (4, 5), (7, 8)]

    def tone(self, frequency, frames):
        return .15 * np.sin(np.arange(frames) * (2 * np.pi * frequency / self.rate))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.wav"
        self.first = self.root / "first.wav"
        self.second = self.root / "second.wav"
        tone = self.tone(220, 12 * self.rate)
        tone[4 * self.rate:6 * self.rate] = self.tone(190, 2 * self.rate)
        sf.write(self.source, np.column_stack((tone, tone * .4)), self.rate, subtype="PCM_24")
        sf.write(self.first, self.tone(300, self.rate), self.rate)
        sf.write(self.second, self.tone(500, self.rate), self.rate)
        self.original, _ = sf.read(self.source, dtype="int32")

    def test_grouped_takes_keep_independent_winners_and_matching_raw_diagnostics(self):
        from playdiffusion.voice_service import SERVICES

        calls, progress, captures, reports = [], [], [], {}

        class Group:
            backend = "seed-vc"
            service = SERVICES[backend]

            def __init__(self, backend, path, **controls):
                self.strength = controls["similarity"]

            def __call__(self, *args):
                raise AssertionError("Expected grouped calls")

            def convert_lines(self, lines, rate):
                calls.append((self.strength, len(lines)))
                return [(x if self.strength else -x, 0) for x in lines]

        def score(before, raw, final, rate):
            # Prefer the inverted take for line 1, the first take for line 2.
            freq = np.abs(np.fft.rfft(before[:, 0])).argmax()
            inverted = np.sum(before.astype(float) * final) < 0
            return {"final_vs_target": .8 if inverted == (freq == 220) else .3}

        with patch("playdiffusion.voice_service.ServiceVoiceConverter", Group), \
                patch("playdiffusion.speaker_embeddings.reference_comparison", return_value=score) as build:
            (rate, samples), _ = convert_selection(
                self.source, self.turns[:2], "seed-vc", None, self.first, take_count=2, take_reports=reports,
                progress=lambda fraction, text: progress.append((fraction, text)),
                capture=lambda i, **data: captures.append(data),
            )
        self.assertEqual(calls, [(.7, 2), (0., 2)])
        self.assertEqual(build.call_count, 1)
        self.assertEqual([reports[span]["selected"] for span in self.turns[:2]], [2, 1])
        self.assertEqual([turn["settings"]["similarity"] for turn in captures], [0., .7])
        self.assertTrue(any("take 2/2" in text for _, text in progress))
        self.assertEqual([f for f, _ in progress], sorted(f for f, _ in progress))
        for i, (start, end) in enumerate(self.turns[:2]):
            data = captures[i]
            self.assertEqual(data["mix"]["lines_in_model_request"], 2)
            self.assertEqual(data["settings"]["take_selection"], reports[(start, end)])
            corr = np.corrcoef(data["raw_render"], self.original[start*rate:end*rate, 0])[0, 1]
            self.assertAlmostEqual(corr, -1 if i == 0 else 1, places=5)
            np.testing.assert_array_equal(samples[start*rate:end*rate], data["final"])
        np.testing.assert_array_equal(samples[2*rate:4*rate], self.original[2*rate:4*rate])

    def test_best_of_preserves_preview_and_skips_long_and_silent_turns(self):
        audio = np.vstack([self.original, self.original])
        audio[7*self.rate:8*self.rate] = 0
        sf.write(self.source, audio, self.rate, subtype="PCM_24")
        reports = {}
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service, \
                patch("playdiffusion.speaker_embeddings.reference_comparison") as build:
            service.return_value.side_effect = lambda samples, rate: -samples
            build.return_value.return_value = {"final_vs_target": .4}
            (rate, preview), _ = convert_selection(self.source, self.turns[:1], "miocodec", None, self.first,
                                                    preview=True, take_count=3, take_reports=reports)
            self.assertEqual(service.return_value.call_count, 2)
            path = str(self.root / "preview.wav")
            sf.write(path, preview, rate, subtype="PCM_24")
            (_, final), _ = convert_selection(self.source, [self.turns[0], self.turns[2], (8, 24)],
                                              "miocodec", None, self.first, take_count=3, take_reports=reports,
                                              preview_files={self.turns[0]: path})
            self.assertEqual(service.return_value.call_count, 4)  # two chunks for the 16 s range
        self.assertEqual(list(reports), self.turns[:1])
        np.testing.assert_array_equal(final[:5*rate], preview)
        np.testing.assert_array_equal(final[7*rate:8*rate], 0)

    def test_extra_guard_context_is_cropped_on_the_model_clock(self):
        from playdiffusion.voice_service import ServiceVoiceConverter

        for backend in ("cosyvoice", "chatterbox", "vevo2"):
            client = ServiceVoiceConverter(backend, self.first, extra_guard_ms=40)
            wave = self.tone(173, 24000).astype("float32")
            client._request = Mock(side_effect=lambda audio: audio)
            result = client(wave, 24000)
            np.testing.assert_array_equal(result, wave)
            sent, = client._request.call_args.args
            np.testing.assert_array_equal(sent, np.pad(wave, (2880, 2880)))

    def test_interleaved_targets_share_converters_in_a_single_mix(self):
        a, b, c = self.turns
        targets = {a: (self.first, None), b: (self.second, None)}  # c uses the shared default.
        for backend in ("playdiffusion", "chatterbox", "seed-vc", "miocodec", "cosyvoice", "vevo2"):
            engine_factory = Mock()
            used = []

            def prepare(model, reference, **options):
                if backend == "playdiffusion":
                    self.assertIs(model, engine_factory.return_value)
                else:
                    self.assertEqual(model, backend)
                    self.assertEqual(options, {"steps": 14, "similarity": .8, "intelligibility": .45}
                                     if backend == "seed-vc" else {})
                path = Path(reference)

                def render(audio, rate):
                    used.append(path)
                    self.assertEqual(rate, self.rate)
                    return self.tone({self.first: 300, self.second: 500}[path], len(audio))

                return render

            with self.subTest(backend=backend), \
                    patch("playdiffusion.voice_native.NativeVoiceConverter", side_effect=prepare) as native, \
                    patch("playdiffusion.voice_service.ServiceVoiceConverter", side_effect=prepare) as service:
                (rate, samples), spans = convert_selection(
                    self.source, self.turns, backend, engine_factory, str(self.first),
                    targets=targets, steps=14, similarity=.8, intelligibility=.45,
                )
                self.assertEqual((native.call_count, service.call_count),
                                 (2, 0) if backend == "playdiffusion" else (0, 2))
                self.assertEqual(engine_factory.call_count, int(backend == "playdiffusion"))
                self.assertEqual(used, [self.first, self.second, self.first])
                self.assertEqual(rate, self.rate)
                self.assertEqual(samples.shape, self.original.shape)
                self.assertEqual([(s.output_start, s.output_end) for s in spans], self.turns)
                cursor = 0
                for (start, end), frequency in zip(self.turns, (300, 500, 300), strict=True):
                    left, right = start * rate, end * rate
                    np.testing.assert_array_equal(samples[cursor:left], self.original[cursor:left])
                    self.assertEqual(np.abs(np.fft.rfft(samples[left:right, 0])).argmax(), frequency)
                    cursor = right
                np.testing.assert_array_equal(samples[cursor:], self.original[cursor:])

    def test_source_reference_clips_use_original_audio_and_service_limits(self):
        a, b, c = self.turns
        targets = {a: (None, (4, 6)), b: (None, (0, None))}
        paths = []

        def prepare(backend, path, **kwargs):
            paths.append(path)
            return lambda audio, rate: -audio

        def check_references(source, turns, converters, **kwargs):
            self.assertIs(converters[a], converters[c])
            self.assertIsNot(converters[a], converters[b])
            original, _ = sf.read(source, dtype="float32")
            for path, (begin, end) in zip(paths, ((4, 6), (0, 10)), strict=True):
                clip, _ = sf.read(path, dtype="float32")
                np.testing.assert_array_equal(clip, original[begin * self.rate:end * self.rate])

        with patch("playdiffusion.voice_service.ServiceVoiceConverter", side_effect=prepare), \
                patch("playdiffusion.voice_workflow.replace_voice", side_effect=check_references) as mix:
            convert_selection(self.source, self.turns, "chatterbox", None, None,
                              source_reference=(4, 6), targets=targets)
            mix.assert_called_once()
        self.assertEqual(len(set(paths)), 2)
        self.assertFalse(any(Path(p).exists() for p in paths))

    def test_preview_selects_its_own_target_and_is_reused_verbatim(self):
        a, b, c = self.turns
        targets = {a: (self.first, None), b: (self.second, None), c: (self.first, None)}
        with patch("playdiffusion.voice_native.NativeVoiceConverter") as prepare:
            prepare.return_value.side_effect = lambda samples, rate: -samples
            (rate, preview), _ = convert_selection(
                self.source, [b], "playdiffusion", Mock(), None, targets=targets, preview=True,
            )
            self.assertEqual(prepare.call_args.args[1], str(self.second))
            path = self.root / "preview.wav"
            sf.write(path, preview, rate, subtype="PCM_24")
            prepare.reset_mock()
            prepare.return_value.side_effect = lambda samples, rate: self.tone(620, len(samples))
            (_, full), _ = convert_selection(
                self.source, self.turns, "playdiffusion", Mock(), None, targets=targets, preview_files={b: path},
            )
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(prepare.call_args.args[1], str(self.first))
            self.assertEqual(prepare.return_value.call_count, 2)
            np.testing.assert_array_equal(full[4 * rate:5 * rate], preview[3 * rate:4 * rate])

    def test_uploaded_and_source_targets_can_be_mixed_in_one_run(self):
        a, b, c = self.turns
        engine = Mock()
        targets = {a: (self.first, None), b: (None, (4, 6)), c: (self.second, None)}
        with patch("playdiffusion.voice_native.NativeVoiceConverter") as prepare:
            prepare.return_value.side_effect = lambda samples, rate: -samples
            (_, result), spans = convert_selection(self.source, self.turns, "playdiffusion", engine, None,
                                                   targets=targets)
            self.assertEqual(len(spans), 3)
            self.assertEqual(prepare.call_count, 3)
            self.assertEqual(prepare.call_args_list[0].args[1], str(self.first))
            self.assertEqual(prepare.call_args_list[2].args[1], str(self.second))
            np.testing.assert_array_equal(result[2 * self.rate:4 * self.rate],
                                          self.original[2 * self.rate:4 * self.rate])
            engine.assert_called_once()

    def test_missing_or_invalid_second_target_cannot_fall_back_to_another_speaker(self):
        engine = Mock()
        for invalid in [(None, None), (None, (12, 14)), None, (None, (4,))]:
            with self.subTest(target=invalid), self.assertRaises(ValueError):
                convert_selection(self.source, self.turns, "playdiffusion", engine, self.first,
                                  targets={self.turns[1]: invalid})
        with self.assertRaisesRegex(ValueError, "target voice"):
            convert_selection(self.source, self.turns, "playdiffusion", engine, None,
                              targets={self.turns[0]: (self.first, None)})
        sf.write(self.second, np.zeros(self.rate), self.rate)
        with self.assertRaisesRegex(ValueError, "audible"):
            convert_selection(self.source, self.turns, "playdiffusion", engine, self.first,
                              targets={self.turns[-1]: (self.second, None)})
        engine.assert_not_called()

    def test_progress_reports_preparation_and_service_wait_before_each_call(self):
        events = []
        requests = []

        def render(audio, rate):
            requests.append(events[-1])
            return -audio

        for backend, name in (("playdiffusion", "PlayDiffusion"), ("seed-vc", "Seed-VC v2"),
                              ("chatterbox", "ChatterboxVC")):
            events.clear()
            requests.clear()
            with self.subTest(backend=backend), \
                    patch("playdiffusion.voice_native.NativeVoiceConverter", return_value=render), \
                    patch("playdiffusion.voice_service.ServiceVoiceConverter", return_value=render):
                convert_selection(self.source, self.turns, backend, Mock(), self.first,
                                  targets={self.turns[1]: (self.second, None)},
                                  progress=lambda fraction, desc: events.append((fraction, desc)))
                positions = [f for f, _ in events]
                self.assertEqual(positions, sorted(positions))
                self.assertEqual((positions[0], positions[-1]), (0, 1))
                self.assertTrue(all(name in desc for _, desc in events))
                self.assertTrue(any("Preparing target voice 2/2" in desc for _, desc in events))
                self.assertEqual(len(requests), 3)
                self.assertIn("sentence 2/3 · 0:04.00–0:05.00", requests[1][1])
                self.assertEqual(sum("First request" in desc for _, desc in requests), int(backend != "playdiffusion"))
                for _, desc in requests:
                    self.assertEqual("Waiting for the service" in desc, backend != "playdiffusion")

    def test_progress_reports_long_chunks_on_recording_timeline_and_cached_takes(self):
        sf.write(self.source, self.tone(220, 100 * self.rate), self.rate, subtype="PCM_24")
        turn = (65, 96)
        events = []
        report = lambda fraction, desc: events.append((fraction, desc))
        with patch("playdiffusion.voice_native.NativeVoiceConverter") as prepare:
            prepare.return_value.side_effect = lambda samples, rate: -samples
            (rate, preview), _ = convert_selection(self.source, [turn], "playdiffusion", Mock(), self.first,
                                                   preview=True, progress=report)
        chunks = [(f, desc) for f, desc in events if "chunk" in desc]
        self.assertEqual(len(chunks), 3)
        self.assertLess(chunks[0][0], chunks[1][0])
        self.assertLess(chunks[1][0], chunks[2][0])
        for i, (_, desc) in enumerate(chunks, 1):
            self.assertIn(f"1:05.00–1:36.00 · chunk {i}/3", desc)
        path = self.root / "preview.wav"
        sf.write(path, preview, rate, subtype="PCM_24")
        events.clear()
        convert_selection(self.source, [turn], "playdiffusion", None, None,
                          preview_files={turn: path}, progress=report)
        self.assertTrue(any("Reusing preview for sentence 1/1" in desc for _, desc in events))
        self.assertFalse(any("Preparing" in desc or "Converting" in desc for _, desc in events))
        self.assertEqual(events[-1][0], 1)

    def test_failed_service_does_not_report_completion(self):
        events = []
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service:
            service.return_value.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                convert_selection(self.source, self.turns, "seed-vc", None, self.first,
                                  progress=lambda fraction, desc: events.append((fraction, desc)))
        self.assertIn("Waiting for the service", events[-1][1])
        self.assertLess(events[-1][0], 1)
