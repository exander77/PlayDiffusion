import importlib.util
import io
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from playdiffusion.voice_workflow import convert_selection, selected_ranges, sentence_index, time_range


def wav(data, rate=22050):
    stream = io.BytesIO()
    sf.write(stream, data, rate, format="WAV", subtype="FLOAT")
    return stream.getvalue()


class VoiceWorkflowTests(unittest.TestCase):
    rate = 24000

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = str(self.root / "Dialogue 03.wav")
        self.reference = str(self.root / "Target speaker.wav")
        clock = np.arange(10 * self.rate) / self.rate
        self.tone = .15 * np.sin(2 * np.pi * 220 * clock)
        sf.write(self.source, np.column_stack((self.tone, self.tone * .4)), self.rate, subtype="PCM_24")
        sf.write(self.reference, self.tone[:32000], 32000)
        self.text = "Hello there. Another line. Good night!"
        self.words = [dict(word=w, start=t, end=t + .25)
                      for w, t in zip(self.text.split(), [1, 1.3, 4, 4.3, 8, 8.3])]
        self.index = sentence_index(self.source, self.text, self.words)
        self.keys = list(self.index["sentences"])

    def test_selected_turns_are_bound_to_source_and_original_order(self):
        self.assertEqual(selected_ranges(self.source, "entire", 5, 6, None, ["old"], None),
                         ([(0, 10)], (0, 10)))
        first, _, last = self.keys
        turns, preview = selected_ranges(self.source, "sentences", None, None, self.index, [last, first], last)
        self.assertEqual(turns, [(1, 1.55), (8, 8.55)])
        self.assertEqual(preview, turns[-1])
        for path, keys in [(self.reference, [first]), (self.source, []), (self.source, ["stale"])]:
            with self.assertRaises(ValueError):
                selected_ranges(path, "sentences", None, None, self.index, keys, None)
        self.assertEqual(time_range(self.source, .25, None), (.25, 10))
        for start, end in [(-1, 1), (2, 1), (1, 11), (0, float("nan"))]:
            with self.assertRaises(ValueError):
                time_range(self.source, start, end)

    def test_previewed_manual_range_needs_no_model_and_only_the_selection_is_copied(self):
        pcm, rate = sf.read(self.source, dtype="int32")
        # A preview cropped by the left edge of the source. Its context must
        # never overwrite a neighbouring edit or the original recording.
        path = self.root / "preview.wav"
        sf.write(path, -pcm[:5 * rate], rate, subtype="PCM_24")
        interval = (1, 2)
        load = Mock(side_effect=AssertionError("Already previewed"))
        (_, result), _ = convert_selection(self.source, [interval], "playdiffusion", load, self.reference,
                                           preview_files={interval: str(path)})
        expected = pcm.copy()
        expected[rate:2 * rate] *= -1
        np.testing.assert_array_equal(result, expected)
        load.assert_not_called()
        with self.assertRaisesRegex(ValueError, "preview no longer matches"):
            convert_selection(self.source, [interval], "playdiffusion", load, self.reference,
                              preview_files={interval: self.reference})

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_prepared_reference_preview_matches_model_and_does_not_trim_performance(self):
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False"))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        rate = self.rate
        # All usable speech starts after Chatterbox's 10 s limit.
        target = np.concatenate((np.zeros(12 * rate), self.tone, self.tone, np.zeros(rate)))
        sf.write(self.reference, target, rate, subtype="FLOAT")
        for backend, seconds in (("chatterbox", 10), ("seed-vc", 20.2), ("playdiffusion", 20.2)):
            with self.subTest(backend=backend), \
                    patch("playdiffusion.voice_native.NativeVoiceConverter") as native, \
                    patch("playdiffusion.voice_service.ServiceVoiceConverter") as service:
                preview = ui["listen_reference"](None, 0, 0, "upload", reference=self.reference, backend=backend)
                prepared, _ = sf.read(preview)
                self.assertEqual(len(prepared), round(seconds * rate))
                self.assertGreater(prepared.std(), .05)
                constructor = native if backend == "playdiffusion" else service

                def check_reference(_, path, **kwargs):
                    np.testing.assert_array_equal(sf.read(path)[0], prepared)
                    return lambda samples, sr: -samples

                constructor.side_effect = check_reference
                reports = []
                (_, result), _ = convert_selection(
                    self.source, [(1, 2), (4, 5)], backend, Mock(), self.reference,
                    capture=lambda number, **turn: reports.append(turn["settings"]),
                )
                constructor.assert_called_once()
                self.assertEqual(len(result), sf.info(self.source).frames)
                self.assertEqual(reports[0], reports[1])
                self.assertEqual(reports[0]["reference_seconds"], seconds)
                self.assertAlmostEqual(reports[0]["reference_silence_removed_seconds"], 12.8)
                self.assertAlmostEqual(reports[0]["reference_truncated_seconds"], 20.2 - seconds)
                self.assertEqual(reports[0]["reference_original_seconds"], 33)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_seed_client_protects_both_edges_and_trims_partial_mel_frames(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        converter = ServiceVoiceConverter("seed-vc", self.reference, steps=17, similarity=.85)

        def post(url, *, data, files, timeout, trust_env):
            self.assertFalse(trust_env)
            self.assertTrue(url.endswith("/convert"))
            self.assertEqual(data, {"steps": "17", "similarity": "0.85", "intelligibility": "0.0"})
            self.assertEqual(files["reference"][0], "reference.wav")
            ref, sr = sf.read(io.BytesIO(files["reference"][1]))
            self.assertEqual((len(ref), sr), (22050, 22050))
            clip, sr = sf.read(io.BytesIO(files["source"][1]))
            self.assertEqual(sr, 22050)
            self.assertTrue(np.all(clip[:3528] == 0))
            self.assertTrue(np.all(clip[-4040:] == 0))
            return httpx.Response(200, content=wav(clip[:-181]))

        with patch("httpx.post", side_effect=post):
            for rate in (16000, 22050, 44100, 48000):
                tone = np.sin(np.arange(rate + 57) * 2 * np.pi * 230 / rate).astype(np.float32) * .4
                result = converter(tone, rate)
                self.assertEqual(len(result), len(tone))
                self.assertEqual(converter.last_offset_ms, 0)
                np.testing.assert_allclose(result[100:-100], tone[100:-100], atol=.002)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("httpx", "torch")),
                         "requires the speaker and demo clients")
    def test_diagnostics_compare_each_turn_to_its_own_prepared_target(self):
        second = self.root / "other.wav"
        sf.write(second, self.tone, self.rate)
        spans = [(1, 2), (4, 5), (7, 8)]
        targets = {spans[1]: (second, None)}
        reports = []
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service, \
                patch("playdiffusion.speaker_embeddings.reference_comparison") as factory:
            service.return_value.side_effect = lambda samples, rate: -samples
            compare = [Mock(return_value={"raw_vs_target": value}) for value in (.2, .5)]
            factory.side_effect = compare
            args = (self.source, spans, "miocodec", None, self.reference)
            convert_selection(*args, targets=targets)
            factory.assert_not_called()
            convert_selection(*args, targets=targets, capture=lambda n, **turn: reports.append(turn))
        self.assertEqual(factory.call_count, 2)
        self.assertEqual([r["speaker_similarity"]["raw_vs_target"] for r in reports], [.2, .5, .2])
        before, raw, after, rate = compare[0].call_args.args
        self.assertEqual(rate, self.rate)
        self.assertIs(raw, reports[-1]["raw_render"])
        self.assertIs(before, reports[-1]["original"])
        self.assertIs(after, reports[-1]["final"])

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_fixed_seed_is_sent_and_confirmed_only_for_seed_vc(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        def post(url, *, data, files, **kwargs):
            self.assertEqual(data, {"steps": "30", "similarity": "0", "intelligibility": "0.0", "seed": "0"})
            return httpx.Response(200, content=files["source"][1], headers={"X-Seed-VC-Seed": "0"})

        turns = []
        with patch("httpx.post", side_effect=post):
            convert_selection(self.source, [(1, 2)], "seed-vc", None, self.reference, seed=0, similarity=0,
                              capture=lambda n, **turn: turns.append(turn))
        self.assertEqual(turns[0]["settings"]["seed"], 0)
        self.assertEqual(ServiceVoiceConverter("miocodec", self.reference, seed=42).settings, {})
        old = ServiceVoiceConverter("seed-vc", self.reference, seed=42)
        with patch("httpx.post", return_value=httpx.Response(200)), self.assertRaisesRegex(RuntimeError, "Rebuild"):
            old(self.tone[:1000], self.rate)
        for bad in (-2, 2147483648, .25, None):
            with self.assertRaises(ValueError):
                ServiceVoiceConverter("seed-vc", self.reference, seed=bad)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_mio_context_is_opt_in_confirmed_and_captured(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        def post(url, *, data, files, **kwargs):
            self.assertEqual(data, {"reference_context": "1"})
            return httpx.Response(200, content=files["source"][1], headers={"X-Reference-Context": "1"})

        turns = []
        with patch("httpx.post", side_effect=post):
            convert_selection(self.source, [(1, 2)], "miocodec", None, self.reference, mio_context=True,
                              capture=lambda n, **turn: turns.append(turn))
        self.assertTrue(turns[0]["settings"]["reference_context"])
        self.assertEqual(ServiceVoiceConverter("cosyvoice", self.reference, reference_context=True).settings, {})
        old = ServiceVoiceConverter("miocodec", self.reference, reference_context=True)
        with patch("httpx.post", return_value=httpx.Response(200)), self.assertRaisesRegex(RuntimeError, "Rebuild"):
            old(self.tone[:1000], self.rate)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_seed_corrects_only_convincing_timing_offsets_inside_the_guards(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter, _seed_offset

        rate = 22050
        converter = ServiceVoiceConverter("seed-vc", self.reference)
        speech = np.zeros(rate, dtype="float32")
        for start, duration, freq in ((.01, .08, 330), (.2, .19, 840), (.57, .15, 1820), (.9, .1, 420)):
            t = np.arange(round(duration * rate))
            pos = round(start * rate)
            speech[pos:pos + len(t)] = .14 * np.sin(2 * np.pi * freq * t / rate)

        def post(url, *, files, **kwargs):
            samples, _ = sf.read(io.BytesIO(files["source"][1]))
            return httpx.Response(200, content=wav(np.roll(samples, shift)))

        with patch("httpx.post", side_effect=post):
            for shift in (-396, 0, 352):
                result = converter(speech, rate)
                self.assertEqual(result.shape, speech.shape)
                self.assertAlmostEqual(converter.last_offset_ms, 1000 * shift / rate, places=4)
                np.testing.assert_array_equal(result, speech)
        noise = np.random.default_rng(42).standard_normal(len(speech))
        self.assertEqual(_seed_offset(speech, noise, rate), 0)
        self.assertEqual(_seed_offset(speech[:1200], noise[:1200], rate), 0)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_seed_groups_only_new_short_lines_for_the_same_reference(self):
        import httpx
        from playdiffusion.voice_service import _resample

        # A non-silent bed in the gaps makes it possible to detect if any of
        # the unselected audio is accidentally sent along with these lines.
        spans = [(1., 1.8), (2., 3.04), (3.5, 5.1), (6., 6.64), (7., 8.)]
        second = self.root / "other.wav"
        sf.write(second, self.tone[:self.rate], self.rate)
        path = str(self.root / "approved.wav")
        before, _ = sf.read(self.source, dtype="int32")
        sf.write(path, -before[4*self.rate:], self.rate, subtype="PCM_24")
        sent = []
        captures = []

        def post(url, *, files, **kwargs):
            samples, rate = sf.read(io.BytesIO(files["source"][1]), dtype="float32")
            sent.append(samples)
            return httpx.Response(200, content=wav(-samples, rate))

        with patch("httpx.post", side_effect=post):
            (rate, output), _ = convert_selection(
                self.source, spans, "seed-vc", None, self.reference, targets={spans[2]: (second, None)},
                preview_files={spans[4]: path}, capture=lambda n, **turn: captures.append(turn),
            )
        self.assertEqual(len(sent), 2)
        for request, indices in zip(sent, [[0, 1, 3], [2]]):
            pieces = []
            for idx in indices:
                a, b = [round(t * rate) for t in spans[idx]]
                mono = (before[a:b].mean(axis=1) / 2**31).astype("float32")
                pieces.append(np.pad(_resample(mono, rate, 22050), (3528, 3528)))
                self.assertEqual(captures[idx]["mix"]["lines_in_model_request"], len(indices))
                self.assertEqual(len(captures[idx]["raw_render"]), b - a)
                self.assertLess(np.corrcoef(output[a:b, 0], before[a:b, 0])[0, 1], -.93)
            np.testing.assert_array_equal(request, np.pad(np.concatenate(pieces), (0, 512)))
        self.assertIsNone(captures[4]["raw_render"])
        np.testing.assert_array_equal(output[7*rate:8*rate], -before[7*rate:8*rate])
        np.testing.assert_array_equal(output[8*rate:], before[8*rate:])
        np.testing.assert_array_equal(output[round(3.04*rate):round(3.5*rate)], before[round(3.04*rate):round(3.5*rate)])

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_chatterbox_protects_the_onset_limits_the_reference_and_ignores_seed_controls(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        sf.write(self.reference, self.tone.repeat(2), self.rate)
        with patch.dict(os.environ, PLAYDIFFUSION_CHATTERBOX_URL="http://localhost:9000/"):
            converter = ServiceVoiceConverter("chatterbox", self.reference, steps=12, similarity=.9)

        def post(url, *, data, files, timeout, trust_env):
            self.assertEqual(url, "http://localhost:9000/convert")
            self.assertEqual(data, {})
            ref, sr = sf.read(io.BytesIO(files["reference"][1]))
            self.assertEqual((len(ref), sr), (240000, 24000))
            clip, sr = sf.read(io.BytesIO(files["source"][1]))
            self.assertEqual(sr, 24000)
            self.assertTrue(np.all(clip[:1920] == 0))
            self.assertTrue(np.all(clip[-1920:] == 0))
            return httpx.Response(200, content=wav(clip[:-891], sr))

        with patch("httpx.post", side_effect=post):
            for rate in (16000, 24000, 44100, 48000):
                samples = np.sin(np.arange(rate + 57) * 2 * np.pi * 193 / rate).astype(np.float32) * .4
                result = converter(samples, rate)
                self.assertEqual(result.shape, samples.shape)
                np.testing.assert_allclose(result[100:-100], samples[100:-100], atol=.002)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_quiet_chatterbox_onset_uses_existing_context_and_keeps_last_partial_token(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        converter = ServiceVoiceConverter("chatterbox", self.reference)
        for frames in (self.rate, self.rate + 37):
            samples = self.tone[:frames].astype("float32")
            samples[:960] = 0
            with patch("httpx.post", return_value=httpx.Response(
                    200, content=wav(np.pad(samples, (0, -frames % 960)), self.rate))) as post:
                np.testing.assert_array_equal(converter(samples, self.rate), samples)
                sent, rate = sf.read(io.BytesIO(post.call_args.kwargs["files"]["source"][1]))
                self.assertEqual(len(sent), frames + (-frames % 960))
                np.testing.assert_array_equal(sent[:frames], samples)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_new_services_use_native_rate_and_keep_the_source_clock(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        def echo(url, *, data, files, **kwargs):
            self.assertEqual(data, {})
            self.assertEqual(url, f"http://127.0.0.1:{port}/convert")
            for name in ("source", "reference"):
                wave, sr = sf.read(io.BytesIO(files[name][1]))
                self.assertEqual(sr, native)
                self.assertEqual(wave.ndim, 1)
                self.assertGreaterEqual(len(wave), .3 * sr)
            return httpx.Response(200, content=files["source"][1])

        for backend, native, port in (("cosyvoice", 24000, 7868), ("miocodec", 44100, 7869),
                                      ("vevo2", 24000, 7870)):
            converter = ServiceVoiceConverter(backend, self.reference)
            for rate, frames in ((16000, 105), (48000, 38401), (44100, 52961)):
                tone = .45 * np.sin(np.arange(frames) * 2 * np.pi * 193 / rate).astype("float32")
                with self.subTest(model=backend, rate=rate), patch("httpx.post", side_effect=echo):
                    output = converter(tone, rate)
                    self.assertEqual(output.shape, tone.shape)
                    np.testing.assert_allclose(output[32:-32], tone[32:-32], atol=.002)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_acoustic_settings_and_humaneness_seeds_require_worker_confirmation(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        for backend, settings in (("cosyvoice", dict(cosy_guidance=0., cosy_steps=15)),
                                  ("humaneness", dict(humaneness_seed=0))):
            converter = ServiceVoiceConverter(backend, self.reference, **settings)

            def echo(url, *, data, files, **kwargs):
                self.assertEqual(data, {k: str(v) for k, v in settings.items()})
                return httpx.Response(200, content=files["source"][1], headers=headers)

            with patch("httpx.post", side_effect=echo):
                headers = {}
                with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                    converter(self.tone, self.rate)
                headers = {"X-" + k.replace("_", "-"): str(v) for k, v in settings.items()}
                actual = converter(self.tone, self.rate)
                np.testing.assert_array_equal(actual, self.tone.astype("float32"))
        for options in (dict(cosy_guidance=-.01), dict(cosy_steps=12.5), dict(cosy_steps=31)):
            with self.assertRaises(ValueError):
                ServiceVoiceConverter("cosyvoice", self.reference, **options)

    @unittest.skipUnless(importlib.util.find_spec("httpx"), "requires the demo HTTP client")
    def test_client_failure_cannot_silently_switch_models_or_drift(self):
        import httpx
        from playdiffusion.voice_service import ServiceVoiceConverter

        clip = self.tone[:self.rate]
        for backend in ("seed-vc", "chatterbox", "miocodec", "cosyvoice", "vevo2"):
            converter = ServiceVoiceConverter(backend, self.reference)
            with patch("httpx.post", side_effect=httpx.ConnectError("offline")):
                with self.assertRaisesRegex(RuntimeError, f"--profile {backend}"):
                    converter(clip, self.rate)
            for response in (httpx.Response(422, json={"detail": "bad input"}), httpx.Response(200, content=b"wrong"),
                             httpx.Response(200, content=wav(clip)), httpx.Response(200, content=wav(clip, 16000))):
                with patch("httpx.post", return_value=response):
                    with self.assertRaises(RuntimeError):
                        converter(clip, self.rate)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_voice_progress_publishes_only_current_results(self):
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False"))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        stage, publish = ui["stage_voice_job"], ui["publish_voice_job"]
        skip = ui["gr"].skip()
        order = {"latest": 1, "audition": (1, self.keys[0])}
        args = [self.source, self.reference, "upload", 0, None, "sentences", 0, None, self.keys[:2],
                "seed-vc", 17, .85, self.keys[0], self.index]
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service:
            service.return_value.side_effect = lambda samples, rate: -samples
            staged, status = stage(*args, False, 1, order)
            self.assertIn("Conversion complete", status)
            results = publish(staged, order)
            self.assertEqual(len(results), 4)
            self.assertTrue(all(result["visible"] for result in results))
            order["audition"] = (1, self.keys[1])
            self.assertEqual(publish(staged, order), (skip, skip, *results[2:]))
            order["latest"] = 2
            self.assertEqual(publish(staged, order), skip)
            stale, status = stage(*args, True, 1, order)
            self.assertIsNone(stale)
            self.assertEqual(status, skip)
            self.assertEqual(publish(stale, order), skip)
            self.assertEqual(service.return_value.call_count, 2)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_voice_diagnostics_follow_preview_reuse_and_do_not_change_rendering(self):
        root = self.root / "diagnostics"
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False", PLAYDIFFUSION_DIAGNOSTICS_DIR=str(root)))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        with patch("playdiffusion.voice_service.ServiceVoiceConverter") as service:
            service.return_value.side_effect = lambda samples, rate: -.25 * samples
            order = {"latest": 0}
            args = [self.source, self.reference, "upload", 0, None, "sentences", 0, None, self.keys[:2],
                    "seed-vc", 17, .85, self.keys[0], self.index]
            job = ui["voice_job"]
            original, rate = sf.read(self.source, dtype="int32")
            _, preview, *_ = job(*args, True, 1, order)
            self.assertFalse(root.exists())
            expected, _ = sf.read(preview["value"], dtype="int32")

            _, preview, *_ = job(*args, True, 1, order, voice_diagnostics=True)
            np.testing.assert_array_equal(sf.read(preview["value"], dtype="int32")[0], expected)
            run, = root.iterdir()
            capture = run / "voice-001"
            report = json.loads((capture / "levels.json").read_text())
            self.assertEqual(report["backend"], "seed-vc")
            self.assertTrue(report["preview"])
            settings = report["generation_settings"]
            self.assertEqual((settings["steps"], settings["similarity"], settings["reference_seconds"]),
                             (17, .85, 1))
            self.assertNotIn(self.reference, json.dumps(report))
            self.assertEqual(report["mix"]["fade_frames"], round(.015 * rate))
            self.assertIn("max_peak_reduction_db", report["mix"])
            first = slice(rate, round(1.55 * rate))
            raw, _ = sf.read(capture / "raw-render.wav")
            np.testing.assert_allclose(raw, -.25 * original[first].mean(1) / 2**31, atol=1e-7)
            np.testing.assert_array_equal(sf.read(capture / "final.wav", dtype="int32")[0], expected[first])

            _, _, full, *_ = job(*args, False, 1, order, voice_diagnostics=True)
            self.assertEqual(service.return_value.call_count, 3)
            other, = set(root.iterdir()) - {run}
            reused = other / "voice-001"
            self.assertTrue(json.loads((reused / "levels.json").read_text())["reused_preview"])
            self.assertFalse((reused / "raw-render.wav").exists())
            fresh = other / "voice-002"
            self.assertTrue((fresh / "raw-render.wav").exists())
            second = slice(4 * rate, round(4.55 * rate))
            result, _ = sf.read(full["value"], dtype="int32")
            np.testing.assert_array_equal(sf.read(fresh / "original.wav", dtype="int32")[0], original[second])
            np.testing.assert_array_equal(sf.read(fresh / "final.wav", dtype="int32")[0], result[second])
            np.testing.assert_array_equal(result[first], expected[first])

            blocked = self.root / "blocked"
            blocked.touch()
            with patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(blocked)), \
                    patch.object(ui["gr"], "Warning") as warning:
                _, take, *_ = job(*args, True, 1, order, voice_diagnostics=True)
                warning.assert_called_once()
                np.testing.assert_array_equal(sf.read(take["value"], dtype="int32")[0], expected)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                         "requires the demo dependencies")
    def test_full_and_preview_downloads_use_correct_turns_and_precision(self):
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "gradio"),
                                     GRADIO_ANALYTICS_ENABLED="False", PLAYDIFFUSION_ASR_CACHE_DIR=str(self.root)))
        ui = runpy.run_path(str(Path(__file__).parents[1] / "demo" / "gradio-demo.py"))
        find = ui["find_voice_sentences"]
        with patch.dict(find.__globals__, run_asr=Mock(side_effect=AssertionError("Unnecessary transcription"))):
            ui["store_asr"](self.source, "Local Whisper", "large", self.text, self.words)
            index, choices, status = find(self.source, "Local Whisper", "large", "", True)
        self.assertIn("cached", status)
        first, _, last = [key for label, key in choices["choices"]]
        before, _ = sf.read(self.source, dtype="int32")
        run = ui["render_voice"]
        for backend in ("playdiffusion", "seed-vc", "chatterbox", "miocodec", "cosyvoice", "vevo2"):
            order = {"latest": 0}
            with self.subTest(backend=backend), patch.dict(run.__globals__, get_inpainter=Mock()) as env, \
                    patch("playdiffusion.voice_native.NativeVoiceConverter") as native, \
                    patch("playdiffusion.voice_service.ServiceVoiceConverter") as external:
                constructor = native if backend == "playdiffusion" else external
                constructor.return_value.side_effect = lambda samples, rate: (
                    -samples if constructor.return_value.call_count == 1 else samples
                )
                args = [self.source, self.reference, "upload", 0, None, "sentences", 0, None, [last, first],
                        backend, 20, .8, last, index]
                _, preview, _, _ = run(*args, True, 1, order)
                self.assertEqual(constructor.return_value.call_count, 1)
                _, converted, full, regions = run(*args, False, 1, order)
                self.assertEqual(constructor.return_value.call_count, 2)
                self.assertEqual(constructor.call_count, 2)
                if backend != "playdiffusion":
                    env["get_inpainter"].assert_not_called()
                    native.assert_not_called()
                    controls = dict(steps=20, similarity=.8, intelligibility=0.) if backend == "seed-vc" else {}
                    external.assert_called_with(backend, self.reference, **controls)
                else:
                    external.assert_not_called()
                self.assertEqual(Path(full["value"]).name, f"Dialogue 03-voice-{backend}-2-regions-1.000s-8.550s.wav")
                self.assertEqual(sf.info(full["value"]).subtype, "PCM_24")
                pcm, rate = sf.read(full["value"], dtype="int32")
                self.assertEqual(pcm.shape, before.shape)
                np.testing.assert_array_equal(pcm[2*rate:8*rate], before[2*rate:8*rate])
                self.assertFalse(np.array_equal(pcm[8*rate:8*rate+400], before[8*rate:8*rate+400]))
                self.assertEqual(len(regions["value"]), 2)
                self.assertEqual(converted["value"], regions["value"][1])
                for path in (preview["value"], converted["value"]):
                    np.testing.assert_array_equal(sf.read(path, dtype="int32")[0], pcm[5*rate:])

                _, replay = ui["listen_voice_sentence"](first, 1, order)
                self.assertEqual(replay["value"], regions["value"][0])
                self.assertEqual(constructor.return_value.call_count, 2)
                skip = ui["gr"].skip()
                self.assertEqual(run(*args, True, 1, order)[:2], (skip, skip))
                self.assertEqual(run(*args, False, 0.5, order), skip)
