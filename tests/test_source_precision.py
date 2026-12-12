import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from mock_token_render import GROWTH_TOKENS, TOKEN_RATE, report_token_span

from playdiffusion import InpaintInput, PlayDiffusion


class SourcePrecisionTests(unittest.TestCase):
    rate = 16000
    words = [f"word{i}" for i in range(28)]
    high_precision = (("PCM_24", "int32", 2), ("PCM_32", "int32", 1),
                      ("FLOAT", "float32", 1), ("DOUBLE", "float64", 2))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = TOKEN_RATE
        self.engine.static_word_buffer = 5
        self.engine.dynamic_word_buffer = 1
        self.engine.break_spacing_time = .5
        self.engine.device = "cpu"
        self.engine._inpaint_full = Mock(side_effect=self.native_render)
        self.f5 = self.enterContext(patch("playdiffusion.f5_inpainter.render_f5", side_effect=self.f5_render))

    def recording(self, subtype, dtype, channels):
        path = self.root / ("source.aiff" if subtype == "PCM_S8" else "source.wav")
        t = np.arange(self.rate * len(self.words) // 2, dtype=np.float64) / self.rate
        wave = np.stack([.12 * np.sin(2 * np.pi * freq * t + .073) for freq in (201, 309)[:channels]], axis=1)
        if channels == 1:
            wave = wave[:, 0]
        if subtype in ("DOUBLE", "FLOAT"):
            # Floating-point recordings can have samples outside nominal full scale.
            wave[0], wave[-1] = 1.03333333333, -1.04444444444
        sf.write(path, wave, self.rate, subtype=subtype)
        source, _ = sf.read(path, dtype=dtype)
        text = " ".join(self.words)
        request = InpaintInput(audio=str(path), input_text=text, output_text=text, preserve_neighbor_words=False,
                               input_word_times=[dict(word=w, start=i * .5 + .08, end=i * .5 + .38)
                                                 for i, w in enumerate(self.words)])
        return source, request

    def model_audio(self, samples):
        # A normalized float signal with a fractional PCM16 count, as returned
        # directly from a vocoder before its optional PCM16 conversion.
        return (.096 * np.sin(np.arange(samples) * .17 + .031)).astype(np.float32)

    def native_render(self, request, edit_spans, *, preserve_neighbor_words, float_output):
        self.assertTrue(float_output)
        report_token_span(request, edit_spans, GROWTH_TOKENS)
        growth = GROWTH_TOKENS * self.rate // TOKEN_RATE
        return self.rate, self.model_audio(sf.info(request.audio).frames + growth)

    def f5_render(self, path, text, masks, *, device, steps, float_output):
        self.assertTrue(float_output)
        return 24000, self.model_audio(round(sf.info(path).duration * 24000)), masks

    def test_no_change_returns_all_source_samples_in_the_native_dtype(self):
        cases = (*self.high_precision, ("PCM_16", "int16", 2), ("PCM_U8", "int16", 1),
                 ("PCM_S8", "int16", 1), ("ULAW", "float32", 1))
        for subtype, dtype, channels in cases:
            source, request = self.recording(subtype, dtype, channels)
            for backend in ("playdiffusion", "f5-tts"):
                with self.subTest(subtype=subtype, backend=backend):
                    (rate, output), marks = self.engine.inpaint_with_spans(
                        request.model_copy(update={"inpaint_backend": backend})
                    )
                    self.assertEqual((rate, output.dtype, marks), (self.rate, np.dtype(dtype), []))
                    np.testing.assert_array_equal(output, source)
        self.engine._inpaint_full.assert_not_called()
        self.f5.assert_not_called()

    def test_real_splices_preserve_both_sides_and_captures_use_the_recording_precision(self):
        edited = self.words.copy()
        edited[4], edited[22] = "repair", "better"
        for subtype, dtype, channels in self.high_precision:
            source, request = self.recording(subtype, dtype, channels)
            for backend in ("playdiffusion", "f5-tts"):
                with self.subTest(subtype=subtype, backend=backend):
                    captures = self.root / f"{subtype}-{backend}"
                    with patch.dict(os.environ, PLAYDIFFUSION_DIAGNOSTICS_DIR=str(captures)):
                        (rate, output), marks = self.engine.inpaint_with_spans(request.model_copy(update={
                            "output_text": " ".join(edited), "inpaint_backend": backend, "audio_diagnostics": True,
                        }))
                    self.assertEqual((rate, output.dtype, output.ndim), (self.rate, source.dtype, source.ndim))
                    self.assertEqual(len(marks), 2)
                    growth = 0 if backend == "f5-tts" else GROWTH_TOKENS * rate // TOKEN_RATE
                    self.assertEqual(len(output) - len(source), 2 * growth)
                    source_tail = output_tail = 0
                    full_scale = 2 ** 31 if dtype == "int32" else 1
                    for mark in marks:
                        a, b = [round(t * rate) for t in (mark.input_start, mark.input_end)]
                        c, d = [round(t * rate) for t in (mark.output_start, mark.output_end)]
                        np.testing.assert_array_equal(output[output_tail:c], source[source_tail:a])
                        self.assertEqual((d - c) - (b - a), growth)
                        mid = (c + d) // 2
                        signal = output[mid:mid + 160].astype(float) / full_scale
                        self.assertGreater(np.max(np.abs(signal)), .01)
                        self.assertLess(np.max(np.abs(signal)), .8)
                        pcm16_counts = signal * 32768
                        self.assertGreater(np.max(np.abs(pcm16_counts - np.rint(pcm16_counts))), .02)
                        self.assertFalse(np.array_equal(output[c:d], source[a:b]))
                        source_tail, output_tail = b, d
                    np.testing.assert_array_equal(output[output_tail:], source[source_tail:])
                    if subtype == "PCM_24":
                        self.assertFalse(np.any(output & 255))
                    reports = sorted(captures.glob("*/edit-*/levels.json"))
                    self.assertEqual(len(reports), 2)
                    for report_path in reports:
                        report = json.loads(report_path.read_text())
                        for filename, timeline, expected in (("original.wav", "input", source),
                                                            ("final.wav", "output", output)):
                            interval = report[f"{timeline}_excerpt_in_recording"]
                            path = report_path.with_name(filename)
                            self.assertEqual(sf.info(path).subtype, subtype)
                            samples, capture_rate = sf.read(path, dtype=dtype)
                            self.assertEqual(capture_rate, rate)
                            np.testing.assert_array_equal(samples, expected[
                                interval["start_frame"]:interval["end_frame_exclusive"]
                            ])
                            metadata = report["files"][filename]
                            bounds = metadata["splice_in_file"]
                            splice = samples[bounds["start_frame"]:bounds["end_frame_exclusive"]]
                            normalized = splice.reshape(-1, channels).astype(float) / full_scale
                            np.testing.assert_allclose(metadata["splice_levels_per_channel"]["peak_dbfs"],
                                                       20 * np.log10(np.max(np.abs(normalized), axis=0)))
