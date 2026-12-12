import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from scipy.signal import correlate
from mock_token_render import GROWTH_TOKENS, TOKEN_RATE, report_token_span

from playdiffusion import InpaintInput, PlayDiffusion


class LocalAudioMixTest(unittest.TestCase):
    rate = 16000
    change_index = 10

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "recording.wav"
        self.times = [
            {"word": f"word{i}", "start": i + 0.15, "end": i + 0.72}
            for i in range(20)
        ]
        words = [entry["word"] for entry in self.times]
        edited = words.copy()
        edited[self.change_index] = "replacement"
        self.request = InpaintInput(audio=str(self.path), input_text=" ".join(words),
                                    output_text=" ".join(edited), input_word_times=self.times,
                                    preserve_neighbor_words=False)
        self.engine = PlayDiffusion.__new__(PlayDiffusion)
        self.engine.frame_rate = 50
        self.engine.static_word_buffer = 5
        self.engine.dynamic_word_buffer = 1
        self.engine.break_spacing_time = 0.5

    def speech(self, times, frames, replacement=False):
        signal = np.zeros(frames)
        for word in times:
            start = round(word["start"] * self.rate)
            end = min(frames, round(word["end"] * self.rate))
            frequency = 300 if replacement and word["word"] == "word10" else 180
            t = np.arange(end - start) / self.rate
            signal[start:end] = 2200 * np.sin(2 * np.pi * frequency * t)
        return signal

    def render(self, noise_level, render_gain=2.0, silent_context=False, rendered_noise=0,
               replacement_gain=1.0):
        frames = len(self.times) * self.rate
        rng = np.random.default_rng(2026)
        noise = rng.normal(0, noise_level, size=(frames, 2))
        speech = self.speech(self.times, frames)
        source = noise if silent_context else noise + speech[:, None] * [0.8, 1.2]
        source = np.rint(source).astype(np.int16)
        sf.write(self.path, source, self.rate)

        def vocoder(request, edit_spans, *, preserve_neighbor_words=False):
            report_token_span(request, edit_spans)
            duration = sf.info(request.audio).frames
            generated = self.speech(request.input_word_times, duration, replacement=True) * render_gain
            changed = next(w for w in request.input_word_times if w["word"] == "word10")
            generated[round(changed["start"] * self.rate):round(changed["end"] * self.rate)] *= replacement_gain
            if rendered_noise:
                generated += np.random.default_rng(16).normal(0, rendered_noise, size=duration)
            if silent_context:
                # Only the new word has energy. There is no useful level reference.
                generated[:round(changed["start"] * self.rate)] = 0
                generated[round(changed["end"] * self.rate):] = 0
            return self.rate, np.rint(generated).astype(np.int16)

        self.engine._inpaint_full = Mock(side_effect=vocoder)
        _, output = self.engine.inpaint(self.request)
        np.testing.assert_array_equal(output[:5*self.rate], source[:5*self.rate])
        np.testing.assert_array_equal(output[-5*self.rate:], source[-5*self.rate:])
        return source, output

    @staticmethod
    def rms(signal):
        return np.sqrt(np.mean(signal.astype(np.float64) ** 2, axis=0))

    def test_patch_matches_nearby_voice_level_and_channel_balance(self):
        for gain in (2.0, 0.5):
            with self.subTest(render_gain=gain):
                source, output = self.render(noise_level=15, render_gain=gain)
                voiced = slice(round(10.3 * self.rate), round(10.6 * self.rate))
                ratio = self.rms(output[voiced]) / self.rms(source[voiced])
                np.testing.assert_allclose(ratio, np.ones(2), rtol=0.15)

    def test_dry_synthesis_carries_stereo_room_tone_through_word_gap(self):
        source, output = self.render(noise_level=70)
        pause = slice(round(10.81 * self.rate), round(11.04 * self.rate))
        ratio = self.rms(output[pause]) / self.rms(source[pause])
        self.assertTrue(np.all((ratio > 0.4) & (ratio < 1.6)), ratio)
        self.assertGreater(self.rms(np.diff(output[pause].astype(np.float64), axis=1))[0], 25)

    def test_only_the_replaced_word_is_too_loud(self):
        source, output = self.render(noise_level=15, render_gain=1, replacement_gain=2.4)
        voiced = slice(round(10.3 * self.rate), round(10.6 * self.rate))
        np.testing.assert_allclose(self.rms(output[voiced]) / self.rms(source[voiced]),
                                   np.ones(2), rtol=0.15)

    def test_synthesis_with_background_does_not_double_its_noise_power(self):
        source, output = self.render(noise_level=70, rendered_noise=140)
        pause = slice(round(10.81 * self.rate), round(11.04 * self.rate))
        ratio = self.rms(output[pause]) / self.rms(source[pause])
        # Accounting for the 0.8 and 1.2 channel gains, adding the full
        # source ambience again would bring the louder channel to ~1.56.
        self.assertTrue(np.all((ratio > 0.8) & (ratio < 1.35)), ratio)

    def test_silent_context_keeps_generated_speech_and_quiet_gaps(self):
        _, output = self.render(noise_level=0, silent_context=True)
        center = output[round(10.3 * self.rate):round(10.6 * self.rate)]
        peak = np.max(np.abs(center.astype(np.int32)))
        self.assertGreater(peak, 2000)
        self.assertLess(peak, 8000)
        np.testing.assert_array_equal(output[round(10.85 * self.rate):11*self.rate], 0)

    def test_excess_rendered_hiss_is_attenuated_without_muting_speech(self):
        source, output = self.render(noise_level=15, rendered_noise=250)
        pause = slice(round(10.81 * self.rate), round(11.04 * self.rate))
        # The 2x speech gain calibrates the raw hiss to about 100/150 counts.
        self.assertTrue(np.all(self.rms(output[pause]) < np.array([80, 120])))
        voiced = slice(round(10.3 * self.rate), round(10.6 * self.rate))
        np.testing.assert_allclose(self.rms(output[voiced]) / self.rms(source[voiced]),
                                   np.ones(2), rtol=0.15)

    def test_delayed_voiced_context_does_not_cancel_at_either_splice(self):
        # A half-cycle timing error is enough to cancel a vowel at the
        # midpoint of a crossfade. Use slightly varying pitch to avoid
        # relying on an exact integer period in the alignment search.
        t = np.arange(len(self.times) * self.rate) / self.rate
        phase = 2 * np.pi * 163 * t + np.sin(2 * np.pi * 3 * t)
        source = np.rint(3000 * np.sin(phase) + 600 * np.sin(2 * phase)).astype(np.int16)
        sf.write(self.path, source, self.rate)

        def delayed_render(request, edit_spans, *, preserve_neighbor_words=False):
            report_token_span(request, edit_spans, GROWTH_TOKENS)
            context, rate = sf.read(request.audio, dtype="float32")
            delay = round(0.003 * rate)
            # Context on either side has a different time offset, as can
            # happen when the duration of a replacement also changes.
            left = np.roll(context, delay)
            right = np.roll(context, -delay)
            changed = next(w for w in request.input_word_times if w["word"] == "word10")
            a, b = (round(changed[key] * rate) for key in ("start", "end"))
            growth = GROWTH_TOKENS * rate // TOKEN_RATE
            replacement = np.sin(np.arange(b - a + growth) * (2 * np.pi * 310 / rate)) * 0.1
            return rate, np.rint(32768 * np.concatenate((left[:a], replacement, right[b:]))).astype(np.int16)

        self.engine._inpaint_full = Mock(side_effect=delayed_render)
        (rate, output), (span,) = self.engine.inpaint_with_spans(self.request)
        window = rate // 100
        for src, dst, direction in ((span.input_start, span.output_start, 1),
                                    (span.input_end, span.output_end, -1)):
            ratios = []
            for step in range(10):
                offset = step * window if direction == 1 else -(step + 1) * window
                a = round(src * rate) + offset
                b = round(dst * rate) + offset
                ratios.append(self.rms(output[b:b + window]) / self.rms(source[a:a + window]))
            with self.subTest(boundary=direction):
                self.assertGreater(min(ratios), 0.75)

    def test_restored_room_tone_has_no_short_audible_loop(self):
        _, output = self.render(noise_level=70)
        # Cancel the synthetic centre-panned voice to isolate the stereo
        # room tone and look for a repeated snippet in the patched region.
        region = output[9 * self.rate : 11 * self.rate].astype(np.float64)
        side = 1.5 * region[:, 0] - region[:, 1]
        side -= side.mean()
        self.assertGreater(self.rms(side), 30)
        correlations = correlate(side, side, mode="full", method="fft")[len(side) - 1:]
        energy = np.concatenate(([0.0], np.cumsum(side ** 2)))
        lags = np.arange(self.rate // 10, self.rate)
        norm = np.sqrt(energy[len(side) - lags] * (energy[-1] - energy[lags]))
        self.assertLess(np.max(np.abs(correlations[lags]) / norm), 0.3)


if __name__ == "__main__":
    unittest.main()
