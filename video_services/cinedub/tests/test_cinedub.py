"""Offline tests. Run inside the CineDub image with no weights mounted."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import download
import runtime
import service


def make_ref(frequency):
    stream = io.BytesIO()
    wave = .22 * np.sin(2 * np.pi * frequency * np.arange(48000) / 24000)
    sf.write(stream, wave, 24000, format="WAV", subtype="PCM_16")
    return "voice.wav", stream.getvalue(), "audio/wav"


def clip(seconds):
    stream = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=black:s=64x64:r=25:d={seconds}",
         "-an", "-c:v", "libx264", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"],
        check=True, capture_output=True,
    )
    return "cut.mp4", stream.stdout, "video/mp4"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video = clip(2)
        cls.a, cls.b = make_ref(160), make_ref(320)
        cls.turns = [{"speaker": "A", "text": "Hi.", "direction": "whisper"},
                     {"speaker": "B", "text": "Hello."}, {"speaker": "A", "text": "Wait."}]
        cls.client = TestClient(service.app)

    def call(self, lines, video=None, **refs):
        return self.client.post("/dub", files={"video": video or self.video, **refs},
                                data={"turns": json.dumps(lines), "seed": "0"})

    def test_video_to_speech_with_two_references(self):
        def generate(video, seconds, caption, references, seed):
            self.assertEqual(seconds, 2)
            self.assertEqual(seed, 0)
            self.assertEqual([x.name for x in references], ["reference-0.wav", "reference-1.wav"])
            self.assertIn("The first speaker (whisper) says: <S>Hi.<E>", caption)
            self.assertTrue(caption.endswith("The first speaker says: <S>Wait.<E>"))
            self.assertEqual(caption.count("second speaker"), 1)
            self.assertTrue(all(x.is_file() for x in references))
            return .3 * np.sin(np.arange(int(seconds * runtime.RATE)) * .2)

        with patch.object(runtime, "dub", side_effect=generate) as run:
            response = self.call(self.turns, reference_a=self.a, reference_b=self.b)
        self.assertEqual(response.status_code, 200, response.text[:120] if not response.is_success else "")
        data, sr = sf.read(io.BytesIO(response.content))
        self.assertEqual((sr, data.shape), (16000, (32000,)))
        self.assertFalse(run.call_args.args[0].parent.exists())

    def test_no_silent_fallback(self):
        with patch.object(runtime, "dub") as run:
            for lines, refs in ((self.turns, {"reference_a": self.a}),
                                (self.turns[:1], {"reference_b": self.b}),
                                (self.turns[:1], {"reference_a": make_ref(0)}),
                                (self.turns[1:], {}), ([], {}),
                                ([{"speaker": "A", "text": " "}], {}),
                                ([{"speaker": "A", "text": "<S>bad<E>"}], {})):
                self.assertEqual(self.call(lines, **refs).status_code, 422)
            self.assertEqual(self.call(self.turns, video=clip(.5)).status_code, 422)
            self.assertEqual(self.call(self.turns, video=clip(11)).status_code, 422)
            self.assertEqual(self.call(self.turns, video=("bad.mp4", b"bad")).status_code, 422)
            run.assert_not_called()

    def test_missing_weights_tells_user_how_to_prepare_cache(self):
        with patch.object(download, "missing", return_value={download.CINEDUB: ["model"]}):
            response = self.call(self.turns)
            self.assertEqual(response.status_code, 503)
            self.assertIn("download.py", response.json()["detail"])

    def test_conditioning_keeps_dual_prompts_ordered_and_uses_video(self):
        api = Mock()
        row = runtime._condition(api, Path("clip.mp4"), 2., "script", ["1.wav", "2.wav"])
        api._load_multi_audio_prompt_tensor.assert_called_once_with(["1.wav", "2.wav"])
        self.assertEqual(row["task"], "VTS")
        self.assertEqual(row["text_prompt"], "clean speech")
        self.assertEqual(row["clip_feature"], row["sync_feature"])
        self.assertEqual(row["sync_feature"], "clip.mp4")
        self.assertNotIn("audio_prompt", runtime._condition(api, "clip.mp4", 2., "script", []))
        runtime._condition(api, "clip.mp4", 2., "script", ["one.wav"])
        api._load_audio_prompt_tensor.assert_called_once_with("one.wav")

    def test_pinned_video_reader_decodes_both_encoder_rates(self):
        from stable_audio_tools.models.conditioners import PostProcessConditioner

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "clip.mp4"
            path.write_bytes(self.video[1])
            for fps in (8, 25):
                frames = PostProcessConditioner._read_video_with_torio(None, str(path), fps=fps)
                self.assertEqual(frames.shape, (2 * fps, 3, 64, 64))

    def test_pinned_upstream_prompt_loader_and_cropped_output(self):
        import inference
        import torch

        model = SimpleNamespace(conditioner=SimpleNamespace(conditioners={
            "trans_cap": SimpleNamespace(tokenizer=lambda _: {"input_ids": [1]}, max_length=196)
        }))
        with tempfile.TemporaryDirectory() as root:
            one, two = Path(root) / "one.wav", Path(root) / "two.wav"
            one.write_bytes(self.a[1])
            two.write_bytes(self.b[1])
            with patch.object(runtime, "_load", return_value=(inference, model)), \
                    patch.object(inference, "generate_diffusion_cond",
                                 return_value=torch.linspace(-1., 1., 160000)[None, None]) as generate:
                out = runtime.dub("clip.mp4", 2.4, "script", [one, two], 42)
                args = generate.call_args.kwargs
                self.assertEqual(args["conditioning"][0]["audio_prompt"].shape, (1, 48000))
                self.assertEqual(args["seed"], 42)
                self.assertEqual(out.shape, (38400,))
                self.assertAlmostEqual(float(np.abs(out).max()), .98, places=5)

    def test_upstream_sampling_and_waveform_shape_without_weights(self):
        """Exercise the actual VAE, diffusion and sampler imports in a CPU-sized graph."""
        import inference
        import torch

        spec = json.loads(runtime.CONFIG.read_text())
        config = spec["model"]
        # Substitute scalar text conditioning and precomputed visual features
        # so the offline test never instantiates the gated encoders.
        for item in config["conditioning"]["configs"]:
            if item["type"] in ("t5", "gemma_t5"):
                item.update(type="number", config={"min_val": 0, "max_val": 100})
        for layer in ("encoder", "decoder"):
            config["pretransform"]["config"][layer]["config"].update(channels=4, c_mults=[1] * 5)
        config["diffusion"]["config"].update(embed_dim=64, depth=1, num_heads=1)
        model = inference.create_model_from_config(spec).eval().requires_grad_(False)
        row = dict(task="VTS", path="clip.mp4", seconds_start=0., seconds_total=4.,
                   text_prompt=1., trans_cap=2., clip_feature=torch.zeros(32, 1024),
                   sync_feature=torch.zeros(96, 768), audio_prompt=torch.rand(1, 48000))
        with torch.inference_mode():
            out = inference.generate_diffusion_cond(
                model=model, conditioning=[row], steps=2, cfg_scale=7., cfg_interval=(0., 1.),
                batch_size=1, sample_size=160000, seed=42, device="cpu",
                sampler_type="dpmpp-2m-sde", sigma_min=.03, sigma_max=1000, callback=None, scale_phi=0.,
            )
        self.assertEqual(out.shape, (1, 1, 160000))
        self.assertTrue(torch.isfinite(out).all())


class DownloadTests(unittest.TestCase):
    def test_gate_failure_prevents_all_downloads(self):
        absent = {id: names for id, (_, names) in download.FILES.items()}
        with patch.object(download, "missing", return_value=absent), \
                patch.dict(os.environ, HF_TOKEN="test"), \
                patch.object(download, "get_hf_file_metadata", side_effect=[None, OSError()]) as check, \
                patch.object(download, "hf_hub_download") as fetch:
            with self.assertRaisesRegex(download.SetupError, download.GEMMA):
                download.populate()
            self.assertEqual(check.call_count, 2)
            fetch.assert_not_called()

    def test_authentication_only_for_gated_files(self):
        absent = {id: names for id, (_, names) in download.FILES.items()}
        with patch.object(download, "missing", return_value=absent), \
                patch.dict(os.environ, HF_TOKEN="test"), \
                patch("builtins.print"), \
                patch.object(download, "get_hf_file_metadata"), \
                patch.object(download, "hf_hub_download") as fetch:
            download.populate()
            for call in fetch.call_args_list:
                repo = call.args[0]
                self.assertEqual(call.kwargs["token"], "test" if repo in download.GATED else False)
                self.assertEqual(call.kwargs["revision"], download.FILES[repo][0])

    def test_bad_checkpoint_never_loaded(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "step=300000.ckpt"
            path.write_bytes(b"wrong file")
            with self.assertRaisesRegex(download.SetupError, "SHA-256"):
                download.verify_checkpoint(path)
