import importlib.util
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("gradio", "openai", "whisper_timestamped")),
                     "requires the demo dependencies")
class DemoControlTests(unittest.TestCase):
    demo = Path(__file__).resolve().parents[1] / "demo" / "gradio-demo.py"

    def test_cosyvoice_transcript_controls_follow_the_synthesis_mode(self):
        controls = runpy.run_path(str(self.demo))["tts_controls"]
        for backend in ("cosyvoice-tts", "cosyvoice-rl"):
            for mode in ("Auto", "Cross-lingual"):
                with self.subTest(backend=backend, mode=mode):
                    *other, cosy, prompt, hint = controls(backend, True, mode)
                    self.assertFalse(any(group["visible"] for group in other))
                    self.assertTrue(cosy["visible"])
                    self.assertEqual(prompt["visible"], mode == "Auto")
                    self.assertIn(f"--profile {backend} ", hint["value"])
        *_, cosy, prompt, _ = controls("f5-tts", True, "Cross-lingual")
        self.assertFalse(cosy["visible"])
        self.assertTrue(prompt["visible"])

    def test_advanced_sliders_match_both_request_models(self):
        import gradio as gr

        app = runpy.run_path(str(self.demo))
        with gr.Blocks(analytics_enabled=False):
            sliders = app["create_advanced_options_accordion"]()[:6]
        for model in (app["InpaintInput"], app["TTSInput"]):
            fields = model.model_json_schema()["properties"]
            names = ("num_steps", "init_temp", "init_diversity", "guidance", "rescale", "topk")
            for name, slider in zip(names, sliders, strict=True):
                with self.subTest(model=model.__name__, field=name):
                    field = fields[name]
                    self.assertEqual((slider.minimum, slider.maximum, slider.value),
                                     (field["minimum"], field["maximum"], field["default"]))

    def test_standalone_sharing_requires_explicit_opt_in(self):
        import gradio as gr

        for value, expected in ((None, False), ("False", False), ("True", True)):
            with self.subTest(value=value), patch.dict(os.environ), patch.object(gr.Blocks, "launch") as launch:
                if value is None:
                    os.environ.pop("GRADIO_SHARE", None)
                else:
                    os.environ["GRADIO_SHARE"] = value
                runpy.run_path(str(self.demo), run_name="__main__")
                launch.assert_called_once_with(share=expected)
