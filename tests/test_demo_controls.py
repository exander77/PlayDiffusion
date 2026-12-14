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

    def test_voice_samples_and_conversion_have_separate_uploads_and_share_the_built_voices(self):
        import gradio as gr

        app = runpy.run_path(str(self.demo))
        with gr.Blocks(analytics_enabled=False) as blocks:
            app["build_modes"](blocks)
        components = {component.elem_id: component for component in blocks.blocks.values()
                      if getattr(component, "elem_id", None)}

        def tab_for(component):
            while component and not isinstance(component, gr.Tab):
                component = component.parent
            return component

        samples, conversion = components["voice-samples"], components["voice-replace"]
        self.assertIs(samples.parent, conversion.parent)
        for field in ("sample-audio", "sample-import-video", "sample-build", "sample-open-conversion"):
            self.assertIs(tab_for(components[field]), samples)
        for field in ("voice-source", "voice-import-video", "voice-target", "voice-speakers"):
            self.assertIs(tab_for(components[field]), conversion)
        publish = next(event for event in blocks.fns.values() if event.fn == app["sample_editor"].publish_samples)
        batch = publish.outputs[0]
        # The download list, default voice and per-speaker controls all follow this session's batch.
        consumers = [renderer for renderer in blocks.renderables if batch in renderer.inputs]
        self.assertCountEqual([tab_for(blocks.blocks[r.container_id]) for r in consumers],
                              [samples, conversion, conversion])

    def test_inpainting_models_follow_the_transcript_and_precede_word_selection(self):
        import gradio as gr

        app = runpy.run_path(str(self.demo))
        with gr.Blocks(analytics_enabled=False) as blocks:
            app["build_modes"](blocks)
        components = {component.elem_id: component for component in blocks.blocks.values()
                      if getattr(component, "elem_id", None)}
        picker = components["edit-inpaint-model"]
        self.assertTrue(picker.visible and picker.interactive)
        order = list(blocks.blocks.values())
        first_word = next(c for c in order if getattr(c, "label", None) == "First word to regenerate")
        self.assertLess(order.index(components["edit-word-table"]), order.index(picker))
        self.assertLess(order.index(picker), order.index(first_word))
        schema = app["InpaintInput"].model_json_schema()["properties"]["inpaint_backend"]
        self.assertEqual(picker.value, schema["default"])
        self.assertCountEqual([value for _, value in picker.choices], schema["enum"])
        run = next(event for event in blocks.fns.values() if event.fn == app["run_inpainter"])
        self.assertIn(picker, run.inputs)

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
                launch.assert_called_once()
                self.assertIs(launch.call_args.kwargs["share"], expected)

    def test_outdated_page_never_dispatches_a_gradio_event(self):
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Route
        from starlette.testclient import TestClient

        calls = []

        async def handler(request):
            calls.append(request.url.path)
            return JSONResponse({})

        with patch("gradio.Blocks.launch") as launch:
            demo = runpy.run_path(str(self.demo), run_name="__main__")
        options = launch.call_args.kwargs["app_kwargs"]
        application = Starlette(routes=[Route("/{path:path}", handler, methods=["GET", "POST"])], **options)
        with TestClient(application) as client:
            for path in ("/gradio_api/run/predict", "/gradio_api/queue/join"):
                old = client.post(path, headers={"X-PlayDiffusion-Page": "old-tab"})
                self.assertEqual(old.status_code, 409)
                self.assertEqual(old.headers["x-playdiffusion-reload"], "1")
            self.assertFalse(calls)
            current = client.post("/gradio_api/run/predict", headers={"X-PlayDiffusion-Page": demo["page_id"]})
            self.assertEqual(current.status_code, 200)
            self.assertEqual(client.post("/gradio_api/queue/join").status_code, 200)
            self.assertEqual(client.get("/gradio_api/app_id").status_code, 200)
            self.assertEqual(len(calls), 3)
