import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException, UploadFile

import service


def upload(data, rate=service.RATE):
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return UploadFile(buffer, filename="unused.wav")


class ServiceTests(unittest.TestCase):
    def test_optional_controls_require_support_and_only_echo_supplied_values(self):
        x = np.ones(service.RATE, dtype=np.float32)
        for flag, options, headers in (
            ("SUPPORTS_COSY_OPTIONS", {"cosy_guidance": 0., "cosy_steps": 20},
             {"X-Cosy-Guidance": "0.0", "X-Cosy-Steps": "20"}),
            ("SUPPORTS_COSY_OPTIONS", {"cosy_steps": 5}, {"X-Cosy-Steps": "5"}),
            ("SUPPORTS_HUMANENESS", {"humaneness_seed": 0}, {"X-Humaneness-Seed": "0"}),
        ):
            with self.subTest(options=options), patch.object(service, "convert", return_value=(service.RATE, x)) as convert:
                with patch.object(service.runtime, flag, False, create=True):
                    with self.assertRaises(HTTPException) as error:
                        service.convert_wav(upload(x), upload(x), **options)
                    self.assertEqual(error.exception.status_code, 422)
                    convert.assert_not_called()
                with patch.object(service.runtime, flag, True, create=True):
                    response = service.convert_wav(upload(x), upload(x), **options)
                self.assertEqual(convert.call_args.kwargs, options)
                for header in ("X-Cosy-Guidance", "X-Cosy-Steps", "X-Humaneness-Seed"):
                    self.assertEqual(response.headers.get(header), headers.get(header))

    def test_reference_context_is_forwarded_and_confirmed_only_when_supported(self):
        x = np.ones(service.RATE, dtype=np.float32)
        with patch.object(service, "convert", return_value=(service.RATE, x)) as convert:
            with patch.object(service.runtime, "SUPPORTS_REFERENCE_CONTEXT", False, create=True):
                with self.assertRaises(HTTPException) as error:
                    service.convert_wav(upload(x), upload(x), reference_context=True)
                self.assertEqual(error.exception.status_code, 422)
                convert.assert_not_called()
            with patch.object(service.runtime, "SUPPORTS_REFERENCE_CONTEXT", True, create=True):
                response = service.convert_wav(upload(x), upload(x), reference_context=True)
            self.assertEqual(convert.call_args.kwargs, {"reference_context": True})
            self.assertEqual(response.headers["X-Reference-Context"], "1")

    def test_mono_float_round_trip_without_loading_weights(self):
        x = .5 * np.sin(.1 * np.arange(service.RATE)).astype("float32")
        paths = []

        def convert(source, reference):
            paths.extend((source, reference))
            for path, target in zip(paths, (x, -x)):
                y, rate = sf.read(path, dtype="float32")
                self.assertEqual(rate, service.RATE)
                np.testing.assert_array_equal(y, target)
            return service.RATE, -x

        with patch.object(service, "convert", side_effect=convert):
            self.assertEqual(service.health(), {"status": "ok"})
            response = service.convert_wav(upload(x), upload(-x))
        self.assertTrue(all(not path.exists() for path in paths))
        with sf.SoundFile(io.BytesIO(response.body)) as out:
            self.assertEqual((out.samplerate, out.subtype), (service.RATE, "FLOAT"))
            np.testing.assert_array_equal(out.read(), -x)

    def test_bad_audio_is_rejected_before_model_load(self):
        x = np.ones(service.RATE)
        with patch.object(service, "convert") as convert:
            for src, ref in [(upload(x, 8000), upload(x)), (upload(x), upload(x[:-1])),
                             (upload(x * np.nan), upload(x)), (upload(np.stack([x, x], 1)), upload(x)),
                             (UploadFile(io.BytesIO(b"bad")), upload(x))]:
                with self.assertRaises(HTTPException) as error:
                    service.convert_wav(src, ref)
                self.assertEqual(error.exception.status_code, 422)
            convert.assert_not_called()
