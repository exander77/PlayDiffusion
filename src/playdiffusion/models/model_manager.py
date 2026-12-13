import os
from threading import Lock


class PlayDiffusionModelManager:
    def __init__(self, preset: dict, device):
        self.preset = preset
        self.voice_encoder_kwargs = preset["voice_encoder"]
        self.vocoder_kwargs = preset["vocoder"]
        self.tokenizer_kwargs = preset["tokenizer"]
        self.speech_tokenizer_kwargs = preset["speech_tokenizer"].copy()
        self.inpainter_kwargs = preset["inpainter"]
        self.device = device

        self.speech_tokenizer_sample_rate = self.speech_tokenizer_kwargs.pop("sample_rate")
        self._models = {}
        self._load_lock = Lock()

    def _model(self, name, loader, config):
        if name in self._models:
            return self._models[name]

        import torch

        # Several Gradio panels can share a manager. Only publish a successful
        # load, after any work on the requesting thread's stream has finished.
        with self._load_lock:
            if name not in self._models:
                options = {k: os.fspath(v) if isinstance(v, os.PathLike) else v for k, v in config.items()}
                with torch.inference_mode(False):
                    model = loader(options)
                if torch.device(self.device).type == "cuda" and torch.cuda.is_initialized():
                    torch.cuda.current_stream(self.device).synchronize()
                self._models[name] = model
            return self._models[name]

    @property
    def tokenizer(self):
        return self._model("tokenizer", self.load_tokenizer, self.tokenizer_kwargs)

    @property
    def speech_tokenizer(self):
        return self._model("speech_tokenizer", self.load_speech_tokenizer, self.speech_tokenizer_kwargs)

    @property
    def voice_encoder(self):
        return self._model("voice_encoder", self.load_voice_encoder, self.voice_encoder_kwargs)

    @property
    def vocoder(self):
        return self._model("vocoder", self.load_vocoder, self.vocoder_kwargs)

    @property
    def inpainter(self):
        return self._model("inpainter", self.load_inpainter, self.inpainter_kwargs)

    def load_vocoder(self, config: dict):
        from playdiffusion.models.vocoder.ldm_bigvgan import load_ldm_bigvgan

        print(f"Using vocoder checkpoint: {config['checkpoint']}")

        return load_ldm_bigvgan(
            **config,
            device=self.device,
        )

    def load_tokenizers(
        self,
        tokenizer_config: dict,
        speech_tokenizer_config: dict,
    ):
        return self.load_tokenizer(tokenizer_config), self.load_speech_tokenizer(speech_tokenizer_config)

    def load_tokenizer(self, config: dict):
        from playdiffusion.models.tokenizer.pp_tokenizer import PPTokenizer

        print("Loading tokenizer")
        return PPTokenizer(**config, device=self.device)

    def load_speech_tokenizer(self, config: dict):
        from playdiffusion.models.speech_tokenizer.speech_tokenizer import SpeechTokenizer

        print("Loading speech tokenizer")
        return SpeechTokenizer(**config, device=self.device)

    def load_voice_encoder(self, config: dict):
        from playdiffusion.models.ar.conditioning_encoder import ConditioningEncoder
        from playdiffusion.models.ar.conditioning_encoder_sampler import ConditioningEncoderSampler
        import torch

        saved_dict = torch.load(config['checkpoint'], map_location='cpu', weights_only=False)

        config = saved_dict['config']
        voice_encoder = ConditioningEncoder(
            config['mel_dim'],
            config['model_dim'],
            config['voice_encoder_depth']
        )

        voice_encoder.load_state_dict(saved_dict['model_state_dict'])

        sampler = ConditioningEncoderSampler(voice_encoder)
        sampler.model = sampler.model.eval().to(self.device)

        return sampler.to(self.device)

    def load_mel(self):
        from playdiffusion.models.mel_spectrogram.mel import MelSpectrogram

        return MelSpectrogram.load_preset()

    def load_inpainter(self, config: dict):
        from playdiffusion.models.inpainter.masklm_text import load_maskgct_inpainter

        print(f"Using inpainter checkpoint: {config['checkpoint']}")
        return load_maskgct_inpainter(**config, device=self.device)
