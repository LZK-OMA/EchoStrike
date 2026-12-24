"""Independent Mandarin decoding with a local, trusted Whisper checkpoint."""


class WhisperBaseline:
    def __init__(self, checkpoint, device, *, initial_prompt=None):
        self.checkpoint = checkpoint.resolve(strict=True)
        self.device = device
        self.initial_prompt = initial_prompt
        self.model = None

    def __call__(self, samples):
        if self.model is None:
            import torch
            import whisper

            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = whisper.load_model(str(self.checkpoint), device=self.device)

        result = self.model.transcribe(
            samples, language="zh", task="transcribe", temperature=0,
            initial_prompt=self.initial_prompt, condition_on_previous_text=False,
            verbose=None, fp16=self.device == "cuda",
        )
        return result["text"].strip()
