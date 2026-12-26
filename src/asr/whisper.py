"""Independent Mandarin decoding with a local, trusted Whisper checkpoint."""
import unicodedata


def excessive_prompt_text(text, duration_ms):
    """Use only decoded text and clip length, never a reference or player state."""
    count = sum(c.isalnum() for c in unicodedata.normalize("NFKC", text))
    return count > max(24, 12 * duration_ms / 1000)


class WhisperBaseline:
    def __init__(self, checkpoint, device, *, initial_prompt=None, guard_prompt=False):
        if guard_prompt and not initial_prompt:
            raise ValueError("Prompt fallback requires a prompt")
        self.checkpoint = checkpoint.resolve(strict=True)
        self.device = device
        self.initial_prompt = initial_prompt
        self.guard_prompt = guard_prompt
        self.retries = 0
        self.model = None

    def load(self):
        """Load once, separately from warm-up and timed decoding."""
        if self.model is None:
            import torch
            import whisper

            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = whisper.load_model(str(self.checkpoint), device=self.device)

    def _decode(self, samples, **options):
        self.load()
        kwargs = dict(language="zh", task="transcribe", temperature=0,
                      condition_on_previous_text=False, verbose=None, fp16=self.device == "cuda", **options)
        result = self.model.transcribe(samples, initial_prompt=self.initial_prompt, **kwargs)
        if self.guard_prompt and excessive_prompt_text(result["text"], len(samples) / 16):
            self.retries += 1
            result = self.model.transcribe(samples, initial_prompt=None, **kwargs)
        return result

    def __call__(self, samples):
        return self._decode(samples)["text"].strip()

    def timed(self, samples):
        result = self._decode(samples, word_timestamps=True)
        words = [{"word": w["word"], "start_ms": round(w["start"] * 1000),
                  "end_ms": round(w["end"] * 1000)}
                 for segment in result["segments"] for w in segment.get("words", [])]
        return result["text"].strip(), words
