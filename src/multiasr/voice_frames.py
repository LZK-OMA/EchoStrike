"""Local SenseVoice syllable evidence for short, disputed radio calls."""
import re
from functools import lru_cache
from math import log

import numpy as np
from scipy.special import softmax

from experiments import asr4_floor_ctc as ctc
from experiments.prepare_asr4 import sha256

# Chinese readings of letter names in radio speech. L also needs the 位
# suffix and separate evidence for an audible action.
_READINGS = {"A": ("ei", "ai", "yi"), "L": ("el", "ai", "ei"), "B": ("bi",),
             "走": ("zou", "zhou"), "草": ("cao", "chao", "shao")}


@lru_cache(maxsize=4096)
def syllable(token):
    from src.correction.phonetics import syllables

    if re.fullmatch("[a-zA-Z\u4e00-\u9fff]", token):
        return syllables(token)[0].rstrip("12345")
    return ""


def align(frames, word, *, clipped=False):
    """Maximise ordered syllable peaks, without reusing a frame or filling in a vowel.

    A local keyword measure, not a full transcript likelihood. Sparse blank or
    unmatched frames between syllables can be skipped. An explicitly clipped
    first syllable can lose its initial but not its entire rhyme.
    """
    if not word or len(word) > len(frames):
        return (0.,) * len(word)
    best = [(0., ())] + [(-float("inf"), ())] * len(word)
    targets = [_READINGS.get(ch, (syllable(ch),)) for ch in word]
    for frame in frames:
        for n in range(len(word), 0, -1):
            cost, path = best[n-1]
            if clipped and n == 1:
                rhyme = targets[0][0][-2:]
                mass = sum(p for phone, p in frame.items() if phone.endswith(rhyme))
            else:
                mass = sum(frame.get(k, 0.) for k in targets[n-1] if k)
            score = cost + log(max(mass, 1e-9))
            if score > best[n][0]:
                best[n] = (score, path + (mass,))
    return best[-1][1]


def _syllable_frames(logits, tokens):
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("Invalid acoustic frame scores")
    frames = []
    for vector in softmax(logits, axis=1):
        frame = {}
        for i in np.flatnonzero(vector > .0003):
            if i and (key := syllable(tokens[i].strip("▁"))):
                frame[key] = frame.get(key, 0.) + float(vector[i])
        frames.append(frame)
    return frames


class VoiceFrames:
    """Same local checkpoint and greedy decoding as the frozen floor probe.

    Expose a second view of the very same model for keyword scoring, without
    loading another ONNX session or making changes to the frozen probe.
    """
    def __init__(self):
        import onnxruntime as ort

        folder = ctc.ROOT / "models/sensevoice-2024"
        hashes = {k: sha256(folder / k) for k in ("model.int8.onnx", "tokens.txt")}
        ctc.cn.check_weights(ctc.cn.SENSE, hashes)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.int8.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokens = {}
        for line in (folder / "tokens.txt").read_text("utf8").splitlines():
            token, index = line.rsplit(" ", 1)
            self.tokens[int(index)] = token
        meta = self.session.get_modelmeta().custom_metadata_map
        self.mu, self.inv = [np.fromstring(meta[k], sep=",", dtype=np.float32)
                             for k in ("neg_mean", "inv_stddev")]
        if (self.mu.shape != (560,) or self.inv.shape != (560,) or meta["model_type"] != "sense_voice_ctc"
                or meta["lfr_window_size"] != "7" or meta["lfr_window_shift"] != "6"):
            raise ValueError("Unexpected SenseVoice frame model")
        self.lang = np.array([meta["lang_zh"]], np.int32)
        self.norm = np.array([meta["without_itn"]], np.int32)

    def _logits(self, samples):
        x = ctc.features(samples, self.mu, self.inv)
        feed = dict(x=x[None, :, :], x_length=np.array([len(x)], np.int32),
                    language=self.lang, text_norm=self.norm)
        # The first four output frames are task tags.
        return self.session.run(None, feed)[0][0][4:]

    def __call__(self, samples):
        return ctc.greedy(self._logits(samples), self.tokens)

    def observe(self, samples):
        logits = self._logits(samples)
        return dict(text=ctc.greedy(logits, self.tokens), frames=_syllable_frames(logits, self.tokens))
