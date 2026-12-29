"""本地 Qwen3-ASR 低秩适配。只训练解码器的查询和值投影分支。"""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .domain_score import Reading

PROMPT = "CS2 沙二队内语音"


class Projection(nn.Module):
    """保持原权重冻结，独立保存小矩阵，便于更换本地适配参数。"""

    def __init__(self, layer, rank=8):
        super().__init__()
        self.base = layer
        self.u = nn.Parameter(torch.empty(rank, layer.in_features, device=layer.weight.device))
        self.v = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))
        self.dropout = nn.Dropout(.06)
        nn.init.kaiming_uniform_(self.u, a=sqrt(5))

    def forward(self, x):
        residual = F.linear(self.dropout(x), self.u.to(x.dtype))
        return self.base(x) + F.linear(residual, self.v.to(x.dtype)) * 2.


def batches(lengths, limit=2100, size=24):
    """长度相近的样本按补齐后的总词元数分批，返回原顺序的下标。"""
    block = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if block and (len(block) >= size or (len(block)+1)*lengths[i] > limit):
            yield block
            block = []
        block.append(i)
    if block:
        yield block


class SpeechAdapter:
    def __init__(self, net):
        self.net = net
        self.thinker = net.model.thinker
        self.model = self.thinker.model
        self.thinker.requires_grad_(False)
        self.weights = {}
        for i, layer in enumerate(self.model.layers):
            for kind in ("q", "v"):
                attr = kind + "_proj"
                module = Projection(getattr(layer.self_attn, attr))
                setattr(layer.self_attn, attr, module)
                for name in ("u", "v"):
                    self.weights[f"l{i:02}.{kind}.{name}"] = getattr(module, name)
        self.model.eval()
        self.tokenizer = net.processor.tokenizer
        self.end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.prompt = net._build_text_prompt(context=PROMPT, force_language="Chinese")
        self.audio = self.thinker.config.audio_token_id
        ids = self.tokenizer.encode(self.prompt, add_special_tokens=False)
        if ids.count(self.audio) != 1 or self.end != 151645:
            raise ValueError("无法确认本地模型提示词和终止词元")
        cut = ids.index(self.audio)
        self.left, self.right = ids[:cut], ids[cut+1:]
        self.device = net.model.device

    @torch.no_grad()
    def load(self, state):
        if state.keys() != self.weights.keys():
            raise ValueError("适配参数与本地模型层不对应")
        for key, w in self.weights.items():
            if state[key].shape != w.shape or not torch.isfinite(state[key]).all():
                raise ValueError("无效的低秩参数")
        for key, w in self.weights.items():
            w.copy_(state[key])
        self.model.eval()

    @torch.no_grad()
    def encode(self, waves):
        """编码与解码分离，同一波形在不同适配器下只编码一次。"""
        features = []
        for start in range(0, len(waves), 12):
            wave = waves[start:start+12]
            inp = self.net.processor(text=[self.prompt]*len(wave), audio=wave, return_tensors="pt", padding=True)
            inp = inp.to(self.device).to(self.net.model.dtype)
            hidden = self.thinker.get_audio_features(input_features=inp.input_features,
                                                     feature_attention_mask=inp.feature_attention_mask)
            sizes = (inp.input_ids == self.audio).sum(1).tolist()
            if min(sizes) <= 0 or sum(sizes) != len(hidden) or not hidden.isfinite().all():
                raise ValueError("无效的声学词元")
            features.extend(h.cpu() for h in hidden.split(sizes))
        return features

    def _tokens(self, h):
        return self.left + [self.audio]*len(h) + self.right

    def _embeddings(self, frames, ids):
        tokens = torch.tensor(ids, device=self.device)
        x = self.thinker.get_input_embeddings()(tokens)
        audio = torch.cat(frames).to(device=x.device, dtype=x.dtype)
        return x.masked_scatter((tokens == self.audio)[:, :, None], audio)

    def losses(self, frames, texts):
        """含结束词元的逐词负对数似然，不计算提示、音频或补齐位置。"""
        sequences, labels = [], []
        for h, text in zip(frames, texts, strict=True):
            prefix = self._tokens(h)
            target = self.tokenizer.encode(text, add_special_tokens=False)
            if any(x in target for x in (self.audio, self.end)):
                raise ValueError("转写不能包含音频或终止词元")
            sequences.append(prefix + target)
            labels.append([-100]*(len(prefix)-1) + target + [self.end])
        width = max(map(len, sequences))
        x = self._embeddings(frames, [q + [self.end]*(width-len(q)) for q in sequences])
        y = torch.tensor([q + [-100]*(width-len(q)) for q in labels], device=self.device)
        out = self.model(inputs_embeds=x, use_cache=False, return_dict=True)
        active = y != -100
        logits = self.thinker.lm_head(out.last_hidden_state[active])
        loss = F.cross_entropy(logits.float(), y[active], reduction="none")
        return loss, active.sum(1)

    @staticmethod
    def decode_limit(frame_count):
        """对每一段独立限长，避免同批长句使短语音多生成若干词元。"""
        return min(56, max(10, frame_count+2))

    @torch.inference_mode()
    def _decode(self, frames, key):
        ids = [self._tokens(h) for h in frames]
        sizes = torch.tensor(list(map(len, ids)), device=self.device)
        width = max(map(len, ids))
        x = self._embeddings(frames, [[self.end]*(width-len(q)) + q for q in ids])
        mask = (torch.arange(width-1, -1, -1, device=self.device)[None] < sizes[:, None]).long()
        pos = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
        done = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        cache, words, probs = None, [], []
        limits = [self.decode_limit(len(h)) for h in frames]
        for _ in range(max(limits)):
            out = self.model(inputs_embeds=x, attention_mask=mask, position_ids=pos, use_cache=True,
                             return_dict=True, past_key_values=cache)
            cache = out.past_key_values
            logits = self.thinker.lm_head(out.last_hidden_state[:, -1]).float()
            confidence, token = logits.log_softmax(-1).max(-1)
            token = token.masked_fill(done, self.end)
            words.append(token)
            probs.append(confidence)
            done |= token.eq(self.end)
            if done.all():
                break
            x = self.thinker.get_input_embeddings()(token[:, None])
            mask = torch.cat([mask, mask[:, -1:]], dim=1)
            pos = pos[:, -1:]+1
        confidence = torch.stack(probs, dim=1)
        for j, tokens in enumerate(torch.stack(words, dim=1).tolist()):
            if self.end not in tokens[:limits[j]]:
                yield None
                continue
            stop = tokens.index(self.end)
            text = self.tokenizer.decode(tokens[:stop], skip_special_tokens=True)
            yield Reading(key, text, float(confidence[j, :stop+1].mean().exp()))

    def decode(self, frames, key):
        self.model.eval()
        result = [None]*len(frames)
        for ids in batches([len(self._tokens(h)) for h in frames]):
            for i, reading in zip(ids, self._decode([frames[j] for j in ids], key), strict=True):
                result[i] = reading
        return result
