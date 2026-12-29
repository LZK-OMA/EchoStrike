"""地点、敌情和数量的联合训练。只在显式提供的开发样本上运行。"""
from collections import Counter
import math
import random
import re

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from src.multiasr.clauses import landmarks
from src.multiasr.domain_frames import PlaceHead, PLACES, pad
from src.multiasr.lexicon import sounds


def phonemes(text):
    """地名整体编码，其余词用音节。相邻的 B、层数和量词须先区分。"""
    mapping, terms = landmarks()
    s = re.sub(r"B一(?=个|滴|把)", "B点一", text)
    s = re.sub(r"B二(?=个)", "B点二", s)
    s = re.sub(r"(?<![A-Z])([AB])\1+(?![A-Z])", lambda m: (m[1]+"点")*len(m[0]), s)
    s = re.sub(r"(?<![高空集眼之击])中(?![远路门间央弹闪烟])", "中路", s)
    s = s.replace("下坑", "下大坑").replace("台上", "平台上").replace("A平台上", "A台上")
    tokens, pos = [], 0
    for m in terms.finditer(s):
        if m.start() > pos:
            tokens.extend("s_" + p for p in sounds(s[pos:m.start()]))
        tokens.append(mapping[m[0]])
        pos = m.end()
    tokens.extend("s_" + p for p in sounds(s[pos:]))
    return tokens


def labels(records, vocabulary):
    units = [phonemes(r["transcript"]) for r in records]
    counts = Counter(x for i in vocabulary for x in units[i] if x not in PLACES)
    vocab = [*PLACES, "_"] + sorted(x for x, n in counts.items() if n >= 2)
    index = {k: i+1 for i, k in enumerate(vocab)}
    truth = [torch.tensor([index.get(x, index["_"]) for x in utterance], dtype=torch.long) for utterance in units]
    targets = torch.full((len(records), len(PLACES)), -1, dtype=torch.long)
    for i, row in enumerate(records):
        if row.get("calls") is None:
            targets[i] = -2  # 只有转写，没有可靠的语义标注。
            continue
        for call in row["calls"]:
            targets[i, PLACES.index(call["location"])] = call["count"] or 0
    return len(vocab), truth, targets


def objective(net, frames, transcripts, target):
    x, lengths = pad(frames)
    y, sizes = pad(transcripts)
    lex, scores, counts = net(x, lengths)
    ctc = F.ctc_loss(lex.log_softmax(-1).transpose(0, 1), y, lengths, sizes, zero_infinity=True)
    present = target >= 0
    loss = F.binary_cross_entropy_with_logits(scores, present.float(), reduction="none")
    weight = torch.where(present, 1-scores.sigmoid(), scores.sigmoid()).detach() + .08
    intent = (loss*weight*(1+6*present)*(target != -2)).sum()/len(frames)
    number = F.cross_entropy(counts[present], target[present]) if present.any() else 0.
    return ctc + .36*intent + .18*number


def train_head(folder, group, records, views, seed=7551):
    """四种观察共用同一份语义标签，合成语音只用于训练。"""
    torch.manual_seed(13318)
    actual = [i for i, r in enumerate(records) if r["split"] == "dev"]
    synth = [i for i, r in enumerate(records) if r["split"] == "synthetic"]
    classes, truth, targets = labels(records, synth or actual)
    net = PlaceHead(views[0][0].shape[1], classes)
    sample = torch.vstack([views[0][i] for i in (synth or actual)[::2]])
    net.avg.copy_(sample.mean(0))
    net.std.copy_(sample.std(0, unbiased=False).clamp(min=.05))
    del sample

    def phase(ids, epochs, lr, initial=False):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.025)
        for epoch in range(epochs):
            share = int(len(ids)*(.68 if epoch < epochs*.55 else .28))
            mixed = ids if initial else ids + random.sample(synth, min(share, len(synth)))
            order = sorted(mixed, key=lambda i: len(views[0][i])+random.random()*14)
            blocks = [order[i:i+56] for i in range(0, len(order), 56)]
            random.shuffle(blocks)
            for block in blocks:
                selected = random.choices(range(4), weights=(3, 2, 1, 1), k=len(block))
                loss = objective(net, [views[j][i] for i, j in zip(block, selected, strict=True)],
                                 [truth[i] for i in block], targets[block])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
                opt.step()
            opt.param_groups[0]["lr"] = lr*(.56+.44*math.cos(math.pi*epoch/epochs))
            if not initial and epoch+1 in (12, 23):
                index = 0 if epoch+1 == 12 else 1
                filename = folder / f"{group}.{index}.safetensors"
                if filename.exists():
                    raise FileExistsError(filename)
                save_file(net.state_dict(), str(filename))
                print(group, "完成第", epoch+1, "轮", flush=True)

    if synth:
        random.seed(13318)
        phase(synth, 10, .0032, initial=True)
    random.seed(seed)
    torch.manual_seed(seed)
    phase(actual, 23, .0019)
    return 2
