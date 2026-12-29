"""用帧级 CTC 检查地点发音，同时估计报敌情和人数的证据。"""
import torch
from torch import nn
from torch.nn import functional as F

# 保持旧标注的词序。旧别名 B 小和相对称谓“我们家”不在此处转成地图位置。
PLACES = tuple("""
long_a long_doors short_a site_a a_platform a_ramp blue_car pit under_platform
site_b b1 b2 b_tunnels b_doors short_b dog_hole ct_spawn t_spawn mid mid_doors
top_mid dark_path l_corner x_box sand barrels backyard blue_box big_box ac_unit
yellow_car car ninja home
""".split())


def pad(values):
    return (nn.utils.rnn.pad_sequence(values, batch_first=True),
            torch.tensor([len(x) for x in values], dtype=torch.long))


def normalized(frames):
    return F.layer_norm(frames.float(), (frames.shape[-1],)).reshape(len(frames), -1)


def landmark_peaks(scores, lengths):
    """用两个分开的峰核对重复报点。连续高分帧和批内补齐都不能充当第二次发音。"""
    pos = torch.arange(scores.shape[1], device=scores.device)[None, :, None]
    length = lengths[:, None, None]
    values = scores.masked_fill(pos >= length, 0.)
    peak, index = values.max(1)
    gap = (index[:, None] - pos).abs()
    separate = (gap >= 3) & (gap > .225 * length)
    return peak, values.masked_fill(~separate, 0.).amax(1)


class PlaceHead(nn.Module):
    """一个共享时间卷积，三个输出分别负责发音、语义和计数。"""

    def __init__(self, width, classes, d=176):
        super().__init__()
        self.register_buffer("avg", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.encoder = nn.Sequential(nn.Dropout(.2), nn.Linear(width, d), nn.LayerNorm(d), nn.SiLU())
        self.temp = nn.Sequential(nn.Dropout(.2), nn.Conv1d(d, d, 3, padding=1), nn.SiLU(), nn.Dropout(.12))
        self.ctc = nn.Linear(d, classes+1)
        self.tok = nn.Sequential(nn.Dropout(.12), nn.Linear(d, d), nn.SiLU())
        self.local = nn.Linear(d, len(PLACES))
        self.global_ = nn.Sequential(nn.Linear(d*2+1, d//2), nn.SiLU(), nn.Dropout(.15), nn.Linear(d//2, 2))
        self.num = nn.Linear(d, 6)
        with torch.no_grad():
            self.ctc.bias[0] = 3
            self.local.bias.fill_(-4)

    def forward(self, h, lengths, side=None):
        valid = (torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None])[:, :, None]
        x = self.encoder(((h-self.avg)/self.std).clamp(-5., 5.)) * valid
        z = x + self.temp(x.transpose(1, 2)).transpose(1, 2) * valid
        state = z + self.tok(z)
        key = self.local(state).masked_fill(~valid, -1e4)
        attention = (key*1.8).softmax(1).transpose(1, 2)
        # 推理阶段始终只使用音频，实际阵营由外层在开口时间再核对。
        if side is None:
            side = h.new_zeros(len(h), 1)
        # 线性层的偏置会让空帧非零。批内其他语音再长也不应改变这一句的判断。
        mean = (state * valid).sum(1) / lengths[:, None]
        high = state.masked_fill(~valid, -torch.inf).amax(1)
        pooled = torch.cat([mean, high, side], dim=-1)
        offset = self.global_(pooled)
        score = torch.logsumexp(key*1.8, dim=1)/1.8 + offset[:, :1]
        count = self.num(attention @ state)
        count[:, :, 0] += offset[:, 1:2]
        return self.ctc(z), score, count

    @torch.inference_mode()
    def measure(self, views):
        self.eval()
        means = []
        for frames in views:
            order = sorted(range(len(frames)), key=lambda i: len(frames[i]))
            out = torch.empty(len(frames), len(PLACES), 9)
            for start in range(0, len(order), 56):
                ids = order[start:start+56]
                h, lengths = pad([frames[i] for i in ids])
                lexical, role, count = self(h, lengths)
                terms = lexical.softmax(-1)[:, :, 1:len(PLACES)+1]
                peaks, second = landmark_peaks(terms, lengths)
                out[ids] = torch.cat([peaks[:, :, None], role.sigmoid()[:, :, None], count.softmax(-1),
                                      second[:, :, None]], -1)
            means.append(out)
        result = torch.stack(means).mean(0)
        if not result.isfinite().all():
            raise ValueError("声学分数不是有限值")
        return result.numpy()
