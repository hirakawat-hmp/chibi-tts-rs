"""PyTorch 側の基準。Rust の試作と同じ計算を行い、照合用の値と、比べる相手の時間を出す。

  python ref.py critics-fixture fx/critics.safetensors [--crops 4 --size 2048]
  python ref.py block-fixture   fx/block.safetensors   [--frames 96 --rank 4]
  python ref.py critics-time [--device mps] [--crops 24 --size 8192 --steps 20]
  python ref.py block-time   [--device mps] [--utterances 12 --frames 375 --rank 4 --steps 20]

識別器とブロックの定義は chibi-tts(Apache-2.0、simulacra-inc/chibi-tts の 3434ee5)の losses.py と model.py から
写したもの。重みは乱数で、公開モデルは要らない。時間は重みの値によらない。
"""
import argparse, json, math, sys, time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

FEATURE_MATCHING = 30.0


# ---------------------------------------------------------------- 識別器(losses.py と同じ)
def magnitude(wave, fft, hop, window):
    spectrum = torch.stft(wave, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    return torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        x = wave.reshape(wave.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wave):
        x = magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512))):
        super().__init__()
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods]
                                      + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions])

    def forward(self, wave):
        return [network(wave) for network in self.networks]


def discriminator_loss(real, fake):
    return sum((r - 1).square().mean() + f.square().mean() for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake):
    adversarial = sum((f - 1).square().mean() for f, _ in fake) / len(fake)
    matching = sum(F.l1_loss(f, r.detach()) for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    return adversarial, matching / sum(len(fs) for _, fs in fake)


# ---------------------------------------------------------------- ブロック(model.py と同じ)と差分(common.py と同じ)
def rotary_table(size, width, device, dtype):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=dtype) / width))
    angle = torch.arange(size, device=device, dtype=dtype)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * table[0] - b * table[1], a * table[1] + b * table[0]), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=mask[:, None, None, :])
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    """dropout は 0 として省いた(試作は計算量の比較が目的)。"""

    def __init__(self, channels=192, heads=4, feedforward=640, kernel=7):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(channels)
        self.attention = Attention(channels, heads)
        self.norm2 = nn.LayerNorm(channels)
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.expand = nn.Linear(channels, feedforward)
        self.project = nn.Linear(feedforward, channels)

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], x.shape[2] // self.heads, x.device, x.dtype)
        keep = mask[..., None]
        x = (x + self.attention(self.norm1(x), mask, table)) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(F.gelu(self.expand(y)))
        return (x + y) * keep


class Lora(nn.Module):
    def __init__(self, w, rank):
        super().__init__()
        out, inp = w.shape[0], w[0].numel()
        self.a = nn.Parameter(torch.randn(rank, inp) / math.sqrt(3 * inp))
        self.b = nn.Parameter(torch.zeros(out, rank))

    def forward(self, w):
        return w + (self.b @ self.a).view_as(w)


class Shift(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.d = nn.Parameter(torch.zeros_like(w))

    def forward(self, w):
        return w + self.d


def add_delta(block, rank):
    """common.py の add_delta と同じ対象: Linear に W + BA、bias と LayerNorm に加算の差分。土台は固定。"""
    block.requires_grad_(False)
    for m in list(block.modules()):
        if isinstance(m, nn.Linear):
            parametrize.register_parametrization(m, "weight", Lora(m.weight, rank))
            parametrize.register_parametrization(m, "bias", Shift(m.bias))
        elif isinstance(m, (nn.LayerNorm, nn.Conv1d)):
            if isinstance(m, nn.LayerNorm):
                parametrize.register_parametrization(m, "weight", Shift(m.weight))
            parametrize.register_parametrization(m, "bias", Shift(m.bias))
    for n, p in block.named_parameters():
        p.requires_grad_(n.split(".")[-1] in ("a", "b", "d"))


# ---------------------------------------------------------------- 共通
def pick_device(name):
    if name:
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(step, steps, device, warmup=3):
    """1回あたりの秒数の中央値。最初の数回は慣らしで捨てる。"""
    times = []
    for i in range(warmup + steps):
        sync(device)
        start = time.perf_counter()
        step()
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2]


def save(path, tensors):
    from pathlib import Path
    from safetensors.torch import save_file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to(torch.float32).contiguous().cpu() for k, v in tensors.items()}, path)
    print("wrote", path, len(tensors), "tensors")


def critic_weights(critics):
    """重みの正規化を掛け終えた畳み込みの重み。固定した識別器では、これがそのまま定数になる。"""
    out = {}
    for network in critics.networks:
        tag = f"p{network.period}" if isinstance(network, PeriodDiscriminator) else f"s{network.fft}"
        for i, layer in enumerate(list(network.layers) + [network.output]):
            out[f"{tag}.{i}.w"], out[f"{tag}.{i}.b"] = layer.weight, layer.bias
    return out


def random_critics(seed, dtype):
    torch.manual_seed(seed)
    critics = Discriminators().to(dtype)
    with torch.no_grad():       # 既定の初期値のままだと g = |v| なので、学習後らしくばらつかせる
        for p in critics.parameters():
            p.mul_(1 + 0.2 * torch.randn_like(p))
    return critics


# ---------------------------------------------------------------- 識別器: 照合用の値
def critics_fixture(a):
    critics = random_critics(a.seed, torch.float64).requires_grad_(False)
    fake = (0.3 * torch.randn(a.crops, a.size, dtype=torch.float64)).requires_grad_(True)
    real = 0.3 * torch.randn(a.crops, a.size, dtype=torch.float64)
    with torch.no_grad():
        real_features = critics(real)
    adversarial, matching = generator_gan_loss(real_features, critics(fake))
    (adversarial + FEATURE_MATCHING * matching).backward()
    save(a.path, {**critic_weights(critics), "fake": fake, "real": real, "grad": fake.grad,
                  "adversarial": adversarial.reshape(1), "matching": matching.reshape(1)})


# ---------------------------------------------------------------- 識別器: 時間
def critics_time(a):
    device = pick_device(a.device)
    critics = random_critics(a.seed, torch.float32).to(device)
    optimizer = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.0)
    wave = (0.3 * torch.randn(a.crops, a.size, device=device)).requires_grad_(True)
    real = 0.3 * torch.randn(a.crops, a.size, device=device)
    amp = torch.autocast(device, dtype=torch.float16, enabled=a.half)

    def generator_side(real_features):
        fake = wave * 1.0                       # 生成側の波形の代わり。ここまで勾配を戻す
        with amp:
            adversarial, matching = generator_gan_loss(real_features, critics(fake))
        return torch.autograd.grad(adversarial.float() + FEATURE_MATCHING * matching.float(), wave)[0]

    def full():                                 # 今の学習: 識別器を更新してから、生成側の勾配を求める
        optimizer.zero_grad(set_to_none=True)
        with amp:
            d_loss = discriminator_loss(critics(real), critics(wave.detach()))
        d_loss.float().backward()
        optimizer.step()
        critics.requires_grad_(False)
        with torch.no_grad(), amp:
            real_features = critics(real)
        generator_side(real_features)
        critics.requires_grad_(True)

    result = {"what": "critics", "device": device, "crops": a.crops, "size": a.size, "half": a.half,
              "torch": torch.__version__, "full_s": timed(full, a.steps, device)}
    critics.requires_grad_(False)
    with torch.no_grad(), amp:
        cached = critics(real)
    result["frozen_cached_s"] = timed(lambda: generator_side(cached), a.steps, device)

    def frozen():
        with torch.no_grad(), amp:
            real_features = critics(real)
        generator_side(real_features)
    result["frozen_s"] = timed(frozen, a.steps, device)
    print(json.dumps(result))


# ---------------------------------------------------------------- ブロック
def random_block(a, dtype):
    torch.manual_seed(a.seed)
    block = Block()
    add_delta(block, a.rank)
    with torch.no_grad():       # B と差分は 0 で始まるので、学習の途中らしく乱数を入れる
        for n, p in block.named_parameters():
            if n.split(".")[-1] in ("b", "d"):
                p.copy_(0.05 * torch.randn_like(p))
        block.depthwise.weight.mul_(3)
    return block.to(dtype)


def block_tensors(block):
    out = {}
    for name in ("attention.qkv", "attention.out", "expand", "project"):
        m = block.get_submodule(name)
        key = name.split(".")[-1]
        out[f"{key}.w"], out[f"{key}.bias"] = m.parametrizations.weight.original, m.parametrizations.bias.original
        out[f"{key}.a"], out[f"{key}.b"] = m.parametrizations.weight[0].a, m.parametrizations.weight[0].b
        out[f"{key}.d"] = m.parametrizations.bias[0].d
    for key in ("norm1", "norm2"):
        m = getattr(block, key)
        out[f"{key}.w"], out[f"{key}.bias"] = m.parametrizations.weight.original, m.parametrizations.bias.original
        out[f"{key}.dw"], out[f"{key}.d"] = m.parametrizations.weight[0].d, m.parametrizations.bias[0].d
    out["depthwise.w"], out["depthwise.bias"] = block.depthwise.weight, block.depthwise.parametrizations.bias.original
    out["depthwise.d"] = block.depthwise.parametrizations.bias[0].d
    return out


def block_fixture(a):
    block = random_block(a, torch.float64)
    x = torch.randn(1, a.frames, 192, dtype=torch.float64, requires_grad=True)
    seed = torch.randn(1, a.frames, 192, dtype=torch.float64)      # 出力に掛ける重み。出力側の勾配になる
    y = block(x, torch.ones(1, a.frames, dtype=torch.bool))
    (y * seed).sum().backward()
    grads = {f"grad.{k}": v.grad for k, v in block_tensors(block).items() if v.requires_grad}
    save(a.path, {**block_tensors(block), **grads, "x": x[0], "seed": seed[0], "y": y[0], "grad.x": x.grad[0]})


def block_time(a):
    device = pick_device(a.device)
    block = random_block(a, torch.float32).to(device)
    x = torch.randn(a.utterances, a.frames, 192, device=device, requires_grad=True)
    seed = torch.randn_like(x)
    mask = torch.ones(a.utterances, a.frames, dtype=torch.bool, device=device)
    params = [p for p in block.parameters() if p.requires_grad]
    amp = torch.autocast(device, dtype=torch.float16, enabled=a.half)

    def step():
        with amp:
            y = block(x, mask)
        torch.autograd.grad((y.float() * seed).sum(), [x] + params)

    print(json.dumps({"what": "block", "device": device, "utterances": a.utterances, "frames": a.frames, "rank": a.rank,
                      "half": a.half, "torch": torch.__version__, "step_s": timed(step, a.steps, device)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("critics-fixture", "block-fixture"):
        s = sub.add_parser(name)
        s.add_argument("path")
    for name in ("critics-time", "block-time"):
        s = sub.add_parser(name)
        s.add_argument("--device")
        s.add_argument("--steps", type=int, default=20)
        s.add_argument("--half", action="store_true", help="16ビットの混合精度(CUDA 向け)")
    for name, s in sub.choices.items():
        s.add_argument("--seed", type=int, default=0)
        if name.startswith("critics"):
            s.add_argument("--crops", type=int, default=4 if "fixture" in name else 24)
            s.add_argument("--size", type=int, default=2048 if "fixture" in name else 8192)
        else:
            s.add_argument("--frames", type=int, default=96 if "fixture" in name else 375)
            s.add_argument("--rank", type=int, default=4)
            if "time" in name:
                s.add_argument("--utterances", type=int, default=12)
    a = p.parse_args()
    {"critics-fixture": critics_fixture, "block-fixture": block_fixture, "critics-time": critics_time, "block-time": block_time}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
