"""識別器の畳み込みだけを切り出した、照合と計測の材料。

  python kernel.py fixture fx/kernel.bin    1切り出しぶんの全層(43個)の入力、重み、出力、勾配を書く
  python kernel.py time [--threads 1]       同じ層の順伝播と、入力への逆伝播の時間(PyTorch)

ファイルは小さい順のバイト列で、先頭に u32 で「KRN1」と層の数。層ごとに u32 を10個
(ci, co, kh, kw, sh, sw, ph, pw, h, w)、続けて f32 で x[ci,h,w]、w[co,ci,kh,kw]、b[co]、y[co,oh,ow]、
dy[co,oh,ow]、dx[ci,h,w]。y は活性化の前、dx は dy を入力側へ戻した勾配。値は倍精度で求めてから f32 にする。
"""
import argparse, json, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import ref


def cases(dtype, size=8192, seed=0):
    critics = ref.random_critics(seed, dtype).requires_grad_(False)
    torch.manual_seed(seed + 1)
    seen = []
    hooks = [m.register_forward_hook(lambda m, i, o: seen.append((m, i[0].detach().clone())))
             for m in critics.modules() if isinstance(m, torch.nn.Conv2d)]
    critics(0.3 * torch.randn(1, size, dtype=dtype))
    for h in hooks:
        h.remove()
    return [(m.weight.detach().clone(), m.bias.detach().clone(), m.stride, m.padding, x) for m, x in seen]


def fixture(a):
    out = [struct.pack("<4sI", b"KRN1", 0)]
    count = 0
    for w, b, stride, pad, x in cases(torch.float64):
        x = x.requires_grad_(True)
        y = F.conv2d(x, w, b, stride, pad)
        dy = torch.randn_like(y)
        dx, = torch.autograd.grad(y, x, dy)
        co, ci, kh, kw = w.shape
        out.append(struct.pack("<10I", ci, co, kh, kw, *stride, *pad, x.shape[2], x.shape[3]))
        out += [t.detach().numpy().astype("<f4").tobytes() for t in (x, w, b, y, dy, dx)]
        count += 1
    out[0] = struct.pack("<4sI", b"KRN1", count)
    with open(a.path, "wb") as f:
        f.write(b"".join(out))
    print(f"{a.path}: {count} 層", file=sys.stderr)


def timing(a):
    torch.set_num_threads(a.threads)
    layers = []
    for w, b, stride, pad, x in cases(torch.float32):
        y = F.conv2d(x, w, b, stride, pad)
        layers.append((w, b, stride, pad, x.requires_grad_(True), torch.randn_like(y)))

    def step():
        for w, b, stride, pad, x, dy in layers:
            torch.autograd.grad(F.conv2d(x, w, b, stride, pad), x, dy)

    times = []
    for i in range(a.reps + 2):
        start = time.perf_counter()
        step()
        times.append(time.perf_counter() - start)
    times = sorted(times[2:])
    print(json.dumps({"what": "kernel", "impl": "torch", "threads": a.threads, "torch": torch.__version__,
                      "best_s": times[0], "median_s": times[len(times) // 2]}))


parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest="command", required=True)
sub.add_parser("fixture").add_argument("path")
t = sub.add_parser("time")
t.add_argument("--threads", type=int, default=1)
t.add_argument("--reps", type=int, default=15)
args = parser.parse_args()
{"fixture": fixture, "time": timing}[args.command](args)
