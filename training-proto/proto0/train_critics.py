"""試作0: 識別器の計算を減らしても LoRA の音が保てるかを確かめる学習。

tts-lora/chibi-lora/ をカレントにして実行する(common.py と chibi_tts を使う)。
  python <このファイル> 名前 --to 300 [--critics train|frozen|none] [--nets all|period|spectrogram] [--crops 2]

--critics train   今の学習と同じ。識別器も毎ステップ更新する
--critics frozen  識別器を学習済みのまま固定する。生成側の損失(敵対的損失と特徴の一致)だけに使う
--critics none    識別器を使わない。スペクトルの損失だけで学習する
--nets            固定したときに使う識別器。period は周期の5個、spectrogram はスペクトログラムの3個
--crops           発話1本から切り出す窓の数(元は2)

train_lora.py との違い: 途中から再開しない(1つのプロセスで最後まで回す)。装置は自動で選ぶ。
できた runs/名前/last.pt は、finish.py と evaluate.py にそのまま渡せる。
"""
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.getcwd())
from common import *
from chibi_tts import losses
from chibi_tts.data import AnnotatedDataset, BucketSampler, collate
from chibi_tts.losses import Discriminators
from chibi_tts.train import RECIPE, validate, atomic_save

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("name"); p.add_argument("--to", type=int, required=True)
p.add_argument("--critics", choices=("train", "frozen", "none"), default="train")
p.add_argument("--nets", choices=("all", "period", "spectrogram"), default="all")
p.add_argument("--crops", type=int, default=RECIPE["crops"])
p.add_argument("--rank", type=int, default=4); p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--warmup", type=int, default=50)
p.add_argument("--frames", type=int, default=4500); p.add_argument("--horizon", type=int, default=0, help="余弦で下げ切るステップ。0なら --to と同じ")
p.add_argument("--device")
a = p.parse_args()
if a.nets != "all" and a.critics != "frozen":
    p.error("--nets は --critics frozen のときだけ使えます(識別器の最適化の状態が合わなくなるため)")
horizon = a.horizon or a.to
dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)


def sync():
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()


torch.manual_seed(RECIPE["seed"])
system, state, c = new_system(dev)
critics = Discriminators().to(dev); critics.load_state_dict(state["critics"])
system.mel_head.requires_grad_(False); add_delta(system.model, a.rank)
params = [q for q in system.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, betas=(.8, .99), weight_decay=0.)
copt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(.8, .99), weight_decay=0.); copt.load_state_dict(state["critic_optimizer"])
if a.nets != "all":         # 並びは周期の5個、スペクトログラムの3個の順
    critics.networks = nn.ModuleList(list(critics.networks)[:5] if a.nets == "period" else list(critics.networks)[5:])
if a.critics != "train": critics.requires_grad_(False)
base = frozen(system.model)
recipe = {**RECIPE, "batch_frames": a.frames, "crops": a.crops}
hop = c.hop


def step(batch, n):
    """losses.optimize_step と同じ計算で、識別器の扱いだけを切り替える。n は LoRA の学習を始めてからのステップ。"""
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (n + 1) / a.warmup) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, n / horizon))))
    for g in copt.param_groups:
        g["lr"] = losses.learning_rate(START + n, 3e-4, 1, 1e5, START)
    opt.zero_grad(set_to_none=True)
    probability = losses.teacher_probability(START + n, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    loss, metrics, auxiliary = system.objective(batch, probability, recipe["weights"])
    if a.critics != "none":
        wave = auxiliary["wave"]
        fake, real, index = losses.crops(wave, batch["wave"], batch["frame_lengths"] * hop, recipe["crop_samples"], recipe["crops"])
        if a.critics == "train":
            copt.zero_grad(set_to_none=True)
            d_loss = losses.discriminator_loss(critics(real), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
            copt.step()
            metrics.update(discriminator=d_loss)
            critics.requires_grad_(False)
        try:
            with torch.no_grad():
                real_features = critics(real)
            adversarial, matching = losses.generator_gan_loss(real_features, critics(fake))
            gan = adversarial + recipe["feature_matching"] * matching
            scale = losses.gan_scale(auxiliary["reconstruction"], gan, wave, index, START + n, recipe)
            loss = loss + scale * gan
            metrics.update(adversarial=adversarial, feature_matching=matching, gan_scale=scale)
            loss.backward()
        finally:
            critics.requires_grad_(a.critics == "train")
    else:
        loss.backward()
    grad = nn.utils.clip_grad_norm_(params, recipe["grad_clip"], error_if_nonfinite=True)
    opt.step()
    return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()), "grad_norm": float(grad),
            "frames": int(batch["frame_lengths"].sum())}


train, val = AnnotatedDataset(ANN / "train.jsonl", c), AnnotatedDataset(ANN / "validation.jsonl", c)
pool = [i for i, r in enumerate(train.rows) if r["speaker"] == NEW]; vi = [i for i, r in enumerate(val.rows) if r["speaker"] == NEW]
train.preload(pool); val.preload(vi)
sampler = BucketSampler([train.lengths[i] for i in pool], recipe["batch_frames"], 32, RECIPE["seed"])
print("device", dev, "critics", a.critics, a.nets, "crops", a.crops, "params", sum(q.numel() for q in params), "clips", len(pool), flush=True)
system.train(); acc = collections.defaultdict(float); k = 0; spent = 0.
sync(); t = time.monotonic()
for n in range(a.to):
    m = step(collate([train[pool[i]] for i in sampler.next()], dev), n); k += 1
    for q, v in m.items(): acc[q] += v
    if (n + 1) % 10 == 0 or n + 1 == a.to:
        sync(); now = time.monotonic(); spent += now - t
        row = {q: v / k for q, v in acc.items()} | dict(step=n + 1, sec_per_step=(now - t) / k, lr=opt.param_groups[0]["lr"])
        with (out / "metrics.jsonl").open("a") as f: f.write(json.dumps(row) + "\n")
        print({q: round(row[q], 4) for q in ("step", "mel", "stft", "sec_per_step", "lr")}, flush=True)
        if dev == "mps": torch.mps.empty_cache()     # 使い終えたメモリを返す。続けて回すと増え続けるため
        acc.clear(); k = 0; sync(); t = time.monotonic()
assert all(torch.equal(v, base[q]) for q, v in frozen(system.model).items()), "土台が変わった"
torch.manual_seed(1)
summary = dict(name=a.name, critics=a.critics, nets=a.nets, crops=a.crops, steps=a.to, device=dev, seconds=spent, sec_per_step=spent / a.to,
               **validate(system, val, vi, dev, RECIPE["weights"]))
(out / "summary.json").write_text(json.dumps(summary, indent=1))
atomic_save(dict(rank=a.rank, shifts=True, delta=delta(system.model), step=a.to), out / "last.pt")
print(json.dumps({q: summary[q] for q in ("name", "critics", "nets", "crops", "seconds", "sec_per_step")}), flush=True)
