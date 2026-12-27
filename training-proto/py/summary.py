"""results/*.json(run.sh が書く、1行ずつの計測結果)を表にして、先へ進む基準と比べる。

LoRA の1ステップのうち、試作が置き換える部分だけの見積もり: ブロック1個の時間 × 11層 + 識別器の生成側の時間。
どの列も、波形の生成、長さや高さの予測、スペクトルの損失は含まない。
"""
import json, pathlib, sys

LAYERS = 11
STEPS = 400     # LoRA 1声ぶんの学習のステップ数
rows = [json.loads(line) for f in sorted(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results").glob("*.json"))
        for line in f.read_text().splitlines() if line.startswith("{")]
if not rows:
    sys.exit("結果がありません。先に run.sh を実行してください")

# 列: (見出し, その列に入る行)。GPU の列は、その計測がなければ出さない。
columns = [(name, where) for name, where in (
    ("PyTorch GPU", lambda r: "torch" in r and r["device"] != "cpu"),
    ("PyTorch CPU", lambda r: "torch" in r and r["device"] == "cpu"),
    ("Rust CPU", lambda r: "torch" not in r and r["backend"].startswith("cpu")),
    ("Rust wgpu", lambda r: "torch" not in r and r["backend"] == "gpu"),
) if any(where(r) for r in rows)]


def best(what, key, where):
    found = [r[key] for r in rows if r["what"] == what and key in r and where(r)]
    return min(found) if found else None


def cell(value):
    return f"{'-':>13}" if value is None else f"{value:>13.4f}"


lines = (("ブロック1個(順伝播と逆伝播)", "block", "step_s", 1), (f"ブロック {LAYERS} 個ぶん", "block", "step_s", LAYERS),
         ("識別器、今の学習(更新あり)", "critics", "full_s", 1), ("識別器、固定、本物の側も毎回", "critics", "frozen_s", 1),
         ("識別器、固定、本物の側は使い回し", "critics", "frozen_cached_s", 1))
print("1ステップあたりの秒数(何回か測ったときは、いちばん速い回)")
print(f"{'計算':<30}" + "".join(f"{name:>13}" for name, _ in columns))
table = {}
for label, what, key, scale in lines:
    table[label] = [None if (v := best(what, key, where)) is None else scale * v for _, where in columns]
    print(f"{label:<24}" + "".join(cell(v) for v in table[label]))

# 合計。ブロックは Rust では CPU 版しかないので、wgpu の列は CPU 版のブロックと組み合わせる。
names = [name for name, _ in columns]
blocks = dict(zip(names, table[f"ブロック {LAYERS} 個ぶん"]))
blocks["Rust wgpu"] = blocks.get("Rust CPU")
totals = {}
for label in ("識別器、今の学習(更新あり)", "識別器、固定、本物の側も毎回", "識別器、固定、本物の側は使い回し"):
    totals[label] = {n: b + c for n, c in zip(names, table[label]) if (b := blocks.get(n)) is not None and c is not None}
    print(f"{'合計: ' + label:<24}" + "".join(cell(totals[label].get(n)) for n in names))


def minutes(seconds):
    return f"{seconds * STEPS / 60:.0f} 分"


now = totals["識別器、今の学習(更新あり)"]
frozen = totals["識別器、固定、本物の側は使い回し"]
print(f"\n{STEPS} ステップぶん(試作が置き換える部分だけ):")
for name in names:
    parts = [f"今の学習 {minutes(now[name])}" if name in now else "", f"識別器を固定 {minutes(frozen[name])}" if name in frozen else ""]
    print(f"  {name}: " + "、".join(p for p in parts if p))

rust = min((v for n, v in frozen.items() if n.startswith("Rust")), default=None)
torch = min((v for n, v in frozen.items() if n.startswith("PyTorch")), default=None)
if rust is not None and torch is not None:
    verdict = "進む" if rust <= torch else "本人に相談する" if rust <= 2 * torch else "やめる"
    print(f"\n判定(識別器を固定、いちばん速い組み合わせどうし): Rust は PyTorch の {rust / torch:.2f} 倍の時間 → {verdict}")
if "Rust CPU" in frozen and "PyTorch CPU" in frozen:
    print(f"CPU だけ(識別器を固定): Rust は PyTorch の {frozen['Rust CPU'] / frozen['PyTorch CPU']:.2f} 倍の時間")
print("基準: Rust が PyTorch 以下なら進む、2倍までは相談、2倍を超えたらやめる。")
