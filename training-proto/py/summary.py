"""results/*.json(run.sh が書く、1行ずつの計測結果)を表にして、先へ進む基準と比べる。

LoRA の1ステップのうち、試作が置き換える部分だけの見積もり: ブロック1個の時間 × 11層 + 識別器の生成側の時間。
両側とも、波形の生成、長さや高さの予測、スペクトルの損失は含まない。
"""
import json, pathlib, sys

LAYERS = 11
rows = [json.loads(line) for f in sorted(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results").glob("*.json"))
        for line in f.read_text().splitlines() if line.startswith("{")]
if not rows:
    sys.exit("結果がありません。先に run.sh を実行してください")


def best(what, key, where):
    found = [(r[key], r) for r in rows if r["what"] == what and where(r)]
    return min(found, key=lambda x: x[0]) if found else (None, None)


torch_side, rust_side = (lambda r: "torch" in r), (lambda r: "torch" not in r)
print(f"{'計算':<34}{'PyTorch':>10}{'Rust':>10}  Rust の内訳")
total = {}
for label, what, key, scale in (("ブロック1個(順伝播と逆伝播)", "block", "step_s", 1), (f"ブロック {LAYERS} 個ぶん", "block", "step_s", LAYERS),
                                ("識別器、固定、本物の側も毎回", "critics", "frozen_s", 1), ("識別器、固定、本物の側は使い回し", "critics", "frozen_cached_s", 1)):
    (t, tr), (r, rr) = best(what, key, torch_side), best(what, key, rust_side)
    note = "" if rr is None else f"{rr['backend']}" + (f"、{rr['device']}" if rr.get("device", "cpu") != "cpu" else f"、{rr['threads']} スレッド")
    print(f"{label:<28}{'-' if t is None else format(scale * t, '10.4f')}{'-' if r is None else format(scale * r, '10.4f')}  {note}")
    total[label] = (None if t is None else scale * t, None if r is None else scale * r)
full, _ = best("critics", "full_s", torch_side)
if full is not None:
    print(f"{'識別器、今の学習(更新あり)':<28}{full:>10.4f}{'-':>10}")
block = total[f"ブロック {LAYERS} 個ぶん"]
for name in ("識別器、固定、本物の側も毎回", "識別器、固定、本物の側は使い回し"):
    critics = total[name]
    if None in block or None in critics:
        continue
    t, r = block[0] + critics[0], block[1] + critics[1]
    verdict = "進む" if r <= t else "本人に相談する" if r <= 2 * t else "やめる"
    print(f"\n合計({name}): PyTorch {t:.3f} 秒、Rust {r:.3f} 秒、Rust は PyTorch の {r / t:.2f} 倍の時間 → {verdict}")
print("\n基準(Mac): Rust が PyTorch 以下なら進む、2倍までは相談、2倍を超えたらやめる。")
