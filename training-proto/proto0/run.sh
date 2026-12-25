#!/bin/bash
# 試作0を6通り回し、評価まで行う。tts-lora/chibi-lora/ をカレントにして実行する。
#   bash <このファイル> [ステップ数=300]
# 結果: runs/p0-*/summary.json(時間)、eval/p0-*/report.json(音色の誤差、音素の誤り率)、eval/p0-*/ の音声。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
steps="${1:-300}"
PY="${PY:-../chibi-add-voice/code/.venv/bin/python}"
export CHIBI_TTS_COMMIT="${CHIBI_TTS_COMMIT:-3434ee5d6ce0ce844a524ae7e73387c321b34867}"     # finish.py が要る
run() {
  local name="p0-$1"; shift
  "$PY" "$here/train_critics.py" "$name" --to "$steps" "$@"
  "$PY" finish.py "$name" "runs/$name/last.pt" int8
  "$PY" evaluate.py "$name" "models/$name/model" shibu
}
run train        --critics train
run frozen       --critics frozen
run frozen-1crop --critics frozen --crops 1
run period       --critics frozen --nets period
run spectrogram  --critics frozen --nets spectrogram
run none         --critics none
"$PY" - <<'PYEOF'
import json, pathlib
print(f"{'名前':<16}{'秒/ステップ':>10}{'音色の誤差':>10}{'音素の誤り率':>10}")
for run in sorted(pathlib.Path("runs").glob("p0-*")):
    s = json.loads((run / "summary.json").read_text())
    e = json.loads((pathlib.Path("eval") / run.name / "report.json").read_text())["summary"]["shibu"]
    print(f"{run.name:<18}{s['sec_per_step']:>10.3f}{e['mel']:>14.3f}{100 * e['per']:>14.1f}%")
PYEOF
