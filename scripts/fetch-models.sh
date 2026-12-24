#!/bin/sh
# chibi-tts、chibi-yomi、LexiBit-Yomi の公開モデルを取得し、SHA-256 を確かめて、引数のフォルダ(既定はこのリポジトリの models/)に置く
set -eu
to=${1:-$(dirname "$0")/../models}
mkdir -p "$to"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1; }

fetch() { # ファイル名 URL SHA-256
  if [ ! -f "$to/$1" ] || [ "$(sha256 "$to/$1")" != "$3" ]; then
    curl -fL --retry 3 -sS -o "$to/$1.part" "https://huggingface.co/$2"
    [ "$(sha256 "$to/$1.part")" = "$3" ] || { echo "$1 の SHA-256 が違います" >&2; exit 1; }
    mv "$to/$1.part" "$to/$1"
  fi
  echo "$1"
}

tts=simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95
yomi=simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd
lexibit=sizumita/lexibit-yomi/resolve/807f1885c333020bd889d24b43977377ea508c95
fetch chibi-tts-int4.gguf $tts/chibi-runtime/chibi-tts-int4.gguf 1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2
fetch chibi-yomi-int4.gguf $yomi/chibi-runtime/chibi-yomi-int4.gguf a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873
fetch words.tsv $yomi/words.tsv 81fe65501b38d1428b8b23b721163d4cd80a2add9789f30fa1b66f799c0e5c3e
fetch dictionary.lyx $lexibit/dictionary.lyx 968e86e304f2edef87adc0f652966123e8b8c186a2e820d03a4a62e1d84c3227
fetch lexibit-yomi-fast.lbq $lexibit/lexibit-runtime/lexibit-yomi-fast.lbq f573bc8ac87589be1e7324349c72a5eb4956d47ec85dff288a0f923152106e51
fetch lexibit-yomi-standard.lbq $lexibit/lexibit-runtime/lexibit-yomi-standard.lbq 5ca8c558bb2c121f44db2bc76381438a1f0bcea077b3603a10562f3f68f64f69
