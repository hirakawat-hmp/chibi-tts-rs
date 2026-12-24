//! The command of this engine: Japanese text to a WAV file. karikari-tts uses it too, with its own voice.
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use crate::{Engine, Options, Precision, Reader, read_model, wav::wav};

pub enum Voice {
    /// A file in the folder of the models.
    File(&'static str),
    Bytes(&'static [u8]),
}

pub struct Program {
    pub name: &'static str,
    pub voice: Voice,
    pub reader: &'static str,
}

const USAGE: &str = "使い方: {name} [オプション] [文章]
文章を省くと標準入力から読みます。

  -o, --output FILE    書き出すWAVファイル (既定: speech.wav、- で標準出力)
  -v, --voice NAME     声: yamato または mio (既定: yamato)
  -s, --speed NUMBER   速さ、0.25〜4 (既定: 1)
  -t, --threads NUMBER 同時に作る文の数 (既定: CPUのコア数)
  -m, --models DIR     モデルのフォルダ (既定: 環境変数 CHIBI_TTS_MODELS、なければ models)
  -r, --reader NAME    読み: chibi、lexibit、lexibit-standard (既定: {reader})
      --fast           メモリを約4 MB多く使い、少し速くする (音声は同じ)
      --exact          整数にまとめず32ビット小数で計算する (遅い、比較用)
  -h, --help           この説明";

fn usage(program: &Program) -> String {
    USAGE.replace("{name}", program.name).replace("{reader}", program.reader)
}

struct Arguments {
    text: Option<String>,
    output: String,
    voice: Option<String>,
    reader: String,
    models: PathBuf,
    precision: Precision,
    options: Options,
}

fn arguments(program: &Program) -> Result<Option<Arguments>, String> {
    let models = std::env::var_os("CHIBI_TTS_MODELS").unwrap_or_else(|| "models".into());
    let mut a = Arguments {
        text: None,
        output: "speech.wav".into(),
        voice: None,
        reader: program.reader.into(),
        models: models.into(),
        precision: Precision::default(),
        options: Options {
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            ..Options::default()
        },
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} に値がありません"));
        let number = |v: String| v.parse::<f32>().map_err(|_| format!("{v} は数ではありません"));
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "-o" | "--output" => a.output = value()?,
            "-v" | "--voice" => a.voice = Some(value()?),
            "-s" | "--speed" => a.options.speed = number(value()?)?,
            "-t" | "--threads" => a.options.threads = number(value()?)?.max(1.0) as usize,
            "-m" | "--models" => a.models = value()?.into(),
            "-r" | "--reader" => a.reader = value()?,
            "--fast" => a.precision = Precision::Fast,
            "--exact" => a.precision = Precision::Exact,
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(format!("{arg} というオプションはありません"));
            }
            _ if a.text.is_none() => a.text = Some(arg),
            _ => return Err("文章は1つにまとめ、引用符で囲んでください".into()),
        }
    }
    Ok(Some(a))
}

fn run(program: &Program) -> Result<(), String> {
    let Some(mut a) = arguments(program)? else {
        println!("{}", usage(program));
        return Ok(());
    };
    let text = match a.text.take() {
        Some(text) => text,
        None if std::io::stdin().is_terminal() => {
            return Err(format!("文章がありません\n\n{}", usage(program)));
        }
        None => {
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
            text
        }
    };
    let start = Instant::now();
    let reader = Reader::from_folder(&a.models, &a.reader).map_err(|e| e.to_string())?;
    let voice = match program.voice {
        Voice::File(name) => read_model(&a.models.join(name)).map_err(|e| e.to_string())?,
        Voice::Bytes(bytes) => bytes.to_vec(),
    };
    let engine = Engine::new(voice, reader, a.precision).map_err(|e| e.to_string())?;
    if let Some(name) = &a.voice {
        a.options.voice = engine.voices().iter().position(|v| v == name).ok_or_else(|| {
            format!("{name} という声はありません。使える声: {}", engine.voices().join(", "))
        })?;
    }
    let loaded = start.elapsed();
    let audio = engine.speak(&text, &a.options).map_err(|e| e.to_string())?;
    let spoken = start.elapsed() - loaded;
    let bytes = wav(&audio, engine.sample_rate());
    if a.output == "-" {
        std::io::stdout().write_all(&bytes).map_err(|e| e.to_string())?;
    } else {
        std::fs::write(&a.output, bytes).map_err(|e| format!("{} に書けません: {e}", a.output))?;
    }
    let seconds = audio.len() as f64 / f64::from(engine.sample_rate());
    let ms = |t: std::time::Duration| t.as_secs_f64() * 1e3;
    eprintln!(
        "{seconds:.1}秒の音声を {:.0} ms で合成しました (モデルの読み込み {:.0} ms)",
        ms(spoken),
        ms(loaded)
    );
    Ok(())
}

pub fn main(program: &Program) {
    if let Err(why) = run(program) {
        eprintln!("{why}");
        std::process::exit(1);
    }
}
