//! chibi-tts-stream: speaks the text of the standard input while it comes in.
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use chibi_tts_stream::chibi_tts_rs::{Engine, Error, Options, Precision, Reader, read_model, wav::wav};
use chibi_tts_stream::{Markdown, Stream};

const USAGE: &str = "使い方: 文章を出すコマンド | chibi-tts-stream [オプション] | 再生するコマンド
標準入力の文章を届いたところから読み、音声を標準出力に書きます (16ビット、モノラル、24 kHz、ヘッダーなし)。

  -o, --output FILE  標準出力ではなく、WAVファイルに書き出す
  -v, --voice NAME   声: yamato または mio (既定: yamato)
  -s, --speed NUMBER 速さ、0.25〜4 (既定: 1)
  -m, --models DIR   モデルのフォルダ (既定: 環境変数 CHIBI_TTS_MODELS、なければ models)
  -r, --reader NAME  読み: chibi または lexibit (既定: chibi)
      --markdown     Markdownの記号を読まない
  -h, --help         この説明";

struct Arguments {
    output: Option<PathBuf>,
    voice: Option<String>,
    speed: f32,
    models: PathBuf,
    reader: String,
    markdown: bool,
}

fn arguments() -> Result<Option<Arguments>, String> {
    let models = std::env::var_os("CHIBI_TTS_MODELS").unwrap_or_else(|| "models".into());
    let mut a = Arguments {
        output: None,
        voice: None,
        speed: 1.0,
        models: models.into(),
        reader: "chibi".into(),
        markdown: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} に値がありません"));
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "-o" | "--output" => a.output = Some(value()?.into()),
            "-v" | "--voice" => a.voice = Some(value()?),
            "-s" | "--speed" => {
                let v = value()?;
                a.speed = v.parse().map_err(|_| format!("{v} は数ではありません"))?;
            }
            "-m" | "--models" => a.models = value()?.into(),
            "-r" | "--reader" => a.reader = value()?,
            "--markdown" => a.markdown = true,
            _ => return Err(format!("{arg} というオプションはありません")),
        }
    }
    Ok(Some(a))
}

fn load(a: &Arguments) -> Result<Engine, Error> {
    let reader = Reader::from_folder(&a.models, &a.reader)?;
    Engine::new(read_model(&a.models.join("chibi-tts-int4.gguf"))?, reader, Precision::default())
}

/// The standard input as it comes, read apart so that text is taken in while speech is made.
fn input() -> Receiver<Result<String, String>> {
    let (send, receive) = channel();
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        let (mut buffer, mut bytes) = ([0; 4096], Vec::new());
        loop {
            let count = match input.read(&mut buffer) {
                Ok(count) => count,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return drop(send.send(Err(e.to_string()))),
            };
            bytes.extend(&buffer[..count]);
            let text = whole(&mut bytes, count == 0);
            if !text.is_empty() && send.send(Ok(text)).is_err() || count == 0 {
                return;
            }
        }
    });
    receive
}

/// The characters of `bytes`, leaving one that is cut at the end unless the text ends there.
fn whole(bytes: &mut Vec<u8>, ends: bool) -> String {
    let cut = match std::str::from_utf8(bytes) {
        Err(e) if e.error_len().is_none() && !ends => bytes.len() - e.valid_up_to(),
        _ => 0,
    };
    let rest = bytes.split_off(bytes.len() - cut);
    String::from_utf8_lossy(&std::mem::replace(bytes, rest)).into_owned()
}

fn run() -> Result<(), String> {
    let Some(a) = arguments()? else {
        println!("{USAGE}");
        return Ok(());
    };
    let engine = Arc::new(load(&a).map_err(|e| e.to_string())?);
    let voice = match &a.voice {
        Some(name) => engine.voices().iter().position(|v| v == name).ok_or_else(|| {
            format!("{name} という声はありません。使える声: {}", engine.voices().join(", "))
        })?,
        None => 0,
    };
    let rate = engine.sample_rate();
    let mut stream = Stream::new(engine, Options { voice, speed: a.speed, threads: 1 });
    let mut markdown = a.markdown.then(Markdown::default);
    let input = input();
    let mut output = std::io::stdout().lock();
    let (mut start, mut first, mut samples) = (None, None, Vec::new());
    let mut open = true;
    while open {
        // Waits for text, then takes all there is.
        let mut next = input.recv().ok();
        open = next.is_some();
        while let Some(text) = next {
            let text = text?;
            start.get_or_insert_with(Instant::now);
            stream.push(&markdown.as_mut().map_or(text.clone(), |m| m.push(&text)));
            next = input.try_recv().ok();
        }
        if !open {
            if let Some(m) = &mut markdown {
                stream.push(&m.finish());
            }
            stream.finish();
        }
        while let Some(audio) = stream.next_audio().map_err(|e| e.to_string())? {
            first.get_or_insert_with(|| start.map(|s: Instant| s.elapsed()));
            if a.output.is_some() {
                samples.extend(audio);
            } else {
                let bytes: Vec<u8> =
                    audio.iter().flat_map(|v| ((v * 32767.0).round() as i16).to_le_bytes()).collect();
                match output.write_all(&bytes).and_then(|()| output.flush()) {
                    // The player was closed.
                    Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => return Ok(()),
                    written => written.map_err(|e| e.to_string())?,
                }
            }
            while let Ok(text) = input.try_recv() {
                let text = text?;
                stream.push(&markdown.as_mut().map_or(text.clone(), |m| m.push(&text)));
            }
        }
    }
    let Some(first) = first.flatten() else {
        return Err("読める文章がありません".into());
    };
    if let Some(path) = &a.output {
        std::fs::write(path, wav(&samples, rate))
            .map_err(|e| format!("{} に書けません: {e}", path.display()))?;
    }
    eprintln!("最初の文字から最初の音声まで {:.0} ms", first.as_secs_f64() * 1e3);
    Ok(())
}

fn main() {
    if let Err(why) = run() {
        eprintln!("{why}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_cut_in_two_is_kept_together() {
        let (mut bytes, mut got) = (Vec::new(), String::new());
        for b in "声a🎵".bytes() {
            bytes.push(b);
            got += &whole(&mut bytes, false);
        }
        assert_eq!((got.as_str(), bytes.len()), ("声a🎵", 0));
        bytes.extend(&"声".as_bytes()[..2]);
        assert_eq!(whole(&mut bytes, false), "");
        assert_eq!(whole(&mut bytes, true), "\u{fffd}");
    }
}
