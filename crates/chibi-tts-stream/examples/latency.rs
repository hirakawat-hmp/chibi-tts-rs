//! How long the first sound takes and whether playback halts, when each line of examples/replies.txt comes in at a given
//! speed: latency [--lexibit]. The arrival of the text and the playback are reckoned; the speech is made and timed.
use std::sync::Arc;
use std::time::Instant;

use chibi_tts_stream::Stream;
use chibi_tts_stream::chibi_tts_rs::{Engine, Options, Precision, Reader};

fn file(name: &str) -> Vec<u8> {
    std::fs::read(format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/{}"), name))
        .expect("the models, see README.md")
}

fn at(sorted: &[f64], share: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

fn main() {
    let reader = if std::env::args().any(|a| a == "--lexibit") {
        Reader::LexiBitYomi { model: file("lexibit-yomi-fast.lbq"), dictionary: file("dictionary.lyx") }
    } else {
        let words = String::from_utf8(file("words.tsv")).unwrap();
        Reader::ChibiYomi { model: file("chibi-yomi-int4.gguf"), words }
    };
    let engine = Arc::new(Engine::new(file("chibi-tts-int4.gguf"), reader, Precision::default()).unwrap());
    let texts = include_str!("replies.txt");
    engine.speak("準備運動です。", &Options::default()).unwrap();
    println!(
        "chars/s | first sound, ms: median, 90%, most | halts, longest ms | ms to make a piece: median, most"
    );
    for speed in [10.0, 20.0, 30.0, 50.0, 100.0] {
        let (mut firsts, mut halts, mut joints, mut work) = (Vec::new(), Vec::new(), 0, Vec::new());
        for text in texts.lines() {
            let chars: Vec<char> = text.chars().collect();
            let mut stream = Stream::new(engine.clone(), Options::default());
            // In ms from the first character: now, and when what has been made is played to its end.
            let (mut now, mut played, mut taken, mut begun) = (0f64, 0f64, 0, false);
            while taken < chars.len() {
                now = now.max(taken as f64 / speed * 1e3);
                let come = ((now * speed / 1e3 + 1e-6) as usize + 1).min(chars.len());
                stream.push(&chars[taken..come].iter().collect::<String>());
                taken = come;
                if taken == chars.len() {
                    stream.finish();
                }
                loop {
                    let start = Instant::now();
                    let made = stream.next_audio().unwrap();
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    now += ms;
                    let Some(audio) = made else { break };
                    work.push(ms);
                    if !begun {
                        firsts.push(now);
                    } else {
                        joints += 1;
                        if now > played {
                            halts.push(now - played);
                        }
                    }
                    begun = true;
                    played = played.max(now) + audio.len() as f64 / f64::from(engine.sample_rate()) * 1e3;
                }
            }
        }
        firsts.sort_by(f64::total_cmp);
        work.sort_by(f64::total_cmp);
        println!(
            "{speed:7} | {:5.0} {:5.0} {:5.0} | {:2} of {joints}, {:4.0} | {:3.0} {:3.0}",
            at(&firsts, 0.5),
            at(&firsts, 0.9),
            at(&firsts, 1.0),
            halts.len(),
            halts.iter().copied().fold(0.0, f64::max),
            at(&work, 0.5),
            at(&work, 1.0)
        );
    }
}
