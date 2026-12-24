//! With the models of README.md in models/: cargo test --release -- --include-ignored
use std::sync::{Arc, LazyLock};

use chibi_tts_stream::Stream;
use chibi_tts_stream::chibi_tts_rs::{Engine, Options, Precision, Reader};

fn file(name: &str) -> Vec<u8> {
    std::fs::read(format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/{}"), name))
        .expect("the models, see README.md")
}

fn load(reader: Reader) -> Arc<Engine> {
    Arc::new(Engine::new(file("chibi-tts-int4.gguf"), reader, Precision::default()).unwrap())
}

static CHIBI: LazyLock<Arc<Engine>> = LazyLock::new(|| {
    let words = String::from_utf8(file("words.tsv")).unwrap();
    load(Reader::ChibiYomi { model: file("chibi-yomi-int4.gguf"), words })
});

#[cfg(feature = "lexibit")]
static LEXIBIT: LazyLock<Arc<Engine>> = LazyLock::new(|| {
    load(Reader::LexiBitYomi { model: file("lexibit-yomi-fast.lbq"), dictionary: file("dictionary.lyx") })
});

fn engines() -> Vec<Arc<Engine>> {
    vec![
        CHIBI.clone(),
        #[cfg(feature = "lexibit")]
        LEXIBIT.clone(),
    ]
}

/// The pieces of speech for a text that comes in `size` characters at a time.
fn pieces(engine: &Arc<Engine>, text: &str, size: usize) -> Vec<Vec<f32>> {
    let mut stream = Stream::new(engine.clone(), Options::default());
    let mut out = Vec::new();
    for part in text.chars().collect::<Vec<_>>().chunks(size) {
        stream.push(&part.iter().collect::<String>());
        while let Some(audio) = stream.next_audio().unwrap() {
            out.push(audio);
        }
    }
    stream.finish();
    while let Some(audio) = stream.next_audio().unwrap() {
        out.push(audio);
    }
    out
}

const TEXT: &str = "今日は朝から晴れているので、散歩に行きます。帰りにパンを買いました。";

fn furthest(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
#[ignore = "needs the models"]
fn a_whole_text_sounds_as_the_engine_speaks_it() {
    for engine in engines() {
        let got = pieces(&engine, TEXT, 1000).concat();
        let whole: Vec<f32> = Engine::sentences(TEXT)
            .iter()
            .flat_map(|s| engine.speak_sentence(s, &Options::default()).unwrap())
            .map(|v| (v * 0.85).clamp(-0.99, 0.99))
            .collect();
        // The silence before the first sound is shorter.
        let cut = whole.len() - got.len();
        assert!((1200..4800).contains(&cut), "{cut}");
        assert!(furthest(&got, &whole[cut..]) < 1e-6);
    }
}

#[test]
#[ignore = "needs the models"]
fn what_follows_a_clause_is_taken_from_the_whole_sentence() {
    for engine in engines() {
        let parts = pieces(&engine, TEXT, 1);
        assert_eq!(parts.len(), 3);
        let whole = pieces(&engine, TEXT, 1000);
        assert_eq!(whole.len(), 2);
        // All after the pause, whose first samples rise from silence.
        let end = &whole[0][whole[0].len() - parts[1].len()..];
        assert!(furthest(&parts[1], end) < 1e-2);
        assert!(furthest(&parts[1][120..], &end[120..]) < 1e-6);
        assert!(furthest(&parts[2], &whole[1]) < 1e-6);
        // The first piece ends with its last sound: nothing is said twice or left out.
        let ratio = (parts[0].len() + parts[1].len()) as f32 / whole[0].len() as f32;
        assert!((0.95..1.05).contains(&ratio), "{ratio}");
    }
}

#[test]
#[ignore = "needs the models"]
fn how_the_text_is_cut_does_not_change_the_words() {
    let text =
        "彼は「行こう。すぐに、行こう！」と言った。本当？\n値段は1,500円、送料は無料です。はい、そうです";
    for engine in engines() {
        let seconds = |size| pieces(&engine, text, size).concat().len() as f32 / 24_000.0;
        let whole = seconds(1000);
        for size in [1, 2, 7] {
            assert!(
                (seconds(size) / whole - 1.0).abs() < 0.07,
                "{size}: {} s against {whole}",
                seconds(size)
            );
        }
    }
}

#[test]
#[ignore = "needs the models"]
fn long_and_silent_texts_are_taken() {
    for engine in engines() {
        for text in ["", "\n\n", "…。", "、、、", "ー。"] {
            assert!(pieces(&engine, text, 1).is_empty(), "{text:?}");
        }
        // No bracket closes, and there is no 。: about 0.15 seconds a character, all the same.
        let long = format!("「{}", "となりの客はよく柿を食う客だ、".repeat(20));
        let audio = pieces(&engine, &long, 15).concat();
        assert!((30.0..75.0).contains(&(audio.len() as f32 / 24_000.0)));
        // Without any mark, it is longer than the models take.
        let audio = pieces(&engine, &"となりの客はよく柿を食う客だ".repeat(40), 100).concat();
        assert!((60.0..130.0).contains(&(audio.len() as f32 / 24_000.0)));
    }
}
