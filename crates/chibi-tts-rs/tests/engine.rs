//! With the models of README.md in models/: cargo test --release -- --ignored
use std::sync::LazyLock;

use chibi_tts_rs::{Engine, Error, Kind, Options, Precision, Reader, Utterance};

fn file(name: &str) -> Vec<u8> {
    std::fs::read(format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/{}"), name))
        .expect("the models, see README.md")
}

fn load(precision: Precision) -> Engine {
    let words = String::from_utf8(file("words.tsv")).unwrap();
    let reader = Reader::ChibiYomi { model: file("chibi-yomi-int4.gguf"), words };
    Engine::new(file("chibi-tts-int4.gguf"), reader, precision).unwrap()
}

static FAST: LazyLock<Engine> = LazyLock::new(|| load(Precision::Compact));
static EXACT: LazyLock<Engine> = LazyLock::new(|| load(Precision::Exact));

const TEXT: &str = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。Thank you!";

#[test]
#[ignore = "needs the models"]
fn exact_readings_are_those_of_chibi_runtime() {
    let upstream: serde_json::Value = serde_json::from_str(include_str!("fixtures/upstream.json")).unwrap();
    let numbers = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect()
    };
    for case in upstream["readings"].as_array().unwrap() {
        let sentence = case["sentence"].as_str().unwrap();
        let want = Utterance { ids: numbers(&case["ids"]), pitch: numbers(&case["pitch"]) };
        assert_eq!(EXACT.read(sentence).unwrap(), Some(want), "{sentence}");
    }
}

#[test]
#[ignore = "needs the models"]
fn both_precisions_speak_alike() {
    for voice in 0..2 {
        let options = Options { voice, ..Options::default() };
        let (fast, exact) = (FAST.speak(TEXT, &options).unwrap(), EXACT.speak(TEXT, &options).unwrap());
        let ratio = fast.len() as f32 / exact.len() as f32;
        assert!(
            (0.97..1.03).contains(&ratio),
            "voice {voice}: {} against {} samples",
            fast.len(),
            exact.len()
        );
        let power = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        assert!((power(&fast) / power(&exact) - 1.0).abs() < 0.1, "voice {voice}");
    }
}

#[test]
#[ignore = "needs the models"]
fn threads_do_not_change_the_audio() {
    let speak = |threads| FAST.speak(TEXT, &Options { threads, ..Options::default() }).unwrap();
    let one = speak(1);
    assert!(one == speak(3) && one == speak(16));
}

/// 700 characters without a mark are more than the reading model takes, and slow speech of a long sentence more frames
/// than the voice model does.
#[test]
#[ignore = "needs the models"]
fn a_long_sentence_is_spoken_in_parts() {
    let options = Options { threads: 1, ..Options::default() };
    let short = FAST.speak("となりの客はよく柿を食う客だ", &options).unwrap().len();
    let long = FAST.speak(&"となりの客はよく柿を食う客だ".repeat(50), &options).unwrap().len();
    assert!(long > 30 * short, "{long} samples against {short} for one");
    let slow = Options { speed: 0.25, ..options };
    assert!(FAST.speak(&"となりの客はよく柿を食う客だ".repeat(5), &slow).unwrap().len() > 10 * short);
}

#[test]
#[ignore = "needs the models"]
fn what_cannot_be_spoken_is_an_error() {
    let options = Options::default();
    for text in ["", "★☆★", "\n", "っー。"] {
        assert!(matches!(FAST.speak(text, &options), Err(Error::Other(_))), "{text:?}");
    }
    // A sentence that cannot be read does not keep the others from being spoken.
    let both = FAST.speak("こんにちは。ー。さようなら。", &options).unwrap();
    assert!(both == FAST.speak("こんにちは。さようなら。", &options).unwrap());
    assert!(FAST.speak(TEXT, &Options { voice: 9, ..options.clone() }).is_err());
    assert!(FAST.speak(TEXT, &Options { speed: 0.0, ..options }).is_err());
    assert!(
        Engine::new(
            b"GGUF".to_vec(),
            Reader::ChibiYomi { model: Vec::new(), words: String::new() },
            Precision::Fast
        )
        .is_err()
    );
}

#[test]
#[ignore = "needs the models"]
fn starts_tell_where_the_pauses_are() {
    let options = Options::default();
    let utterance = FAST.read("明日は雨が降るので、傘を持っていきましょう。").unwrap().unwrap();
    let speech = FAST.synthesize_timed(&utterance, &options).unwrap();
    assert!(speech.samples == FAST.synthesize(&utterance, &options).unwrap());
    assert_eq!(speech.starts.len(), utterance.ids.len());
    let pause = speech.starts.iter().position(|(kind, _)| *kind == Kind::Pause).unwrap();
    let (from, to) = (speech.starts[pause].1, speech.starts[pause + 1].1);
    let power = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    // Its middle half is silent.
    let quarter = (to - from) / 4;
    assert!(
        quarter > 1000
            && power(&speech.samples[from + quarter..to - quarter]) < 1e-3 * power(&speech.samples)
    );
    assert!(speech.starts.iter().all(|(_, start)| *start <= speech.samples.len()));
}

#[test]
#[ignore = "needs the models"]
fn eight_bits_in_memory_give_the_audio_of_four() {
    let options = Options::default();
    assert!(load(Precision::Fast).speak(TEXT, &options).unwrap() == FAST.speak(TEXT, &options).unwrap());
}

#[cfg(feature = "lexibit")]
fn with_lexibit() -> Engine {
    let reader =
        Reader::LexiBitYomi { model: file("lexibit-yomi-fast.lbq"), dictionary: file("dictionary.lyx") };
    Engine::new(file("chibi-tts-int4.gguf"), reader, Precision::default()).unwrap()
}

#[cfg(feature = "lexibit")]
#[test]
#[ignore = "needs the models"]
fn lexibit_readings_are_those_of_the_published_version() {
    let engine = with_lexibit();
    let numbers = |v: &str| -> Vec<usize> { v.split(',').map(|n| n.parse().unwrap()).collect() };
    for line in include_str!("fixtures/lexibit.tsv").lines() {
        let (sentence, want) = line.split_once('\t').unwrap();
        let (ids, pitch) = want.split_once(' ').unwrap();
        let want = Utterance { ids: numbers(ids), pitch: numbers(pitch) };
        assert_eq!(engine.read(sentence).unwrap(), Some(want), "{sentence}");
    }
}

#[cfg(feature = "lexibit")]
#[test]
#[ignore = "needs the models"]
fn lexibit_yomi_reads_too() {
    let engine = with_lexibit();
    assert!(engine.speak("ケーキの1/4を食べた。", &Options::default()).unwrap().len() > 24_000);
    let options = Options { threads: 3, ..Options::default() };
    assert!(engine.speak(TEXT, &options).unwrap() == engine.speak(TEXT, &Options::default()).unwrap());
    assert!(engine.read("。").unwrap().is_none() && engine.read("ー。").unwrap().is_none());
    assert!(!engine.speak(&"となりの客はよく柿を食う客だ".repeat(50), &options).unwrap().is_empty());
}
