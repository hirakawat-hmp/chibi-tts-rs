//! Loading, reading and speaking measured apart, with the heap: bench MODELS TEXT_FILE [--fast|--exact]
//! [--lexibit|--lexibit-standard]. The heap leaves out what wasmtime maps for LexiBit-Yomi, 27 MB.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use chibi_tts_rs::{Engine, Options, Precision, Reader};

/// The system's allocator, counting the bytes in use and the most there have been.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(p, layout) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// The most megabytes in use while `work` ran.
fn peak(work: impl FnOnce()) -> f64 {
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    work();
    PEAK.load(Relaxed) as f64 / 1e6
}

/// The median milliseconds of `runs` runs.
fn median(runs: usize, mut work: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[runs / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = |name: &str| std::fs::read(format!("{}/{name}", args[1])).unwrap();

    let mode = |name: &str| args.iter().any(|a| a == name);
    let precision = if mode("--exact") {
        Precision::Exact
    } else if mode("--fast") {
        Precision::Fast
    } else {
        Precision::Compact
    };
    let reader =
        ["lexibit", "lexibit-standard"].into_iter().find(|r| mode(&format!("--{r}"))).unwrap_or("chibi");
    let make = || {
        let reader = match reader {
            "chibi" => Reader::ChibiYomi {
                model: file("chibi-yomi-int4.gguf"),
                words: String::from_utf8(file("words.tsv")).unwrap(),
            },
            name => Reader::LexiBitYomi {
                model: file(&format!(
                    "lexibit-yomi-{}.lbq",
                    if name == "lexibit" { "fast" } else { "standard" }
                )),
                dictionary: file("dictionary.lyx"),
            },
        };
        Engine::new(file("chibi-tts-int4.gguf"), reader, precision).unwrap()
    };
    println!("load: {:.1} ms", median(5, || drop(black_box(make()))));
    let before = LIVE.load(Relaxed) as f64 / 1e6;
    let mut engine = None;
    let loading = peak(|| engine = Some(make())) - before;
    let engine = engine.unwrap();
    println!("memory: {:.1} MB, {loading:.1} while loading", LIVE.load(Relaxed) as f64 / 1e6 - before);
    let text = std::fs::read_to_string(&args[2]).unwrap();
    let sentences = Engine::sentences(&text);
    let options = Options::default();
    let audio = engine.speak(&text, &options).unwrap();
    let seconds = audio.len() as f64 / f64::from(engine.sample_rate());
    println!("{} sentences, {seconds:.1} s of audio", sentences.len());
    let read = || sentences.iter().map(|s| engine.read(s).unwrap()).collect::<Vec<_>>();
    let reading = median(5, || drop(black_box(read())));
    println!("read: {reading:.1} ms, {:.2} ms a sentence", reading / sentences.len() as f64);
    let utterances = read();
    let voicing = median(5, || {
        for u in utterances.iter().flatten() {
            black_box(engine.synthesize(u, &options).unwrap());
        }
    });
    println!("synthesize: {voicing:.1} ms, x{:.0}", seconds * 1e3 / voicing);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    for threads in [1, 2, 4, 6, 8].into_iter().filter(|t| *t <= cores) {
        let options = Options { threads, ..options.clone() };
        let mut same = true;
        let ms = median(5, || same &= engine.speak(&text, &options).unwrap() == audio);
        let most = peak(|| drop(black_box(engine.speak(&text, &options).unwrap()))) - before;
        println!(
            "speak, {threads} threads: {ms:.1} ms, x{:.0}, {most:.1} MB, same audio: {same}",
            seconds * 1e3 / ms
        );
    }
}
