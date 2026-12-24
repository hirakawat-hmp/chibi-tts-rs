use chibi_tts_rs::cli::{Program, Voice, main as run};

fn main() {
    run(&Program { name: "chibi-tts-rs", voice: Voice::File("chibi-tts-int4.gguf"), reader: "chibi" });
}
