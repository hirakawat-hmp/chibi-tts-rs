//! What js/tts.js calls. The package's own interface is there; see README.md.
#![cfg(target_arch = "wasm32")]

use std::sync::Arc;

use chibi_tts_stream::chibi_tts_rs::{self, Engine, Options, Precision, Reader};
use chibi_tts_stream::{Markdown, Stream};
use wasm_bindgen::prelude::*;

/// A JavaScript function that reads a sentence with LexiBit-Yomi and gives its JSON.
struct Outside(js_sys::Function);

// SAFETY: this module is built without threads.
unsafe impl Send for Outside {}
unsafe impl Sync for Outside {}

impl Outside {
    fn read(&self, sentence: &str) -> Result<String, String> {
        let out =
            self.0.call1(&JsValue::NULL, &sentence.into()).map_err(|e| format!("LexiBit-Yomi: {e:?}"))?;
        out.as_string().ok_or_else(|| "LexiBit-Yomi gave no string".into())
    }
}

#[wasm_bindgen(js_name = isReading)]
pub fn is_reading(kana: &str) -> bool {
    chibi_tts_rs::is_reading(kana)
}

#[wasm_bindgen]
pub struct Runtime(Arc<Engine>);

#[wasm_bindgen]
impl Runtime {
    /// `voice` and `model` are GGUF files, `words` the text of words.tsv. Each of `written` is read as the one of `read`
    /// at the same place.
    #[wasm_bindgen(js_name = withChibi)]
    pub fn with_chibi(
        voice: Vec<u8>,
        model: Vec<u8>,
        words: String,
        written: Vec<String>,
        read: Vec<String>,
    ) -> Result<Runtime, JsError> {
        Runtime::new(voice, Reader::ChibiYomi { model, words }, written, read)
    }

    #[wasm_bindgen(js_name = withLexiBit)]
    pub fn with_lexibit(
        voice: Vec<u8>,
        reader: js_sys::Function,
        written: Vec<String>,
        read: Vec<String>,
    ) -> Result<Runtime, JsError> {
        let outside = Outside(reader);
        let reader = Reader::LexiBitOutside(Box::new(move |sentence| outside.read(sentence)));
        Runtime::new(voice, reader, written, read)
    }

    fn new(
        voice: Vec<u8>,
        reader: Reader,
        written: Vec<String>,
        read: Vec<String>,
    ) -> Result<Runtime, JsError> {
        let mut engine = Engine::new(voice, reader, Precision::default())?;
        engine.set_replacements(written.into_iter().zip(read).collect());
        Ok(Runtime(Arc::new(engine)))
    }

    pub fn voices(&self) -> Vec<String> {
        self.0.voices().to_vec()
    }

    #[wasm_bindgen(js_name = sampleRate)]
    pub fn sample_rate(&self) -> u32 {
        self.0.sample_rate()
    }

    pub fn speak(&self, text: &str, voice: usize, speed: f32) -> Result<Vec<f32>, JsError> {
        Ok(self.0.speak(text, &Options { voice, speed, threads: 1 })?)
    }

    pub fn stream(&self, voice: usize, speed: f32, markdown: bool) -> TextStream {
        let stream = Stream::new(self.0.clone(), Options { voice, speed, threads: 1 });
        TextStream { stream, markdown: markdown.then(Markdown::default) }
    }
}

#[wasm_bindgen]
pub struct TextStream {
    stream: Stream,
    markdown: Option<Markdown>,
}

#[wasm_bindgen]
impl TextStream {
    pub fn push(&mut self, text: &str) {
        match &mut self.markdown {
            Some(markdown) => self.stream.push(&markdown.push(text)),
            None => self.stream.push(text),
        }
    }

    pub fn finish(&mut self) {
        if let Some(markdown) = &mut self.markdown {
            self.stream.push(&markdown.finish());
        }
        self.stream.finish();
    }

    #[wasm_bindgen(js_name = nextAudio)]
    pub fn next_audio(&mut self) -> Result<Option<Vec<f32>>, JsError> {
        Ok(self.stream.next_audio()?)
    }
}
