// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The constants of the file's keys, and the classes of the input symbols that synthesis treats apart.
use crate::gguf::Gguf;

const ARCH: &str = "chibi-tts";

fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

pub struct Config {
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    pub kernel: usize,
    pub encoder_layers: usize,
    pub prosody_layers: usize,
    pub acoustic_layers: usize,
    pub predictor: usize,
    pub hop: usize,
    pub sample_rate: f32,
    pub synth_fft: usize,
    pub synth_hop: usize,
    pub noise_fft: usize,
    pub noise_hop: usize,
    pub cep_causal: usize,
    pub cep_anti: usize,
    pub noise_cep: usize,
    pub harmonic_limit: f32,
    pub f0_min: f32,
    pub f0_max: f32,
    pub pitch_reference: f32,
    pub max_tokens: usize,
    pub max_frames: usize,
    /// The input symbols in id order.
    pub symbols: Vec<String>,
    /// Values of the pitch mark: none, low, high, and high before a fall.
    pub pitch_values: usize,
    pub voices: Vec<String>,
    /// Radians of phase noise in the harmonic filter, one value a voice.
    pub phase_noise: Vec<f32>,
    pub phase_smooth: usize,
    pub phase_start: f32,
    pub phase_full: f32,
    /// By id: the phonemes and <unk>, which always get frames; the voiced vowels; the utterance's edges.
    pub phones: Vec<bool>,
    pub vowels: Vec<bool>,
    pub edges: Vec<bool>,
}

// chibi_tts.text: the symbols of layout ja-l1-1 that are not phonemes, and the vowels.
const NOT_PHONES: [&str; 7] = ["<pad>", "<bos>", "<eos>", "<sp>", "_", "?", "!"];
const VOWELS: [&str; 5] = ["a", "i", "u", "e", "o"];
const EDGES: [&str; 2] = ["<bos>", "<eos>"];

impl Config {
    pub fn read(g: &Gguf) -> Result<Self, String> {
        g.require_layout(ARCH, 2)?;
        // The text side writes ids for this layout and devoicing rule.
        for (name, want) in [("input.layout", "ja-l1-1"), ("input.devoice", "devoice-v2")] {
            let got = g.str(&key(name))?;
            if got != want {
                return Err(format!("{} is {got}; this engine reads {want}", key(name)));
            }
        }
        let int = |name: &str| g.usize(&key(name));
        let float = |name: &str| g.f32(&key(name));
        let symbols = g.strings(&key("input.symbols"))?;
        let voices = g.strings(&key("voices"))?;
        let phase_noise = g.f32s(&key("phase_noise"))?;
        if phase_noise.len() != voices.len() {
            return Err(format!(
                "{} has {} values for {} voices",
                key("phase_noise"),
                phase_noise.len(),
                voices.len()
            ));
        }
        let class = |member: &dyn Fn(&str) -> bool| symbols.iter().map(|s| member(s)).collect::<Vec<bool>>();
        let (phones, vowels, edges) = (
            class(&|s| !NOT_PHONES.contains(&s)),
            class(&|s| VOWELS.contains(&s)),
            class(&|s| EDGES.contains(&s)),
        );
        let count = |flags: &[bool]| flags.iter().filter(|f| **f).count();
        if count(&vowels) != VOWELS.len() || count(&edges) != EDGES.len() {
            return Err(format!("{} lacks a vowel or an edge symbol", key("input.symbols")));
        }
        Ok(Config {
            channels: int("channels")?,
            heads: int("heads")?,
            feedforward: int("feedforward")?,
            kernel: int("kernel")?,
            encoder_layers: int("encoder_layers")?,
            prosody_layers: int("prosody_layers")?,
            acoustic_layers: int("acoustic_layers")?,
            predictor: int("predictor_channels")?,
            hop: int("hop")?,
            sample_rate: int("sample_rate")? as f32,
            synth_fft: int("synth_fft")?,
            synth_hop: int("synth_hop")?,
            noise_fft: int("noise_fft")?,
            noise_hop: int("noise_hop")?,
            cep_causal: int("cep_causal")?,
            cep_anti: int("cep_anti")?,
            noise_cep: int("noise_cep")?,
            harmonic_limit: float("harmonic_limit")?,
            f0_min: float("f0_min")?,
            f0_max: float("f0_max")?,
            pitch_reference: float("pitch_reference_hz")?,
            max_tokens: int("max_tokens")?,
            max_frames: int("max_frames")?,
            pitch_values: int("input.pitch_values")?,
            phase_smooth: int("phase_noise_smooth")?,
            phase_start: float("phase_noise_start")?,
            phase_full: float("phase_noise_full")?,
            symbols,
            voices,
            phase_noise,
            phones,
            vowels,
            edges,
        })
    }
}
