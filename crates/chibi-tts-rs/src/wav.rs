/// A mono 16-bit WAV file of samples in -1..1.
pub fn wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let size = 2 * samples.len() as u32;
    let mut out = Vec::with_capacity(44 + 2 * samples.len());
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    // PCM, one channel
    out.extend([1, 0, 1, 0]);
    out.extend(sample_rate.to_le_bytes());
    out.extend((2 * sample_rate).to_le_bytes());
    // Bytes a frame, bits a sample
    out.extend([2, 0, 16, 0]);
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    for v in samples {
        out.extend(((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}
