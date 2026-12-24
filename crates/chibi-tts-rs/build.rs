//! Compiles lexibit/lexibit.wasm to machine code for the feature `lexibit`.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=lexibit/lexibit.wasm");
    #[cfg(feature = "lexibit")]
    if std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() != "wasm32" {
        // Cranelift, which is not optimized in a build script, needs more than the 1 MB of Windows' main thread.
        let compiler = std::thread::Builder::new().stack_size(64 << 20).spawn(lexibit::compile).unwrap();
        compiler.join().unwrap();
    }
}

#[cfg(feature = "lexibit")]
mod lexibit {
    pub fn compile() {
        let file = std::fs::read("lexibit/lexibit.wasm").unwrap();
        let mut config = wasmtime::Config::new();
        config.target(&std::env::var("TARGET").unwrap()).unwrap();
        let code = wasmtime::Engine::new(&config).unwrap().precompile_module(&relaxed(&file)).unwrap();
        let out = std::path::Path::new(&std::env::var_os("OUT_DIR").unwrap()).join("lexibit.cwasm");
        std::fs::write(out, code).unwrap();
    }

    fn number(bytes: &[u8], at: &mut usize) -> usize {
        let (mut value, mut shift) = (0, 0);
        loop {
            let byte = bytes[*at];
            *at += 1;
            value |= usize::from(byte & 127) << shift;
            shift += 7;
            if byte < 128 {
                return value;
            }
        }
    }

    /// The build with relaxed SIMD, which the section `lexibit.relaxed` gives as pieces of the file and new bytes, as
    /// LexiBit-Yomi's lexibit.mjs puts it together.
    fn relaxed(file: &[u8]) -> Vec<u8> {
        let mut at = 8;
        let delta = loop {
            let kind = file[at];
            at += 1;
            let size = number(file, &mut at);
            let section = &file[at..at + size];
            at += size;
            if kind == 0 {
                let mut name = 0;
                let length = number(section, &mut name);
                if &section[name..name + length] == b"lexibit.relaxed" {
                    break &section[name + length..];
                }
            }
        };
        let word = |at: usize| u32::from_le_bytes(delta[at..at + 4].try_into().unwrap()) as usize;
        let (mut out, mut at) = (Vec::with_capacity(word(0)), 4);
        while at < delta.len() {
            let tag = usize::from(u16::from_le_bytes([delta[at], delta[at + 1]]));
            let size = tag & 0x7fff;
            at += 2;
            if tag & 0x8000 != 0 {
                out.extend(&delta[at..at + size]);
                at += size;
            } else {
                out.extend(&file[word(at)..word(at) + size]);
                at += 4;
            }
        }
        assert_eq!(out.len(), word(0));
        out
    }
}
