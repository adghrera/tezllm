//! Dump every tensor: name, shape, dtype, part. For architecture bring-up.
//!
//! cargo run -p tezllm-gguf --example dump_all -- <model.gguf [part2.gguf ...]>

use std::path::PathBuf;
use tezllm_gguf::GgufFile;

fn main() {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    assert!(!args.is_empty(), "usage: dump_all <model.gguf [more parts...]>");
    let f = GgufFile::open(&args).expect("failed to open GGUF");
    for t in &f.tensors {
        println!(
            "{:<52} shape={:?} dtype={:<8} part={} nbytes={}",
            t.name,
            t.shape,
            t.dtype.name(),
            t.part,
            t.nbytes().unwrap_or(0)
        );
    }
}
