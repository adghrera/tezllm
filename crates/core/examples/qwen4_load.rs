//! Qwen4 weight-ingest verification: upload **every** tensor of the
//! Qwen4-35B-A3B-UD-Q4_K_XL model to the GPU and check that each one's
//! offset resolves and its size is exact (device bytes == file bytes ==
//! `TensorInfo::nbytes`). This is the "memory layout at scale" half of
//! T-009: it proves the split-part GGUF path addresses all 912 tensors and
//! that the whole model is resident on the device simultaneously.
//!
//!   cargo run -p tezllm-core --release --example qwen4_load -- \
//!     models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
//!     models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf

use std::collections::BTreeMap;

use tezllm_core::Qwen4Config;
use tezllm_hip::{refcpu, Buffer};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 2, "usage: qwen4_load <part1.gguf> [part2 ...]");
    let paths: Vec<&str> = args.iter().map(|s| s.as_str()).collect();

    let f = tezllm_gguf::GgufFile::open(&paths).expect("open");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    println!(
        "config: {} layers ({} full-attn, {} SSM) vocab={} — {} tensors",
        cfg.n_layer,
        cfg.n_full_attn(),
        cfg.n_ssm(),
        cfg.vocab_size,
        f.tensors.len()
    );

    let (free0, total) = tezllm_hip::Device::mem_info().expect("mem info");
    let gib = 1024f64 * 1024f64 * 1024f64;
    println!("device: {:.1} GiB total, {:.1} GiB free before load", total as f64 / gib, free0 as f64 / gib);

    // Upload every tensor; keep them resident to prove simultaneous fit.
    let mut held: Vec<Buffer> = Vec::with_capacity(f.tensors.len());
    let mut total_bytes: u64 = 0;
    let mut by_dtype: BTreeMap<i32, (usize, u64)> = BTreeMap::new(); // dtype -> (count, bytes)
    let mut mismatches = 0usize;

    for t in &f.tensors {
        let bytes = f.tensor_data(t).expect("tensor_data");
        let buf = Buffer::upload(bytes).unwrap_or_else(|e| panic!("upload {}: {e}", t.name));
        let declared = t.nbytes().expect("nbytes");
        if buf.size() as u64 != bytes.len() as u64 || bytes.len() as u64 != declared {
            eprintln!(
                "SIZE MISMATCH {}: device={} file={} declared={}",
                t.name,
                buf.size(),
                bytes.len(),
                declared
            );
            mismatches += 1;
        }
        let code = gguf_dtype_code(t.dtype);
        let e = by_dtype.entry(code).or_insert((0, 0));
        e.0 += 1;
        e.1 += buf.size() as u64;
        total_bytes += buf.size() as u64;
        held.push(buf);
    }

    let (free1, _) = tezllm_hip::Device::mem_info().expect("mem info");
    println!("\nper-dtype (count, GiB):");
    for (code, (count, bytes)) in &by_dtype {
        let name = dtype_name(*code);
        println!("  {name:<8} {count:>4} tensors  {:>8.3} GiB", *bytes as f64 / gib);
    }
    println!(
        "\nTOTAL: {} tensors, {:.3} GiB resident ({} mismatches)",
        f.tensors.len(),
        total_bytes as f64 / gib,
        mismatches
    );
    // NB: on this unified-memory APU the free-memory delta also counts the
    // touched mmap'd GGUF pages, so it overstates the device-buffer usage; the
    // authoritative figure is `total_bytes` (sum of exact Buffer::upload sizes).
    println!(
        "device free: {:.1} GiB before -> {:.1} GiB after (delta includes touched file pages)",
        free0 as f64 / gib,
        free1 as f64 / gib
    );

    // Sanity: the IQ4_NL embeddings must have used the fixed 32-value block
    // (the per_layer table is the big one — 11,520,258,048 B = 10.73 GiB).
    if let Some(t) = f.tensor("per_layer_token_embd.weight") {
        let nb = t.nbytes().expect("nbytes");
        println!(
            "per_layer_token_embd: {} elements, {} B ({:.3} GiB, IQ4_NL 32-value block)",
            t.n_elements,
            nb,
            nb as f64 / gib
        );
        assert_eq!(nb, 11_520_258_048, "per_layer table byte count (IQ4_NL fix)");
    }

    assert_eq!(mismatches, 0, "every tensor size must match exactly");
    assert!(
        total_bytes as f64 / gib > 33.0 && total_bytes as f64 / gib < 35.0,
        "total should be ~33.7 GiB, got {:.3}",
        total_bytes as f64 / gib
    );
    // Drop at the end (frees device memory).
    held.clear();
    println!("OK: all {} tensors ingested, sizes exact, {} resident GiB.", f.tensors.len(), total_bytes as f64 / gib);
}

fn gguf_dtype_code(t: tezllm_gguf::GGUFType) -> i32 {
    use tezllm_gguf::GGUFType as G;
    match t {
        G::F32 => refcpu::F32,
        G::F16 => refcpu::F16,
        G::BF16 => refcpu::BF16,
        G::Q4_0 => refcpu::Q4_0,
        G::Q8_0 => refcpu::Q8_0,
        G::Q4_K => refcpu::Q4_K,
        G::Q6_K => refcpu::Q6_K,
        G::IQ4_NL => refcpu::IQ4_NL,
        G::Q5_K => refcpu::Q5_K,
        _ => -1,
    }
}

fn dtype_name(code: i32) -> &'static str {
    match code {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        20 => "IQ4_NL",
        30 => "BF16",
        _ => "?",
    }
}