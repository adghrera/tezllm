//! Qwen4 GPU-vs-CPU GEMV microbenchmark.
//!
//! Uploads representative Qwen4-35B tensors to the device and times the HIP
//! `tezllm_gemv` kernel against the single-threaded `refcpu::gemv` reference on
//! the same input, reporting effective read bandwidth and the GPU speedup. This
//! answers the key feasibility question for the 100 tok/s target: does the GPU
//! GEMV path deliver the bandwidth the per-token weight read needs, for every
//! dtype Qwen4 uses (and is any dtype's kernel unoptimized)?
//!
//!   cargo run -p tezllm-core --release --example q4_gpu_gemv -- \
//!     <part1.gguf> <part2.gguf>

use std::time::Instant;

use tezllm_core::Qwen4Config;
use tezllm_hip::{refcpu, Buffer, Device};

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn dtype_name(code: i32) -> &'static str {
    match code {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 8 => "Q8_0", 12 => "Q4_K",
        13 => "Q5_K", 14 => "Q6_K", 20 => "IQ4_NL", 30 => "BF16", _ => "?",
    }
}

/// GGUF dtype -> kernel/refcpu dtype code (mirrors `core::weights::hip_dtype`,
/// which is crate-private).
fn gguf_dtype(t: tezllm_gguf::GGUFType) -> Option<i32> {
    use tezllm_gguf::GGUFType as G;
    Some(match t {
        G::F32 => refcpu::F32,
        G::F16 => refcpu::F16,
        G::BF16 => refcpu::BF16,
        G::Q4_0 => refcpu::Q4_0,
        G::Q8_0 => refcpu::Q8_0,
        G::Q4_K => refcpu::Q4_K,
        G::Q5_K => refcpu::Q5_K,
        G::Q6_K => refcpu::Q6_K,
        G::IQ4_NL => refcpu::IQ4_NL,
        _ => return None,
    })
}

/// Benchmark one matrix: GPU kernel vs single-threaded refcpu, same input.
fn bench(name: &str, bytes: &[u8], dtype: i32, rows: usize, cols: usize, x: &[f32]) {
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes");
    let w_buf = Buffer::upload(bytes).expect("upload W");
    let x_buf = Buffer::upload(&f32_to_bytes(x)).expect("upload x");
    let y_buf = Buffer::alloc(rows * 4).expect("alloc y");

    // GPU: warm up (first launch pays module load), then time `reps` launches.
    let reps = if rows * cols > 50_000_000 { 5 } else { 20 };
    unsafe {
        tezllm_hip::gemv(w_buf.ptr(), dtype, rows, cols, x_buf.ptr().cast::<f32>(), y_buf.ptr().cast::<f32>())
            .expect("gpu gemv warmup");
    }
    Device::synchronize().expect("sync");
    let t0 = Instant::now();
    for _ in 0..reps {
        unsafe {
            tezllm_hip::gemv(w_buf.ptr(), dtype, rows, cols, x_buf.ptr().cast::<f32>(), y_buf.ptr().cast::<f32>())
                .expect("gpu gemv");
        }
    }
    Device::synchronize().expect("sync");
    let gpu_t = t0.elapsed().as_secs_f64() / reps as f64;

    // CPU: single-threaded refcpu reference (the production path parallelizes
    // this across rows; we compare raw per-kernel rate here).
    let t0 = Instant::now();
    let y_cpu = refcpu::gemv(bytes, dtype, rows, cols, x);
    let cpu_t = t0.elapsed().as_secs_f64();

    // Numerical agreement (GPU vs CPU).
    let y_gpu = bytes_to_f32(&y_buf.download().expect("download y"));
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for i in 0..rows {
        dot += (y_gpu[i] as f64) * (y_cpu[i] as f64);
        na += (y_gpu[i] as f64) * (y_gpu[i] as f64);
        nb += (y_cpu[i] as f64) * (y_cpu[i] as f64);
        max_abs = max_abs.max((y_gpu[i] - y_cpu[i]).abs());
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);

    let bytes_read = (rows * rb) as f64;
    let gpu_gbs = bytes_read / gpu_t / 1e9;
    let cpu_gbs = bytes_read / cpu_t / 1e9;
    let gpu_ms = gpu_t * 1e3;
    let cpu_ms = cpu_t * 1e3;
    let speedup = cpu_t / gpu_t;
    println!(
        "{name:<28} {dn:<7} [{rows:>6}x{cols:<5}] GPU {gpu_ms:>8.3} ms ({gpu_gbs:>6.1} GB/s) | \
         CPU {cpu_ms:>9.1} ms ({cpu_gbs:>5.2} GB/s) | speedup {speedup:>7.1}x | cos {cos:.6} max|d| {max_abs:.2e}",
        dn = dtype_name(dtype),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 2, "usage: q4_gpu_gemv <part1.gguf> <part2.gguf>");
    let paths: Vec<&str> = args.iter().map(|s| s.as_str()).collect();

    Device::init(0).expect("device init");
    let f = tezllm_gguf::GgufFile::open(&paths).expect("open");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let _ = cfg;

    // Deterministic pseudo-random input in [-1, 1].
    let mut seed = 0x12345678u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u32 << 24) as f32 - 1.0
    };

    let e = 2048usize;
    let x: Vec<f32> = (0..e).map(|_| rnd()).collect();

    // Representative per-token GEMVs, one per dtype the model actually uses.
    let cases: &[(&str, &str)] = &[
        ("SSM attn_qkv_gate (blk.0)", "blk.0.attn_qkv_gate.weight"), // Q8_0 [12288,2048]
        ("SSM ssm_out (blk.0)", "blk.0.ssm_out.weight"),
        ("full-attn q (blk.3)", "blk.3.attn_q.weight"),
        ("full-attn wo (blk.3)", "blk.3.attn_output.weight"),
        ("MoE router (blk.0)", "blk.0.ffn_gate_inp.weight"),
        ("MoE shared gate (blk.0)", "blk.0.ffn_gate_shexp.weight"),
        ("hc attn up (blk.0)", "blk.0.hc_attn_up.weight"),
        ("lm_head output", "output.weight"),
    ];
    for (label, tname) in cases {
        let t = f.tensor(tname).unwrap_or_else(|| panic!("missing {tname}"));
        let bytes = f.tensor_data(t).expect("tensor_data");
        let (rows, cols) = t.rows_cols().expect("rows_cols");
        let dtype = gguf_dtype(t.dtype).unwrap_or_else(|| panic!("dtype {tname}"));
        // Match x length to cols (pad/truncate deterministically).
        let xv: Vec<f32> = if cols as usize == e {
            x.clone()
        } else {
            (0..cols as usize).map(|_| rnd()).collect()
        };
        bench(label, bytes, dtype, rows as usize, cols as usize, &xv);
    }

    // One MoE expert slice (Q4_K [512,2048]) — the per-token expert access.
    if let Some(t) = f.tensor("blk.0.ffn_gate_exps.weight") {
        // 3-D [expert, ffn, embd]: the 2-D matrix is [expert*ffn, embd]; cols is
        // the last dim (rows_cols() rejects 3-D, so read the shape directly).
        let cols = *t.shape.last().expect("shape") as usize;
        let dtype = gguf_dtype(t.dtype).expect("dtype");
        let rb = refcpu::row_bytes(dtype, cols).unwrap();
        let all = f.tensor_data(t).expect("data");
        let ff = 512usize; // expert_ffn
        let expert = 3usize;
        let slice = &all[expert * ff * rb..(expert + 1) * ff * rb];
        let xv: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        bench("MoE expert gate (e3)", slice, dtype, ff, cols, &xv);
    }
}