//! Bring-up check: dequantize real Qwen4 tensors through the refcpu golden
//! reference and report finite/value-range stats. Verifies the IQ4_NL and
//! Q5_K block layouts against the actual GGUF file (not just synthetic
//! blocks). The model is gitignored, so this is a manual tool:
//!
//!   cargo run -p tezllm-core --release --example qwen4_dequant_check -- \
//!     models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
//!     models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf

use std::path::PathBuf;
use tezllm_gguf::GgufFile;
use tezllm_hip::{refcpu, Buffer, Device};

/// Deterministic activation vector (same on CPU and GPU paths).
fn test_x(cols: usize) -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    (0..cols)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u32 << 24) as f32 - 1.0
        })
        .collect()
}

/// Run the GPU GEMV kernel and the refcpu golden reference over the first `n`
/// rows of a real tensor and compare (2e-3 rel, denominator floored at 1.0 —
/// the same gate the synthetic kernel tests use). This is the *direct* check
/// that the kernel's IQ4_NL / Q5_K dequant matches the real file's layout.
fn gemv_check(name: &str, dtype: i32, bytes: &[u8], rows: usize, cols: usize, n: usize) {
    let rb = refcpu::row_bytes(dtype, cols).unwrap();
    let n = n.min(rows);
    let slice = &bytes[..n * rb];
    let x = test_x(cols);
    let expected = refcpu::gemv(slice, dtype, n, cols, &x);

    let _dev = match Device::init(0) {
        Ok(d) => d,
        Err(e) => {
            println!("{name:<34} dtype={dtype:<3} GPU GEMV: skipped ({e})");
            return;
        }
    };
    let wbuf = Buffer::upload(slice).unwrap();
    let xbuf = Buffer::upload(&tezllm_core::f32s_to_bytes(&x)).unwrap();
    let ybuf = Buffer::alloc(n * 4).unwrap();
    unsafe {
        tezllm_hip::gemv(wbuf.ptr(), dtype, n, cols, xbuf.ptr().cast(), ybuf.ptr().cast())
    }
    .unwrap();
    Device::synchronize().unwrap();
    let got = tezllm_core::bytes_to_f32s(&ybuf.download().unwrap());

    let mut checked = 0;
    let mut worst = 0f32;
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        if !e.is_finite() {
            continue;
        }
        let scale = e.abs().max(1.0);
        let rel = (g - e).abs() / scale;
        worst = worst.max(rel);
        assert!(rel < 2e-3, "{name} dtype {dtype} row {i}: gpu {g} vs cpu {e}");
        checked += 1;
    }
    assert!(checked > n / 2, "{name}: too many non-finite results");
    println!(
        "{name:<34} dtype={dtype:<3} GPU GEMV vs refcpu over {n} rows x {cols} cols: OK \
         (checked {checked}, worst rel err {worst:.2e})"
    );
}

fn stats(name: &str, dtype: i32, bytes: &[u8], rows: usize, cols: usize) {
    let rb = refcpu::row_bytes(dtype, cols).unwrap();
    let mut finite = 0usize;
    let mut nan = 0usize;
    let (mut mn, mut mx) = (f32::MAX, f32::MIN);
    let nrows = rows.min(64); // sample the first 64 rows
    for r in 0..nrows {
        let row = &bytes[r * rb..r * rb + rb];
        for i in 0..cols {
            let v = refcpu::dequant_at(dtype, row, i);
            if v.is_nan() {
                nan += 1;
            } else if v.is_finite() {
                finite += 1;
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
    }
    let total = nrows * cols;
    println!(
        "{name:<34} dtype={dtype:<3} rows={rows:<8} cols={cols:<6} sampled={nrows} rows: \
         finite={}/{} nan={} range=[{mn:.4}, {mx:.4}]",
        finite, total, nan
    );
    assert!(nan == 0, "{name}: produced NaNs — layout likely wrong");
    assert!(finite > total / 2, "{name}: too many non-finite values");
}

fn main() {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    assert!(!args.is_empty(), "usage: qwen4_dequant_check <part1.gguf [part2 ...]>");
    let f = GgufFile::open(&args).expect("open");

    // IQ4_NL: token embedding (part 1) and the big PLE table (part 2).
    for name in ["token_embd.weight", "per_layer_token_embd.weight"] {
        if let Some(t) = f.tensor(name) {
            let (rows, cols) = t.rows_cols().unwrap();
            let bytes = f.tensor_data(t).unwrap();
            stats(name, refcpu::IQ4_NL, bytes, rows as usize, cols as usize);
        }
    }
    // Q5_K / Q4_K: MoE expert tensors are 3-D [experts, rows, cols]; check
    // expert 0 (the first rows*cols-element slice).
    for (name, dtype) in [
        ("blk.0.ffn_down_exps.weight", refcpu::Q5_K),
        ("blk.0.ffn_gate_exps.weight", refcpu::Q4_K),
    ] {
        if let Some(t) = f.tensor(name) {
            let s = &t.shape;
            assert_eq!(s.len(), 3, "{name}: expected a 3-D expert tensor");
            let (rows, cols) = (s[1] as usize, s[2] as usize);
            let bytes = f.tensor_data(t).unwrap();
            stats(name, dtype, bytes, rows, cols);
        }
    }
    // Q8_0 spot check (attention QKV gate, 2-D).
    if let Some(t) = f.tensor("blk.0.attn_qkv_gate.weight") {
        let (rows, cols) = t.rows_cols().unwrap();
        let bytes = f.tensor_data(t).unwrap();
        stats("blk.0.attn_qkv_gate", refcpu::Q8_0, bytes, rows as usize, cols as usize);
    }

    // Direct GPU-vs-refcpu GEMV checks on real tensor data (the new dtypes).
    if let Some(t) = f.tensor("token_embd.weight") {
        let (rows, cols) = t.rows_cols().unwrap();
        let bytes = f.tensor_data(t).unwrap();
        gemv_check("token_embd[IQ4_NL]", refcpu::IQ4_NL, bytes, rows as usize, cols as usize, 64);
    }
    if let Some(t) = f.tensor("blk.0.ffn_down_exps.weight") {
        let s = &t.shape;
        let (rows, cols) = (s[1] as usize, s[2] as usize);
        let bytes = f.tensor_data(t).unwrap();
        // expert 0 slice: first rows*rb bytes
        let rb = refcpu::row_bytes(refcpu::Q5_K, cols).unwrap();
        let expert0 = &bytes[..rows * rb];
        gemv_check("ffn_down_exps[Q5_K]", refcpu::Q5_K, expert0, rows, cols, 64);
    }

    println!("OK: all sampled tensors dequantize to finite values; GPU GEMV matches refcpu on real data.");
}
