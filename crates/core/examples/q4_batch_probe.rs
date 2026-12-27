//! Isolate the Qwen4 batched-GEMV fault on the REAL layer-0 tensors.
//!
//!   cargo run -p tezllm-core --release --example q4_batch_probe -- <p1> <p2>

use std::time::Instant;

use tezllm_core::qwen4::weights::{GemvReq, Qwen4Weights};
use tezllm_core::Qwen4Config;
use tezllm_hip::{refcpu, Buffer, Device, GemvMultiDesc};

fn main() {
    let mut args = std::env::args().skip(1);
    let p1 = args.next().expect("usage: q4_batch_probe <part1.gguf> <part2.gguf>");
    let p2 = args.next().expect("missing part2.gguf");

    Device::init(0).expect("device init");
    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;

    println!("loading weights + uploading matrices to device...");
    let t0 = Instant::now();
    let w = Qwen4Weights::load_gpu(&f, n_trunk).expect("weights (gpu)");
    println!("  upload done in {:.2}s", t0.elapsed().as_secs_f64());

    let layer = &w.layers[0];
    let qkvz_t = layer.attn_qkv_gate.as_ref().expect("attn_qkv_gate");
    let ba_t = layer.ssm_beta_alpha.as_ref().expect("ssm_beta_alpha");
    let cols = qkvz_t.cols;
    let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.001 - 1.0).collect();

    println!(
        "qkvz: rows={} cols={} dtype={} w.ptr={:p} w.size={}",
        qkvz_t.rows,
        cols,
        qkvz_t.dtype,
        qkvz_t.gpu.as_ref().unwrap().w.ptr(),
        qkvz_t.gpu.as_ref().unwrap().w.size()
    );
    println!(
        "ba:   rows={} cols={} dtype={} w.ptr={:p} w.size={}",
        ba_t.rows,
        ba_t.cols,
        ba_t.dtype,
        ba_t.gpu.as_ref().unwrap().w.ptr(),
        ba_t.gpu.as_ref().unwrap().w.size()
    );

    // (1) single GEMV on each real tensor (the path that already works).
    println!("[1] single gemv qkvz ...");
    let y1 = qkvz_t.gemv(&x);
    Device::synchronize().expect("sync after single qkvz");
    println!("    ok, finite={}/{}", y1.iter().filter(|v| v.is_finite()).count(), y1.len());

    println!("[2] single gemv ba ...");
    let y2 = ba_t.gemv(&x);
    Device::synchronize().expect("sync after single ba");
    println!("    ok, finite={}/{}", y2.iter().filter(|v| v.is_finite()).count(), y2.len());

    // (3) manual gemv_multi on the SAME real tensors, fresh buffers (mirrors the
    // passing synthetic repro exactly).
    println!("[3] manual gemv_multi on real tensors ...");
    let rb = refcpu::row_bytes(qkvz_t.dtype, cols).expect("rb");
    let mode = tezllm_hip::gemv_mode_of(qkvz_t.dtype).expect("mode");
    let total_rows = qkvz_t.rows + ba_t.rows;

    let xbuf = Buffer::alloc(16384 * 4).expect("xbuf");
    xbuf.copy_from_host(&crate_f32_to_bytes(&x)).expect("x upload");
    let ybuf = Buffer::alloc(32768 * 4).expect("ybuf");

    let descs = [
        GemvMultiDesc {
            w: qkvz_t.gpu.as_ref().unwrap().w.ptr(),
            x: unsafe { (xbuf.ptr() as *const f32).add(0) },
            y: unsafe { (ybuf.ptr() as *mut f32).add(0) },
            row_bytes: rb as i64,
            rows: qkvz_t.rows as i32,
            cols: cols as i32,
            mode,
            n_blocks: 0,
        },
        GemvMultiDesc {
            w: ba_t.gpu.as_ref().unwrap().w.ptr(),
            x: unsafe { (xbuf.ptr() as *const f32).add(0) },
            y: unsafe { (ybuf.ptr() as *mut f32).add(qkvz_t.rows) },
            row_bytes: rb as i64,
            rows: ba_t.rows as i32,
            cols: cols as i32,
            mode,
            n_blocks: 0,
        },
    ];
    let row_cum = [0i32, qkvz_t.rows as i32, total_rows as i32];

    let descs_buf = Buffer::alloc(32 * std::mem::size_of::<GemvMultiDesc>()).expect("descs");
    let desc_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            descs.as_ptr() as *const u8,
            descs.len() * std::mem::size_of::<GemvMultiDesc>(),
        )
    };
    descs_buf.copy_from_host(desc_bytes).expect("desc upload");
    let cum_buf = Buffer::alloc(33 * 4).expect("cum");
    let cum_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4) };
    cum_buf.copy_from_host(cum_bytes).expect("cum upload");

    println!("    launching gemv_multi (total_rows={}) ...", total_rows);
    unsafe {
        tezllm_hip::gemv_multi(
            descs_buf.ptr() as *const GemvMultiDesc,
            cum_buf.ptr() as *const i32,
            2,
            total_rows,
        )
    }
    .expect("gemv_multi launch");
    Device::synchronize().expect("sync after manual multi  <-- fault would surface here");
    let yb = ybuf.download_partial(total_rows * 4).expect("download");
    let got: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    println!(
        "    ok, finite={}/{}  qkvz[0..2]={:?} ba[0..2]={:?}",
        got.iter().filter(|v| v.is_finite()).count(),
        total_rows,
        &got[..2],
        &got[qkvz_t.rows..qkvz_t.rows + 2]
    );

    // (4) the real gemv_batch (shared xbuf/ybuf, BatchBufs).
    println!("[4] Qwen4Weights::gemv_batch ...");
    let out = w
        .gemv_batch(&[GemvReq::full(qkvz_t), GemvReq::full(ba_t)], &[x.as_slice(), x.as_slice()])
        .expect("gemv_batch");
    Device::synchronize().expect("sync after gemv_batch");
    println!("    ok, qkvz[0..2]={:?} ba[0..2]={:?}", &out[0][..2], &out[1][..2]);

    println!("ALL OK");
}

fn crate_f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}