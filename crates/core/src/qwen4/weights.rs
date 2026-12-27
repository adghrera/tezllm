//! Qwen4-35B (`qwen4exp`) weights, kept host-resident in their on-disk
//! (quantized) layout for the CPU reference forward pass.
//!
//! Mirrors [`crate::cpu`]'s `HostTensor`: quantized bytes + a `refcpu::gemv`
//! that dequantizes on the fly. 3-D expert tensors (`ffn_{gate,up,down}_exps`)
//! are stored as the equivalent 2-D matrix (leading dims collapsed into rows),
//! which is exactly their contiguous byte layout.

use std::ffi::c_void;

use tezllm_gguf::{GGUFType, GgufFile};
use tezllm_hip::{refcpu, Buffer, Device};

use crate::weights::hip_dtype;
use crate::{CoreError, Result};

/// Device-resident backing for a [`HostTensor`]: the quantized weight matrix
/// plus per-launch scratch input/output buffers. Present only when the tensor
/// is driven by the HIP GEMV kernels; `HostTensor::gpu == None` keeps the pure
/// CPU (`refcpu`) path bit-identical to before.
pub struct GpuTensor {
    /// Quantized weights, `rows*cols` in on-disk layout (device memory).
    pub w: Buffer,
    /// Scratch input vector, `cols` floats.
    pub x: Buffer,
    /// Scratch output vector, `rows` floats.
    pub y: Buffer,
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32_slice(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A 2-D weight tensor resident in host memory, kept in its on-disk
/// (quantized) layout. Row `o` occupies `bytes[o*rb .. (o+1)*rb]` with
/// `rb = refcpu::row_bytes(dtype, cols)`.
pub struct HostTensor {
    pub bytes: Vec<u8>,
    pub dtype: i32,
    pub rows: usize,
    pub cols: usize,
    /// Optional device backing; when `Some`, [`HostTensor::gemv`] /
    /// [`HostTensor::gemv_rows`] run the HIP GEMV kernels instead of `refcpu`.
    pub gpu: Option<GpuTensor>,
}

impl HostTensor {
    fn dtype_of(_f: &GgufFile, name: &str, t_dtype: GGUFType) -> Result<i32> {
        hip_dtype(t_dtype).ok_or_else(|| CoreError::UnsupportedDtype {
            name: name.to_string(),
            dtype: t_dtype as u32,
        })
    }

    /// Load a 1-D or 2-D tensor as-is.
    pub fn load(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?.to_vec();
        let (rows, cols) = t.rows_cols()?;
        let dtype = Self::dtype_of(f, name, t.dtype)?;
        Ok(Self { bytes, dtype, rows: rows as usize, cols: cols as usize, gpu: None })
    }

    /// Load a 3-D tensor `[e, a, b]` as the 2-D matrix `[e*a, b]` (its
    /// contiguous byte layout). Used for the per-expert weights, where expert
    /// `e` occupies rows `[e*a, (e+1)*a)`.
    pub fn load_3d(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?.to_vec();
        let dtype = Self::dtype_of(f, name, t.dtype)?;
        if t.shape.len() != 3 {
            return Err(CoreError::Config(format!(
                "`{name}`: expected a 3-D tensor, got {} dims",
                t.shape.len()
            )));
        }
        let e = t.shape[0] as usize;
        let a = t.shape[1] as usize;
        let b = t.shape[2] as usize;
        Ok(Self { bytes, dtype, rows: e * a, cols: b, gpu: None })
    }

    /// `y = W·x` (one token). Parallel across output rows. Uses the HIP GEMV
    /// kernels when this tensor has device backing, else the CPU `refcpu` path.
    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        match &self.gpu {
            Some(g) => self.gpu_gemv(g, 0, self.rows, x),
            None => gemv_parallel(&self.bytes, self.dtype, self.rows, self.cols, x),
        }
    }

    /// The `rows` slice `[r0, r1)` of this matrix as one GEMV (for one expert's
    /// block of rows). `x` must have `cols` elements.
    pub fn gemv_rows(&self, r0: usize, r1: usize, x: &[f32]) -> Vec<f32> {
        match &self.gpu {
            Some(g) => self.gpu_gemv(g, r0, r1, x),
            None => {
                let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
                gemv_parallel(&self.bytes[r0 * rb..r1 * rb], self.dtype, r1 - r0, self.cols, x)
            }
        }
    }

    /// GPU GEMV over rows `[r0, r1)` of this tensor's device matrix: copy `x`
    /// into the scratch input, launch the kernel over the row slice, then copy
    /// the `r1-r0` outputs back. The weight base is offset by `r0*rb` so the
    /// kernel's per-row addressing matches a standalone `[r1-r0, cols]` matrix.
    fn gpu_gemv(&self, g: &GpuTensor, r0: usize, r1: usize, x: &[f32]) -> Vec<f32> {
        let rows = r1 - r0;
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        g.x.copy_from_host(&f32_slice_to_bytes(x)).expect("gpu gemv: upload x");
        let w_base = unsafe { (g.w.ptr() as *mut u8).add(r0 * rb) } as *const c_void;
        unsafe {
            tezllm_hip::gemv(
                w_base, self.dtype, rows, self.cols,
                g.x.ptr().cast::<f32>(), g.y.ptr().cast::<f32>(),
            )
        }
        .expect("gpu gemv: launch");
        Device::synchronize().expect("gpu gemv: sync");
        let yb = g.y.download_partial(rows * 4).expect("gpu gemv: download y");
        bytes_to_f32_slice(&yb)
    }

    /// Upload this tensor's weights to the device and allocate the scratch
    /// input/output buffers. After this, [`Self::gemv`] / [`Self::gemv_rows`]
    /// run the HIP GEMV kernels instead of the CPU path.
    pub fn upload_gpu(&mut self) -> Result<()> {
        let w = Buffer::upload(&self.bytes)?;
        let x = Buffer::alloc(self.cols * 4)?;
        let y = Buffer::alloc(self.rows * 4)?;
        self.gpu = Some(GpuTensor { w, x, y });
        Ok(())
    }

    /// Dequantize a single row to fp32 (embedding gather).
    pub fn row(&self, r: usize) -> Result<Vec<f32>> {
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        if (r + 1) * rb > self.bytes.len() {
            return Err(CoreError::Config(format!("row {r} out of bounds")));
        }
        Ok(refcpu::dequant_row(self.dtype, &self.bytes[r * rb..(r + 1) * rb], self.cols))
    }
}

/// Row-parallel GEMV over quantized weights (same scheme as [`crate::cpu`]).
fn gemv_parallel(w: &[u8], dtype: i32, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes for a loaded dtype");
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows)
        .min(32);
    if nthreads <= 1 || rows <= 64 {
        return refcpu::gemv(w, dtype, rows, cols, x);
    }
    let chunk = rows.div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nthreads);
        for ti in 0..nthreads {
            let r0 = ti * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                continue;
            }
            handles.push(s.spawn(move || {
                refcpu::gemv(&w[r0 * rb..r1 * rb], dtype, r1 - r0, cols, x)
            }));
        }
        let mut out = Vec::with_capacity(rows);
        for h in handles {
            out.extend_from_slice(&h.join().expect("gemv thread panicked"));
        }
        out
    })
}

/// Load a small tensor (norm / bias / vector) and dequantize it to flat fp32.
pub fn load_f32(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = f.require_tensor(name)?;
    let bytes = f.tensor_data(t)?;
    let (rows, cols) = t.rows_cols()?;
    let dtype = hip_dtype(t.dtype).ok_or_else(|| CoreError::UnsupportedDtype {
        name: name.to_string(),
        dtype: t.dtype as u32,
    })?;
    let (rows, cols) = (rows as usize, cols as usize);
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes");
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&refcpu::dequant_row(dtype, &bytes[r * rb..(r + 1) * rb], cols));
    }
    Ok(out)
}

/// Per-transformer-block weights, CPU layout. `None` for tensors that only
/// exist on one layer type (SSM vs full-attn) or on the PLE layer.
pub struct Q4Layer {
    // --- hyper-connections ---
    pub hc_attn_norm: Vec<f32>,
    pub hc_attn_up: HostTensor,
    pub hc_attn_down_inject: HostTensor,
    pub hc_ffn_norm: Vec<f32>,
    pub hc_ffn_up: HostTensor,
    pub hc_ffn_down_inject: HostTensor,
    // --- MoE router + experts ---
    pub ffn_gate_inp: HostTensor,
    pub ffn_gate_inp_shexp: Vec<f32>,
    pub ffn_gate_exps: HostTensor,
    pub ffn_up_exps: HostTensor,
    pub ffn_down_exps: HostTensor,
    pub ffn_gate_shexp: HostTensor,
    pub ffn_up_shexp: HostTensor,
    pub ffn_down_shexp: HostTensor,
    // --- SSM (gated-delta) ---
    pub attn_qkv_gate: Option<HostTensor>,
    pub ssm_beta_alpha: Option<HostTensor>,
    pub ssm_conv1d: Option<Vec<f32>>,
    pub ssm_a: Option<Vec<f32>>,
    pub ssm_dt_bias: Option<Vec<f32>>,
    pub ssm_norm: Option<Vec<f32>>,
    pub ssm_out: Option<HostTensor>,
    // --- full attention ---
    pub attn_q: Option<HostTensor>,
    pub attn_k: Option<HostTensor>,
    pub attn_v: Option<HostTensor>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub attn_output: Option<HostTensor>,
    // --- PLE (only the PLE layer) ---
    pub ple_key: Option<HostTensor>,
    pub ple_value: Option<HostTensor>,
    pub ple_norm_key: Option<Vec<f32>>,
    pub ple_norm_query: Option<Vec<f32>>,
    pub ple_norm_conv: Option<Vec<f32>>,
    pub ple_conv1d: Option<Vec<f32>>,
}

impl Q4Layer {
    fn load(f: &GgufFile, i: usize) -> Result<Self> {
        let m = |s: &str| HostTensor::load(f, &format!("blk.{i}.{s}"));
        let m3 = |s: &str| HostTensor::load_3d(f, &format!("blk.{i}.{s}"));
        let v = |s: &str| load_f32(f, &format!("blk.{i}.{s}"));
        let opt = |s: &str, load: fn(&GgufFile, &str) -> Result<HostTensor>| {
            if f.tensor(&format!("blk.{i}.{s}")).is_some() {
                load(f, &format!("blk.{i}.{s}")).ok()
            } else {
                None
            }
        };
        let opt_v = |s: &str| {
            if f.tensor(&format!("blk.{i}.{s}")).is_some() {
                load_f32(f, &format!("blk.{i}.{s}")).ok()
            } else {
                None
            }
        };
        Ok(Self {
            hc_attn_norm: v("hc_attn_norm.weight")?,
            hc_attn_up: m("hc_attn_up.weight")?,
            hc_attn_down_inject: m("hc_attn_down_inject.weight")?,
            hc_ffn_norm: v("hc_ffn_norm.weight")?,
            hc_ffn_up: m("hc_ffn_up.weight")?,
            hc_ffn_down_inject: m("hc_ffn_down_inject.weight")?,
            ffn_gate_inp: m("ffn_gate_inp.weight")?,
            ffn_gate_inp_shexp: v("ffn_gate_inp_shexp.weight")?,
            ffn_gate_exps: m3("ffn_gate_exps.weight")?,
            ffn_up_exps: m3("ffn_up_exps.weight")?,
            ffn_down_exps: m3("ffn_down_exps.weight")?,
            ffn_gate_shexp: m("ffn_gate_shexp.weight")?,
            ffn_up_shexp: m("ffn_up_shexp.weight")?,
            ffn_down_shexp: m("ffn_down_shexp.weight")?,
            attn_qkv_gate: opt("attn_qkv_gate.weight", HostTensor::load),
            ssm_beta_alpha: opt("ssm_beta_alpha.weight", HostTensor::load),
            ssm_conv1d: opt_v("ssm_conv1d.weight"),
            ssm_a: opt_v("ssm_a"),
            ssm_dt_bias: opt_v("ssm_dt.bias"),
            ssm_norm: opt_v("ssm_norm.weight"),
            ssm_out: opt("ssm_out.weight", HostTensor::load),
            attn_q: opt("attn_q.weight", HostTensor::load),
            attn_k: opt("attn_k.weight", HostTensor::load),
            attn_v: opt("attn_v.weight", HostTensor::load),
            attn_q_norm: opt_v("attn_q_norm.weight"),
            attn_k_norm: opt_v("attn_k_norm.weight"),
            attn_output: opt("attn_output.weight", HostTensor::load),
            ple_key: opt("ple_key.weight", HostTensor::load),
            ple_value: opt("ple_value.weight", HostTensor::load),
            ple_norm_key: opt_v("ple_norm_key.weight"),
            ple_norm_query: opt_v("ple_norm_query.weight"),
            ple_norm_conv: opt_v("ple_norm_conv.weight"),
            ple_conv1d: opt_v("ple_conv1d.weight"),
        })
    }

    /// Upload every matrix tensor of this layer to the device so its GEMVs run
    /// on the GPU. Norm / bias vectors (`Vec<f32>`) stay host-resident: they are
    /// consumed by host elementwise math, not GEMVs.
    pub fn upload_gpu(&mut self) -> Result<()> {
        self.hc_attn_up.upload_gpu()?;
        self.hc_attn_down_inject.upload_gpu()?;
        self.hc_ffn_up.upload_gpu()?;
        self.hc_ffn_down_inject.upload_gpu()?;
        self.ffn_gate_inp.upload_gpu()?;
        self.ffn_gate_exps.upload_gpu()?;
        self.ffn_up_exps.upload_gpu()?;
        self.ffn_down_exps.upload_gpu()?;
        self.ffn_gate_shexp.upload_gpu()?;
        self.ffn_up_shexp.upload_gpu()?;
        self.ffn_down_shexp.upload_gpu()?;
        let up = |o: &mut Option<HostTensor>| -> Result<()> {
            if let Some(t) = o {
                t.upload_gpu()?;
            }
            Ok(())
        };
        up(&mut self.attn_qkv_gate)?;
        up(&mut self.ssm_beta_alpha)?;
        up(&mut self.ssm_out)?;
        up(&mut self.attn_q)?;
        up(&mut self.attn_k)?;
        up(&mut self.attn_v)?;
        up(&mut self.attn_output)?;
        up(&mut self.ple_key)?;
        up(&mut self.ple_value)?;
        Ok(())
    }
}

/// The final head: an `hc_mix` (output norm) + the output projection.
pub struct Q4Head {
    pub hc_norm: Vec<f32>,
    pub hc_up: HostTensor,
    pub hc_down: HostTensor,
    pub output: HostTensor,
}

impl Q4Head {
    /// Upload the head's matrix tensors to the device (`hc_norm` stays on host).
    pub fn upload_gpu(&mut self) -> Result<()> {
        self.hc_up.upload_gpu()?;
        self.hc_down.upload_gpu()?;
        self.output.upload_gpu()?;
        Ok(())
    }
}

/// All Qwen4 weights in host memory.
pub struct Qwen4Weights {
    pub token_embd: HostTensor,
    pub per_layer_token_embd: HostTensor,
    pub head: Q4Head,
    /// Trunk layers (blk.0 .. blk.n_trunk-1). The MTP block (last) is skipped.
    pub layers: Vec<Q4Layer>,
}

impl Qwen4Weights {
    pub fn load(f: &GgufFile, n_trunk: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_trunk);
        for i in 0..n_trunk {
            layers.push(Q4Layer::load(f, i)?);
        }
        let head = Q4Head {
            hc_norm: load_f32(f, "output_hc_norm.weight")?,
            hc_up: HostTensor::load(f, "output_hc_up.weight")?,
            hc_down: HostTensor::load(f, "output_hc_down.weight")?,
            output: HostTensor::load(f, "output.weight")?,
        };
        Ok(Self {
            token_embd: HostTensor::load(f, "token_embd.weight")?,
            per_layer_token_embd: HostTensor::load(f, "per_layer_token_embd.weight")?,
            head,
            layers,
        })
    }

    /// Load all weights, then upload every **matrix** tensor to the device so
    /// the forward pass's GEMVs run on the GPU. The two embedding tables stay
    /// host-resident (they are gathered row-by-row via [`HostTensor::row`], not
    /// consumed by GEMVs). The returned weights' `gemv` / `gemv_rows` dispatch
    /// to the HIP kernels; norms / biases / conv weights stay on the host.
    pub fn load_gpu(f: &GgufFile, n_trunk: usize) -> Result<Self> {
        let mut w = Self::load(f, n_trunk)?;
        for layer in w.layers.iter_mut() {
            layer.upload_gpu()?;
        }
        w.head.upload_gpu()?;
        Ok(w)
    }
}