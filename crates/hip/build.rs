//! Build script: compile the HIP kernels into a static library with hipcc.
//!
//! - Locates hipcc via $HIP_PATH / $ROCM_PATH / PATH (ROCm is sometimes
//!   installed outside /opt/rocm, so we probe several roots).
//! - Compiles kernels for the GPUs listed in TEZLLM_GPUS (default:
//!   "gfx1151,gfx1201" — Strix Halo today, AI PRO R9700 later), or for the
//!   host's detected arch if TEZLLM_GPUS=host.
//! - Archives into libtezllm_kernels.a and emits link directives + rpath.
//! - Env overrides: TEZLLM_HIPCC (explicit compiler), TEZLLM_KERNELS=0 to skip
//!   (pure-Rust fallback builds), TEZLLM_RPATH (extra rpath dirs).

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    println!("cargo:rerun-if-changed=kernels/tezllm_kernels.hip");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=TEZLLM_KERNELS");
    println!("cargo:rerun-if-env-changed=TEZLLM_GPUS");
    println!("cargo:rerun-if-env-changed=TEZLLM_HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");

    if env::var("TEZLLM_KERNELS").as_deref() == Ok("0") {
        // Escape hatch for doc/CI builds without ROCm: emit no link directives.
        // Note: linking tezllm-hip will then fail with undefined kernel symbols —
        // that is expected; this mode exists only for `cargo doc` / syntax checks.
        println!("cargo:warning=TEZLLM_KERNELS=0: skipping HIP kernel build (link will fail)");
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let archs = match env::var("TEZLLM_GPUS").unwrap_or_else(|_| "gfx1151,gfx1201".into()).as_str() {
        "host" => detect_host_archs(),
        s => s.to_string(),
    };

    let hipcc = find_hipcc().unwrap_or_else(|| {
        panic!(
            "hipcc not found. Install ROCm or set TEZLLM_HIPCC=/path/to/hipcc, \
             or build with TEZLLM_KERNELS=0 to skip GPU kernels."
        )
    });

    let lib_name = "libtezllm_kernels.a";
    let obj = out_dir.join("tezllm_kernels.o");
    let lib = out_dir.join(lib_name);

    let hip_root = hipcc
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("/usr"));

    // 1) compile kernels -> object file
    let mut cc = Command::new(&hipcc);
    cc.arg("-x").arg("hip")
        .arg("kernels/tezllm_kernels.hip")
        .arg("-c")
        .arg("-o").arg(&obj)
        .arg("-O3");
    for arch in archs.split(',').filter(|s| !s.trim().is_empty()) {
        cc.arg(format!("--offload-arch={}", arch.trim()));
    }
    let status = cc.status().expect("failed to run hipcc");
    assert!(status.success(), "hipcc failed compiling kernels");

    // 2) archive
    let ar = hip_root.join("bin/llvm-ar");
    let ar = if ar.exists() { ar } else { PathBuf::from("llvm-ar") };
    let status = Command::new(&ar)
        .arg("rcs").arg(&lib).arg(&obj)
        .status()
        .expect("failed to run llvm-ar");
    assert!(status.success(), "llvm-ar failed");

    // 3) link directives
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tezllm_kernels");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    // ROCm libraries live wherever hipcc does; add likely roots to the rpath
    // so the binary finds libamdhip64.so without LD_LIBRARY_PATH.
    let mut rpaths = vec![
        hip_root.join("lib").display().to_string(),
        "/usr/lib".into(),
        "/usr/lib64".into(),
    ];
    if let Some(extra) = env::var("TEZLLM_RPATH").ok() {
        rpaths.extend(extra.split(':').map(String::from));
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", rpaths.join(":"));

    // Record where the archive landed for lib.rs.
    println!("cargo:rustc-env=TEZLLM_KERNEL_LIB={}", lib.display());
    println!("cargo:rustc-env=TEZLLM_KERNEL_ARCHS={archs}");
}

fn find_hipcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("TEZLLM_HIPCC") {
        return Some(PathBuf::from(p));
    }
    for root in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(p) = env::var(root) {
            let cand = Path::new(&p).join("bin/hipcc");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    // which hipcc
    if let Ok(out) = Command::new("which").arg("hipcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }
    // common fallbacks (including non-standard installs)
    for p in [
        "/opt/rocm/bin/hipcc",
        "/usr/bin/hipcc",
        "/usr/local/bin/hipcc",
        "/usr/local/rocm/bin/hipcc",
    ] {
        if Path::new(p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    None
}

/// Ask rocminfo which GPU this host has; fall back to gfx1151 (dev box).
fn detect_host_archs() -> String {
    if let Ok(out) = Command::new("rocminfo").output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("  Name: gfx") {
                    let arch: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
                    if !arch.is_empty() {
                        return format!("gfx{arch}");
                    }
                }
            }
        }
    }
    "gfx1151".into()
}