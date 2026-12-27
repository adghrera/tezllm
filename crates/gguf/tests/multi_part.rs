//! Multi-part (split) GGUF loading — the deterministic mechanism test.
//!
//! A split model stores tensors across several GGUF files; each part has its own
//! header/metadata/tensor-info and its own tensor-data section. [`GgufFile::open`]
//! must resolve every tensor to the right *part* and the right *bytes* within it.
//!
//! This test builds two tiny synthetic parts with known F32 payloads and checks
//! exactly that: part assignment, per-part data-section offsets, and metadata
//! merging. Because the payloads are known, it catches an offset/`data_start`
//! mix-up that a bounds-only check would miss (a wrong-part read still lands
//! "in range"). It needs no external model, so it runs in CI.
//!
//! Real split models (e.g. Qwen4-35B-A3B's 24.7 GB + 11.5 GB parts) exercise the
//! same code path at scale; running one end-to-end additionally needs the model's
//! architecture, which is tracked separately (T-009).

use std::path::PathBuf;

use tezllm_gguf::GgufFile;

/// Little-endian `u64`-length-prefixed GGUF string.
fn gguf_str(s: &str) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + s.len());
    v.extend_from_slice(&(s.len() as u64).to_le_bytes());
    v.extend_from_slice(s.as_bytes());
    v
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(vals.len() * 4);
    for x in vals {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// Build one synthetic GGUF part: a single `general.architecture` KV pair plus
/// the given tensors `(name, dtype, file-order dims, data bytes)`. Tensor data
/// offsets are assigned contiguously from 0 (the reader only requires
/// `data_start + offset`, so contiguity is valid). The info section is padded to
/// 32 bytes so the data section starts exactly where the reader computes it.
fn build_part(arch: &str, tensors: &[(&str, u32, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes()); // tensor_count
    buf.extend_from_slice(&1u64.to_le_bytes()); // metadata_count

    // metadata: general.architecture = arch  (GGUF string type = 8)
    buf.extend_from_slice(&gguf_str("general.architecture"));
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&gguf_str(arch));

    // tensor infos (offsets contiguous)
    let mut offset = 0u64;
    let mut infos = Vec::with_capacity(tensors.len());
    for (name, dtype, dims, data) in tensors {
        let mut info = gguf_str(name);
        info.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            info.extend_from_slice(&d.to_le_bytes());
        }
        info.extend_from_slice(&dtype.to_le_bytes());
        info.extend_from_slice(&offset.to_le_bytes());
        infos.push(info);
        offset += data.len() as u64;
    }
    for info in &infos {
        buf.extend_from_slice(info);
    }

    // pad the info section to the 32-byte alignment, then append the data
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for (_, _, _, data) in tensors {
        buf.extend_from_slice(data);
    }
    buf
}

fn temp_part(name: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!("tezllm_multipart_{name}.gguf"));
    std::fs::write(&p, bytes).expect("write temp part");
    p
}

#[test]
fn split_parts_resolve_to_the_right_bytes() {
    // part 0: tensors A (offset 0) and B (offset 16); part 1: tensor C (offset 0).
    let a = f32_le(&[1.0, 2.0, 3.0, 4.0]);
    let b = f32_le(&[5.0, 6.0, 7.0, 8.0]);
    let c = f32_le(&[9.0, 10.0, 11.0, 12.0]);

    let part0 = build_part("split-test", &[("A", 0, vec![4], a.clone()), ("B", 0, vec![4], b.clone())]);
    let part1 = build_part("split-test", &[("C", 0, vec![4], c.clone())]);

    let p0 = temp_part("p0", &part0);
    let p1 = temp_part("p1", &part1);
    let f = GgufFile::open(&[p0.clone(), p1.clone()]).expect("open split model");

    // metadata merged from the first part
    assert_eq!(f.architecture(), Some("split-test"));
    assert_eq!(f.n_parts(), 2);

    // every tensor is present, on the expected part, with the expected bytes
    let cases = [
        ("A", 0usize, &a[..]),
        ("B", 0, &b[..]),
        ("C", 1, &c[..]),
    ];
    for (name, want_part, want_bytes) in cases {
        let t = f.tensor(name).unwrap_or_else(|| panic!("tensor {name} missing"));
        assert_eq!(t.part, want_part, "{name}: wrong part");
        let got = f.tensor_data(t).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got, want_bytes, "{name}: wrong bytes (offset/data_start mix-up?)");
        // shape: file dims [4] (fastest-first) => logical [4]
        assert_eq!(t.shape, vec![4]);
    }
    assert_eq!(f.tensors.len(), 3);

    std::fs::remove_file(&p0).ok();
    std::fs::remove_file(&p1).ok();
}