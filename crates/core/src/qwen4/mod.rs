//! Qwen4-35B (`qwen4exp`) support: config ([`crate::qwen4_config`]), host-resident
//! weights ([`weights`]) and a CPU reference forward pass ([`forward`]) validated
//! against llama.cpp oracle dumps.

pub mod engine;
pub mod forward;
pub mod head_screen;
pub mod stats;
pub mod weights;

pub use engine::{Qwen4ChatSession, Qwen4Engine};
pub use forward::{DumpSink, NextnState, Qwen4Forward, Qwen4State};
pub use weights::{HostTensor, Qwen4Weights};