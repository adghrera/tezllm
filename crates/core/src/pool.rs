//! A minimal persistent worker pool for parallelizing per-token CPU work.
//!
//! The hybrid forward pass issues hundreds of short GPU GEMVs per token with
//! host-side logic in between; the largest host-side cost on Qwen4-35B is the
//! SSM gated-delta recurrence (~16 ms/token single-threaded). The recurrence
//! is independent across v-heads, so a persistent pool of worker threads —
//! created once at model load, reused by every layer — turns it into a
//! parallel section. Spawning threads per call would cost more than the work
//! it parallelizes.
//!
//! # Contract (mirrors [`std::thread::scope`])
//!
//! - [`Pool::run`] blocks until every participant has returned from the job;
//!   data the job borrows must not be touched until `run` returns.
//! - Jobs must not panic: a panicking worker would never report completion
//!   and `run` would block forever. (Arithmetic-only jobs are fine.)
//! - The job is `Sync`: it is called concurrently by all participants, so
//!   concurrent access must be to disjoint data (e.g. one v-head per
//!   worker). Use per-job barriers ([`crate::qwen4::forward`]'s SSM job does
//!   this with plain [`std::sync::atomic::AtomicUsize`] counters) when phases
//!   must be ordered.
//!
//! The pool must not be dropped while a [`Pool::run`] is in flight.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Worker count heuristic: 4 background workers measured best on the target
/// APU (Ryzen AI MAX+ 395): the jobs are small (sub-ms) and memory-bound,
/// and more workers add wake churn + power draw that steals from the GPU on
/// this shared-power design. `TEZLLM_POOL_WORKERS` overrides (0 = no
/// background workers; jobs run serially on the caller).
fn default_bg_workers() -> usize {
    if let Ok(v) = std::env::var("TEZLLM_POOL_WORKERS") {
        return v.parse().unwrap_or(0);
    }
    let par = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    par.saturating_sub(1).min(4)
}

/// The job type stored in the pool: `(worker_index, n_participants)`.
/// Worker 0 is the thread that called [`Pool::run`]. The `'a` is the lifetime
/// of data the job's closure borrows (a bare `dyn Fn` would default to
/// `'static`, which borrowed-data closures are not).
type Job<'a> = dyn Fn(usize, usize) + Sync + 'a;

/// Sized wrapper for the job reference. [`AtomicPtr`] can only carry thin
/// pointers and a `&dyn Fn` is fat (data + vtable), so the reference lives
/// inside this sized struct, whose *address* (thin) is what gets stored.
struct JobCell<'a> {
    f: &'a Job<'a>,
}

struct Inner {
    /// Current job sequence number; 0 until the first job runs.
    seq: AtomicUsize,
    /// Pointer to the current job's [`JobCell`]. Published (release)
    /// *before* `seq` is bumped, so a worker that observes the new `seq`
    /// (acquire) also observes the cell pointer. The pointee lives on the
    /// submitting thread's stack until every worker has returned from the
    /// job — guaranteed by `run` blocking on `done`.
    job: AtomicPtr<()>,
    /// Per background worker: last job sequence it completed.
    done: Vec<AtomicUsize>,
    /// Total participants (background workers + the calling thread).
    n_total: usize,
    shutdown: AtomicBool,
    /// Condvar handshake: a worker checks `seq` under this mutex, then
    /// waits; `run` bumps `seq`, then takes and releases the mutex before
    /// notifying — so a wakeup can never be lost.
    wake: Mutex<u8>,
    cv: Condvar,
}

/// A persistent pool of background worker threads. The thread calling
/// [`Pool::run`] participates as worker 0, so a pool with no background
/// workers still runs jobs (serially).
pub struct Pool {
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool with [`default_bg_workers`] background threads.
    pub fn new() -> Self {
        Self::with_bg_workers(default_bg_workers())
    }

    /// A pool with exactly `n_bg` background threads (the calling thread is
    /// always an additional participant).
    pub fn with_bg_workers(n_bg: usize) -> Self {
        let inner = Arc::new(Inner {
            seq: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: (0..n_bg).map(|_| AtomicUsize::new(0)).collect(),
            n_total: n_bg + 1,
            shutdown: AtomicBool::new(false),
            wake: Mutex::new(0),
            cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_bg);
        for i in 0..n_bg {
            let inner2 = Arc::clone(&inner);
            let h = std::thread::Builder::new()
                .name(format!("tezllm-pool-{i}"))
                .spawn(move || worker_main(inner2, i))
                .expect("spawn tezllm pool worker");
            handles.push(h);
        }
        Self { inner, handles }
    }

    /// Number of background worker threads.
    pub fn bg_workers(&self) -> usize {
        self.inner.done.len()
    }

    /// Run `job(worker, n_total)` on every participant and block until all
    /// have returned. The calling thread runs `job(0, n_total)` itself.
    pub fn run<F>(&self, job: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let inner = &self.inner;
        let seq = inner.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let cell = JobCell { f: &job };
        // SAFETY: `cell` — and the `job` it references — live on this stack
        // until every worker returns, which the `done` wait below guarantees;
        // workers only dereference the cell while `seq` names this job.
        inner.job.store(
            &cell as *const JobCell as *mut (),
            Ordering::Release,
        );
        // Wake the background workers (handshake per the `wake` docs).
        {
            let _g = inner.wake.lock().unwrap_or_else(|e| e.into_inner());
        }
        inner.cv.notify_all();

        // The calling thread participates as worker 0 (it already holds the
        // job directly — no cell load needed).
        job(0, inner.n_total);

        // Wait for the background workers to finish this job.
        for d in inner.done.iter() {
            let mut spins = 0u32;
            while d.load(Ordering::Acquire) != seq {
                spins += 1;
                if spins > 100_000 {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        self.inner.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_main(inner: Arc<Inner>, idx: usize) {
    // Idle wait: block on the condvar, but re-check `seq` every `poll`
    // interval. Pure condvar waits pay a deep-C-state wake latency
    // (~100-300µs measured on the target APU) that would dominate a job this
    // small; pure spin-waiting is worse still — sustained CPU spinning steals
    // power from the GPU on this shared-power APU and throttles every GEMV
    // (measured: 15.6 → 6.4 tok/s with a 5ms spin window). Short-interval
    // polling sits between: ~2% duty cycle per worker, latency bounded by the
    // poll interval. `TEZLLM_POOL_POLL_US` overrides.
    let poll = std::env::var("TEZLLM_POOL_POLL_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(std::time::Duration::from_micros)
        .unwrap_or(std::time::Duration::from_micros(200));
    let mut last = 0usize;
    loop {
        // Wait for a job with seq > last.
        let seq = {
            let mut g = inner.wake.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let s = inner.seq.load(Ordering::Acquire);
                if s > last {
                    break s;
                }
                if inner.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let (g2, _to) = inner
                    .cv
                    .wait_timeout(g, poll)
                    .unwrap_or_else(|e| e.into_inner());
                g = g2;
            }
        };
        // Background worker `idx` participates as worker `idx + 1`.
        // SAFETY: `run` keeps the cell (and the job it references) alive
        // until every worker returns.
        let cell: &JobCell =
            unsafe { &*(inner.job.load(Ordering::Acquire) as *const JobCell) };
        (cell.f)(idx + 1, inner.n_total);
        inner.done[idx].store(seq, Ordering::Release);
        last = seq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_runs_job_on_all_workers() {
        let pool = Pool::with_bg_workers(3);
        let n = std::sync::atomic::AtomicUsize::new(0);
        let seen = std::sync::Mutex::new(Vec::new());
        pool.run(|w, total| {
            n.fetch_add(1, Ordering::SeqCst);
            seen.lock().unwrap().push(w);
            assert!(total >= 1);
        });
        assert_eq!(n.load(Ordering::SeqCst), 4); // main + 3 workers
        let mut s = seen.lock().unwrap().clone();
        s.sort();
        assert_eq!(s, vec![0, 1, 2, 3]);
    }

    #[test]
    fn pool_reuses_workers_across_jobs() {
        let pool = Pool::with_bg_workers(2);
        let counter = std::sync::atomic::AtomicUsize::new(0);
        for _ in 0..50 {
            pool.run(|_, _| {
                counter.fetch_add(1, Ordering::SeqCst);
            });
        }
        assert_eq!(counter.load(Ordering::SeqCst), 50 * 3);
    }

    #[test]
    fn pool_zero_workers_runs_serially() {
        let pool = Pool::with_bg_workers(0);
        let hits = std::sync::atomic::AtomicUsize::new(0);
        pool.run(|w, total| {
            assert_eq!(w, 0);
            assert_eq!(total, 1);
            hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn pool_parallel_sum_matches_serial() {
        // 1000 chunks, each worker summing its strided chunks — same split,
        // same per-chunk values, so the total must match a serial sum.
        let pool = Pool::with_bg_workers(7);
        let data: Vec<f32> = (0..1000).map(|i| (i as f32) * 0.5 - 100.0).collect();
        let total = std::sync::atomic::AtomicUsize::new(0);
        let sums = std::sync::Mutex::new(vec![0.0f64; 8]);
        pool.run(|w, n| {
            let mut s = 0.0f64;
            for (i, &v) in data.iter().enumerate() {
                if i % n == w {
                    s += v as f64;
                }
            }
            sums.lock().unwrap()[w] = s;
            total.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 8);
        let par: f64 = sums.lock().unwrap().iter().sum();
        let ser: f64 = data.iter().map(|&v| v as f64).sum();
        assert!((par - ser).abs() < 1e-9);
    }
}