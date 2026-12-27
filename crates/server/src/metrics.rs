//! Minimal Prometheus-style metrics for the serving API.
//!
//! All counters are lock-free atomics. The render path takes a snapshot that
//! is consistent *enough*: counters are monotonic, and a gauge read concurrent
//! with an update may be off by one — fine for scraping.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A traffic endpoint worth counting. Ops endpoints (`/health`, `/metrics`,
/// `/v1/models`) are deliberately not traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Chat,
    Completions,
    Embeddings,
}

impl Endpoint {
    /// The endpoint a request path belongs to, if any.
    pub fn from_path(path: &str) -> Option<Self> {
        match path {
            "/v1/chat/completions" => Some(Self::Chat),
            "/v1/completions" => Some(Self::Completions),
            "/v1/embeddings" => Some(Self::Embeddings),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Completions => "completions",
            Self::Embeddings => "embeddings",
        }
    }
}

/// Server-wide counters and gauges, rendered in the Prometheus text
/// exposition format.
#[derive(Debug)]
pub struct Metrics {
    start: Instant,
    chat_requests: AtomicU64,
    completions_requests: AtomicU64,
    embeddings_requests: AtomicU64,
    client_errors: AtomicU64,
    server_errors: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    in_flight: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            chat_requests: AtomicU64::new(0),
            completions_requests: AtomicU64::new(0),
            embeddings_requests: AtomicU64::new(0),
            client_errors: AtomicU64::new(0),
            server_errors: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            in_flight: AtomicU64::new(0),
        }
    }

    /// One request arrived at a traffic endpoint.
    pub fn request(&self, ep: Endpoint) {
        let slot = match ep {
            Endpoint::Chat => &self.chat_requests,
            Endpoint::Completions => &self.completions_requests,
            Endpoint::Embeddings => &self.embeddings_requests,
        };
        slot.fetch_add(1, Ordering::Relaxed);
    }

    /// A 4xx response was served.
    pub fn client_error(&self) {
        self.client_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// A 5xx response was served.
    pub fn server_error(&self) {
        self.server_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Tokens processed by a successful request.
    pub fn tokens(&self, prompt: usize, completion: usize) {
        self.prompt_tokens.fetch_add(prompt as u64, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(completion as u64, Ordering::Relaxed);
    }

    /// Raise the in-flight gauge; the returned guard lowers it on drop (even
    /// on early return or panic).
    pub fn enter(&self) -> InFlight<'_> {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight(&self.in_flight)
    }

    fn req_count(&self, ep: Endpoint) -> u64 {
        match ep {
            Endpoint::Chat => self.chat_requests.load(Ordering::Relaxed),
            Endpoint::Completions => self.completions_requests.load(Ordering::Relaxed),
            Endpoint::Embeddings => self.embeddings_requests.load(Ordering::Relaxed),
        }
    }

    /// Render the Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut s = String::with_capacity(1536);
        let _ = writeln!(s, "# HELP tezllm_uptime_seconds Seconds since server start.");
        let _ = writeln!(s, "# TYPE tezllm_uptime_seconds gauge");
        let _ = writeln!(s, "tezllm_uptime_seconds {:.3}", self.start.elapsed().as_secs_f64());

        let _ = writeln!(s, "# HELP tezllm_requests_total Requests per traffic endpoint.");
        let _ = writeln!(s, "# TYPE tezllm_requests_total counter");
        for ep in [Endpoint::Chat, Endpoint::Completions, Endpoint::Embeddings] {
            let _ = writeln!(s, "tezllm_requests_total{{endpoint=\"{}\"}} {}", ep.label(), self.req_count(ep));
        }

        let _ = writeln!(s, "# HELP tezllm_errors_total Errors by class (client=4xx, server=5xx).");
        let _ = writeln!(s, "# TYPE tezllm_errors_total counter");
        let _ = writeln!(s, "tezllm_errors_total{{kind=\"client\"}} {}", self.client_errors.load(Ordering::Relaxed));
        let _ = writeln!(s, "tezllm_errors_total{{kind=\"server\"}} {}", self.server_errors.load(Ordering::Relaxed));

        let _ = writeln!(s, "# HELP tezllm_prompt_tokens_total Prompt tokens processed.");
        let _ = writeln!(s, "# TYPE tezllm_prompt_tokens_total counter");
        let _ = writeln!(s, "tezllm_prompt_tokens_total {}", self.prompt_tokens.load(Ordering::Relaxed));

        let _ = writeln!(s, "# HELP tezllm_completion_tokens_total Completion tokens generated.");
        let _ = writeln!(s, "# TYPE tezllm_completion_tokens_total counter");
        let _ = writeln!(s, "tezllm_completion_tokens_total {}", self.completion_tokens.load(Ordering::Relaxed));

        let _ = writeln!(s, "# HELP tezllm_in_flight_requests Requests currently in flight.");
        let _ = writeln!(s, "# TYPE tezllm_in_flight_requests gauge");
        let _ = writeln!(s, "tezllm_in_flight_requests {}", self.in_flight.load(Ordering::Relaxed));
        s
    }
}

/// RAII gauge guard for [`Metrics::enter`].
pub struct InFlight<'a>(&'a AtomicU64);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_path_mapping() {
        assert_eq!(Endpoint::from_path("/v1/chat/completions"), Some(Endpoint::Chat));
        assert_eq!(Endpoint::from_path("/v1/completions"), Some(Endpoint::Completions));
        assert_eq!(Endpoint::from_path("/v1/embeddings"), Some(Endpoint::Embeddings));
        // Ops endpoints and junk are not traffic.
        assert_eq!(Endpoint::from_path("/health"), None);
        assert_eq!(Endpoint::from_path("/metrics"), None);
        assert_eq!(Endpoint::from_path("/v1/models"), None);
        assert_eq!(Endpoint::from_path("/"), None);
    }

    #[test]
    fn counters_and_gauges_render() {
        let m = Metrics::new();
        m.request(Endpoint::Chat);
        m.request(Endpoint::Chat);
        m.request(Endpoint::Completions);
        m.request(Endpoint::Embeddings);
        m.client_error();
        m.server_error();
        m.tokens(10, 4);

        // In-flight gauge: two entered, one left.
        let g1 = m.enter();
        let _g2 = m.enter();
        drop(g1);

        let out = m.render();
        assert!(out.contains("tezllm_requests_total{endpoint=\"chat\"} 2"));
        assert!(out.contains("tezllm_requests_total{endpoint=\"completions\"} 1"));
        assert!(out.contains("tezllm_requests_total{endpoint=\"embeddings\"} 1"));
        assert!(out.contains("tezllm_errors_total{kind=\"client\"} 1"));
        assert!(out.contains("tezllm_errors_total{kind=\"server\"} 1"));
        assert!(out.contains("tezllm_prompt_tokens_total 10"));
        assert!(out.contains("tezllm_completion_tokens_total 4"));
        assert!(out.contains("tezllm_in_flight_requests 1"));
        assert!(out.contains("# TYPE tezllm_requests_total counter"));
    }
}