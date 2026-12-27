//! Incremental, UTF-8-safe text decoding for streaming responses.
//!
//! The tokenizer is byte-level: a multi-byte character's bytes can be split
//! across tokens. [`StreamingDecoder`] buffers those bytes and emits only
//! complete UTF-8, so streamed chunks never carry a partial character (or a
//! replacement character for bytes that are merely *incomplete* — those wait
//! for their continuation).

/// Buffers token bytes and emits complete UTF-8 as it becomes available.
#[derive(Debug, Default)]
pub struct StreamingDecoder {
    buf: Vec<u8>,
    /// Bytes of `buf` already emitted or skipped as invalid.
    emitted: usize,
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add the bytes of one more token; returns the newly complete text.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        self.drain()
    }

    /// Flush any trailing bytes (lossily). Call once, after the last token.
    pub fn finish(&mut self) -> String {
        let tail: Vec<u8> = self.buf.drain(self.emitted..).collect();
        self.buf.clear();
        self.emitted = 0;
        String::from_utf8_lossy(&tail).into_owned()
    }

    fn drain(&mut self) -> String {
        let mut out = String::new();
        // Loop: after skipping a definitely-bad sequence there may be more
        // valid text (or further bad sequences) in the same buffer; stop only
        // when the remainder is valid UTF-8 or an incomplete tail.
        loop {
            let slice = &self.buf[self.emitted..];
            match std::str::from_utf8(slice) {
                Ok(s) => {
                    out.push_str(s);
                    self.emitted = self.buf.len();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&slice[..valid]).unwrap_or(""));
                    self.emitted += valid;
                    match e.error_len() {
                        // Definitely-invalid byte(s): emit one replacement
                        // char, matching String::from_utf8_lossy (the
                        // non-streaming path), and skip past the bad sequence.
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.emitted += bad;
                        }
                        // Incomplete sequence: hold the bytes back so their
                        // continuation can arrive in a later push.
                        None => return out,
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_emits_immediately() {
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(b"Hello"), "Hello");
        assert_eq!(d.push(b" world"), " world");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn multibyte_split_across_pushes() {
        // "é" is 0xC3 0xA9 in UTF-8, split across two tokens.
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(&[0xC3]), "", "incomplete byte is held back");
        assert_eq!(d.push(&[0xA9]), "é", "completes on the continuation");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn mixed_ascii_and_split_multibyte() {
        // "café" = 'c' 'a' 'f' 0xC3 0xA9
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(b"caf"), "caf");
        assert_eq!(d.push(&[0xC3]), "");
        assert_eq!(d.push(&[0xA9]), "é");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn invalid_byte_emits_replacement_and_does_not_stall() {
        // 0xFF is never a valid UTF-8 byte: like from_utf8_lossy it becomes a
        // replacement char, and later text still flows.
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(&[0xFF]), "\u{FFFD}", "matches from_utf8_lossy");
        assert_eq!(d.push(b"ok"), "ok");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn invalid_lead_with_bad_continuation() {
        // 0xC2 followed by ASCII 'a' is a definite error (not incomplete).
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(&[0xC2, b'a']), "\u{FFFD}a");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn two_bad_sequences_in_one_push() {
        // Each maximal invalid subsequence becomes exactly one replacement
        // char, same as from_utf8_lossy.
        let bytes = [0xFF, b'x', 0xC2, 0xFF];
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(&bytes), "\u{FFFD}x\u{FFFD}\u{FFFD}");
        assert_eq!(String::from_utf8_lossy(&bytes), "\u{FFFD}x\u{FFFD}\u{FFFD}", "oracle agrees");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn finish_flushes_incomplete_tail_lossily() {
        let mut d = StreamingDecoder::new();
        assert_eq!(d.push(&[0xC3]), "");
        let tail = d.finish();
        assert_eq!(tail, "\u{FFFD}", "a dangling lead byte flushes as replacement");
    }
}

/// Incremental stop-sequence filter for streaming text.
///
/// Holds back the tail that could still become a stop sequence, emits only
/// text that cannot be part of one, and latches [`StopFilter::stopped`] once a
/// stop is seen (after emitting everything before it). With no stop sequences
/// it is a pass-through (emits everything immediately).
#[derive(Debug)]
pub struct StopFilter {
    stops: Vec<String>,
    /// Bytes held back: one less than the longest stop (a proper prefix of any
    /// stop can only be this long).
    hold: usize,
    pending: String,
    stopped: bool,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let hold = stops.iter().map(|s| s.len()).max().unwrap_or(0).saturating_sub(1);
        Self { stops, hold, pending: String::new(), stopped: false }
    }

    /// Whether a stop sequence has been seen.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Add newly decoded text; returns the text that is safe to emit now.
    pub fn push(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.pending.push_str(text);

        // A complete stop sequence? Emit everything before it and latch.
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                let out = self.pending[..pos].to_string();
                self.pending.clear();
                self.stopped = true;
                return out;
            }
        }

        // No complete stop: hold back a tail that could be a partial match.
        // Any stop straddling the boundary must start within that tail (its
        // length is <= hold+1), so emitting the rest can never cut a stop.
        if self.pending.len() <= self.hold {
            return String::new();
        }
        let mut emit_end = self.pending.len() - self.hold;
        while !self.pending.is_char_boundary(emit_end) {
            emit_end -= 1;
        }
        let out = self.pending[..emit_end].to_string();
        self.pending.drain(..emit_end);
        out
    }

    /// Flush any held-back tail. Call once, after the last token, if not
    /// [`StopFilter::stopped`].
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod stop_tests {
    use super::StopFilter;

    #[test]
    fn no_stops_is_pass_through() {
        let mut f = StopFilter::new(vec![]);
        assert_eq!(f.push("hello"), "hello");
        assert_eq!(f.push(" world"), " world");
        assert!(!f.stopped());
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn stop_within_one_chunk() {
        let mut f = StopFilter::new(vec!["END".to_string()]);
        assert_eq!(f.push("abcENDdef"), "abc");
        assert!(f.stopped());
        // Once stopped, nothing more is emitted.
        assert_eq!(f.push("xyz"), "");
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn stop_split_across_chunks() {
        let mut f = StopFilter::new(vec!["END".to_string()]);
        // hold = len("END")-1 = 2, so a short tail is held back.
        assert_eq!(f.push("ab"), "", "tail held while too short to emit");
        assert_eq!(f.push("cE"), "ab", "emits up to the held tail");
        assert_eq!(f.push("ND"), "c", "stop completes; emits text before it");
        assert!(f.stopped());
    }

    #[test]
    fn finish_flushes_held_tail() {
        let mut f = StopFilter::new(vec!["STOP".to_string()]);
        assert_eq!(f.push("hey"), "", "tail held while short");
        assert_eq!(f.push("S"), "h", "emits up to the held tail");
        assert_eq!(f.finish(), "eyS", "held tail flushes at the end");
        assert!(!f.stopped());
    }

    #[test]
    fn stop_at_very_start() {
        let mut f = StopFilter::new(vec!["#".to_string()]);
        assert_eq!(f.push("#comment"), "");
        assert!(f.stopped());
    }
}
