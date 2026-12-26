//! Canonical `rsc-board/1` JSON codec, strict wire-frame validation, domain-separated chain
//! hashing, and immutable no-clobber CAS object store.
//!
//! Security & durability invariants:
//! - Duplicate JSON object keys are rejected BEFORE parsing into any map (`parse_strict_json`).
//! - Canonical WAL JSON recursively sorts keys, uses `serde_json` string escaping, allows only
//!   unsigned `u64` numbers, and NEVER sends raw untrusted message bodies through JSON.
//! - `decode_canonical_call` reads the `Call` records that make up nearly all of a WAL without a JSON
//!   tree. It can only say yes, and only to the exact bytes the writer makes; every other line goes
//!   to the strict decoder, which alone rejects.
//! - Wire frames enforce exact closed schemas (`v=1`, `op` in `read|get|post`, never accepts `from`),
//!   1 KiB header ceiling, 64 KiB body ceiling, and 128 KiB total reply ceiling BEFORE allocation.
//! - CAS object installs use `O_CREAT|O_EXCL|O_NOFOLLOW` temp -> `sync_all` -> no-clobber
//!   `hard_link` -> `fsync_dir`, failing closed if an existing object has mismatched bytes.

use crate::{
    hash::{decode_hex_32, encode_hex, sha256, sha256_length_prefixed, Sha256},
    io::{create_new_nofollow, fsync_dir, invalid_data_error, open_regular_nofollow},
};
use rules::board::{
    BoardError, BoardMode, ChannelSpec, CloseReason, MemberSpec, Publication,
    MAX_AGENTS_PER_MEMBER, MAX_BOARD_CHANNELS, MAX_BOARD_MEMBERS, MAX_BOARD_REQUESTS_PER_MEMBER,
    MAX_BODY_BYTES, MAX_CALLS_PER_MEMBER, MAX_FRESH_POSTS_PER_MEMBER,
};
use serde_json::{Map, Number, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs,
    io::{self, Read, Write},
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub const BOARD_SCHEMA: &str = "rsc-board/1";
pub const BOARD_GENESIS_PREV_HASH: [u8; 32] = [0u8; 32];
pub const MAX_BOARD_HEADER_BYTES: usize = 1024;
pub const MAX_BOARD_REPLY_BYTES: u64 = 131_072;
pub const MAX_BOARD_WAL_RECORD_BYTES: usize = 320 * 1024;
pub const MAX_BOARD_WAL_BYTES: u64 = 128 * 1024 * 1024;
pub const READ_WAL_POOL_BYTES: u64 = 96 * 1024 * 1024;
pub const MAX_REPLAY_SOURCE_PUBS: usize = 512;
pub const MAX_ALLOWLIST_PER_CHANNEL: usize = 64;
pub const MAX_TOTAL_ALLOWLIST: usize = 256;
const MAX_JSON_DEPTH: usize = 32;
const MAX_JSON_STRING_BYTES: usize = 300 * 1024;
const MAX_JSON_ARRAY_LEN: usize = 1024;
const MAX_JSON_OBJECT_FIELDS: usize = 64;

static OBJ_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Strict board member/channel identifier syntax: `[a-z][a-z0-9_]{0,31}`.
pub fn is_valid_board_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 32
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
}

pub fn digest_to_halves(h: &[u8; 32]) -> (u128, u128) {
    (
        u128::from_be_bytes(h[..16].try_into().unwrap()),
        u128::from_be_bytes(h[16..].try_into().unwrap()),
    )
}

pub fn halves_to_digest(halves: (u128, u128)) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..16].copy_from_slice(&halves.0.to_be_bytes());
    out[16..].copy_from_slice(&halves.1.to_be_bytes());
    out
}

pub fn decode_hex_bytes_bounded(s: &str, max_bytes: usize) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || s.len() / 2 > max_bytes {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = nibble(bytes[i])?;
        let lo = nibble(bytes[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

pub fn decode_hex_bytes(s: &str) -> Option<Vec<u8>> {
    decode_hex_bytes_bounded(s, MAX_BOARD_REPLY_BYTES as usize)
}

/// Deterministic 53-bit post idempotency key derived from `(channel, body)`:
/// low 53 bits of `sha256(channel || 0x00 || body)`. Fits exactly in JSON double precision.
pub fn derived_post_key(channel: &str, body: &[u8]) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(channel.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(body);
    let digest = hasher.finalize();
    let raw = u64::from_le_bytes(digest[..8].try_into().unwrap());
    raw & ((1u64 << 53) - 1)
}

fn nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

/// Domain-separated SHA-256 chain hash for `rsc-board/1` WAL records:
/// `sha256_length_prefixed(["rsc-board/1", u64LE(seq), prev_raw, canonical(ev)])`.
pub fn board_record_hash(seq: u64, prev: &[u8; 32], canonical_ev: &str) -> [u8; 32] {
    sha256_length_prefixed(&[
        BOARD_SCHEMA.as_bytes(),
        &seq.to_le_bytes(),
        prev,
        canonical_ev.as_bytes(),
    ])
}

// ============================================================================
// Strict JSON parser (rejects duplicate keys, floats, signed numbers, trailing)
// ============================================================================

struct StrictJsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> StrictJsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self, depth: usize) -> io::Result<Value> {
        if depth > MAX_JSON_DEPTH {
            return Err(invalid_data_error("JSON nesting exceeds maximum depth"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", Value::Null),
            Some(b'0'..=b'9') => self.parse_u64().map(|n| Value::Number(Number::from(n))),
            Some(b'-') => Err(invalid_data_error("negative numbers are forbidden in board JSON")),
            _ => Err(invalid_data_error("unexpected token in JSON")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Value) -> io::Result<Value> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(invalid_data_error("invalid JSON literal"))
        }
    }

    fn parse_u64(&mut self) -> io::Result<u64> {
        let start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(invalid_data_error("leading zero in JSON integer"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(invalid_data_error("expected unsigned integer")),
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(invalid_data_error("floating-point numbers are forbidden in board JSON"));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| invalid_data_error("invalid integer UTF-8"))?;
        s.parse::<u64>()
            .map_err(|_| invalid_data_error("integer overflows u64"))
    }

    fn parse_hex4(&mut self) -> io::Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(invalid_data_error("truncated \\uXXXX escape"));
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(invalid_data_error("invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> io::Result<String> {
        if self.bump() != Some(b'"') {
            return Err(invalid_data_error("expected '\"'"));
        }
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if self.pos > chunk_start {
                    let seg = &self.src[chunk_start..self.pos];
                    if out.len().saturating_add(seg.len()) > MAX_JSON_STRING_BYTES {
                        return Err(invalid_data_error("JSON string exceeds size ceiling"));
                    }
                    out.push_str(seg);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(invalid_data_error("unescaped control character in JSON string"));
            }
            if b == b'\\' {
                if self.pos > chunk_start {
                    let seg = &self.src[chunk_start..self.pos];
                    if out.len().saturating_add(seg.len()) > MAX_JSON_STRING_BYTES {
                        return Err(invalid_data_error("JSON string exceeds size ceiling"));
                    }
                    out.push_str(seg);
                }
                self.pos += 1;
                let ch = match self.bump() {
                    Some(b'"') => '"',
                    Some(b'\\') => '\\',
                    Some(b'/') => '/',
                    Some(b'b') => '\u{0008}',
                    Some(b'f') => '\u{000c}',
                    Some(b'n') => '\n',
                    Some(b'r') => '\r',
                    Some(b't') => '\t',
                    Some(b'u') => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(invalid_data_error("unpaired high surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(invalid_data_error("invalid low surrogate"));
                            }
                            let cp = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            char::from_u32(cp)
                                .ok_or_else(|| invalid_data_error("invalid Unicode codepoint"))?
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(invalid_data_error("unpaired low surrogate"));
                        } else {
                            char::from_u32(code as u32)
                                .ok_or_else(|| invalid_data_error("invalid Unicode scalar"))?
                        }
                    }
                    _ => return Err(invalid_data_error("invalid JSON escape sequence")),
                };
                if out.len().saturating_add(ch.len_utf8()) > MAX_JSON_STRING_BYTES {
                    return Err(invalid_data_error("JSON string exceeds size ceiling"));
                }
                out.push(ch);
                chunk_start = self.pos;
            } else {
                // `self.src` is already valid UTF-8; multi-byte sequences have high bit set
                // (>= 0x80) and cannot collide with ASCII `"`, `\`, or `< 0x20`.
                self.pos += 1;
            }
        }
        Err(invalid_data_error("unterminated JSON string"))
    }

    fn parse_array(&mut self, depth: usize) -> io::Result<Value> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            if items.len() >= MAX_JSON_ARRAY_LEN {
                return Err(invalid_data_error("JSON array exceeds maximum element bound"));
            }
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Ok(Value::Array(items)),
                _ => return Err(invalid_data_error("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> io::Result<Value> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = Map::new();
        let mut seen = BTreeSet::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            if seen.len() >= MAX_JSON_OBJECT_FIELDS {
                return Err(invalid_data_error("JSON object exceeds maximum field bound"));
            }
            self.skip_ws();
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(invalid_data_error(format!(
                    "duplicate key '{key}' in JSON object"
                )));
            }
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(invalid_data_error("expected ':' after JSON object key"));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(Value::Object(map)),
                _ => return Err(invalid_data_error("expected ',' or '}' in JSON object")),
            }
        }
    }
}

/// Parses strict UTF-8 JSON, rejecting duplicate keys at any nesting level, negative/float numbers,
/// excessive nesting, and trailing bytes.
pub fn parse_strict_json(input: &str) -> io::Result<Value> {
    let mut parser = StrictJsonParser::new(input);
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(invalid_data_error("trailing bytes after JSON value"));
    }
    Ok(val)
}

fn write_canonical_json(v: &Value, out: &mut String, depth: usize) -> io::Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(invalid_data_error("canonical JSON nesting exceeds maximum depth"));
    }
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            let u = n.as_u64().ok_or_else(|| {
                invalid_data_error("canonical board JSON permits only unsigned u64 numbers")
            })?;
            out.push_str(&u.to_string());
        }
        Value::String(s) => {
            push_json_string(out, s)?;
        }
        Value::Array(items) => {
            if items.len() > MAX_JSON_ARRAY_LEN {
                return Err(invalid_data_error(
                    "wal_envelope: canonical JSON array exceeds maximum element bound",
                ));
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out, depth + 1)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.len() > MAX_JSON_OBJECT_FIELDS {
                return Err(invalid_data_error(
                    "wal_envelope: canonical JSON object exceeds maximum field bound",
                ));
            }
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (i, (k, val)) in sorted.into_iter().enumerate() {
                if k.len() > MAX_JSON_STRING_BYTES {
                    return Err(invalid_data_error(
                        "wal_envelope: canonical JSON key exceeds size ceiling",
                    ));
                }
                if i > 0 {
                    out.push(',');
                }
                let escaped_k = serde_json::to_string(k)
                    .map_err(|e| invalid_data_error(format!("key escape failed: {e}")))?;
                out.push_str(&escaped_k);
                out.push(':');
                write_canonical_json(val, out, depth + 1)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Appends `s` as a canonical JSON string. Names, digests and hex need no escapes and are copied.
fn push_json_string(out: &mut String, s: &str) -> io::Result<()> {
    if s.len() > MAX_JSON_STRING_BYTES {
        return Err(invalid_data_error(
            "wal_envelope: canonical JSON string exceeds size ceiling",
        ));
    }
    if s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        out.push('"');
        out.push_str(s);
        out.push('"');
    } else {
        let escaped = serde_json::to_string(s)
            .map_err(|e| invalid_data_error(format!("string escape failed: {e}")))?;
        out.push_str(&escaped);
    }
    Ok(())
}

/// Serializes `Value` to canonical compact UTF-8 JSON (recursively sorted keys, `serde_json`
/// escaping, unsigned `u64` numbers only).
pub fn to_canonical_json(v: &Value) -> io::Result<String> {
    let mut out = String::new();
    write_canonical_json(v, &mut out, 0)?;
    Ok(out)
}

// ============================================================================
// Public ABI wire framing (`v=1`, `read` / `get` / `post`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardErrorCode {
    Invalid,
    Unavailable,
    PostDenied,
    Conflict,
    TooLarge,
    Exhausted,
}

impl BoardErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            BoardErrorCode::Invalid => "invalid",
            BoardErrorCode::Unavailable => "unavailable",
            BoardErrorCode::PostDenied => "post_denied",
            BoardErrorCode::Conflict => "conflict",
            BoardErrorCode::TooLarge => "too_large",
            BoardErrorCode::Exhausted => "exhausted",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "invalid" => Some(BoardErrorCode::Invalid),
            "unavailable" => Some(BoardErrorCode::Unavailable),
            "post_denied" => Some(BoardErrorCode::PostDenied),
            "conflict" => Some(BoardErrorCode::Conflict),
            "too_large" => Some(BoardErrorCode::TooLarge),
            "exhausted" => Some(BoardErrorCode::Exhausted),
            _ => None,
        }
    }
}

impl From<BoardError> for BoardErrorCode {
    fn from(e: BoardError) -> Self {
        match e {
            BoardError::Invalid => BoardErrorCode::Invalid,
            BoardError::Unavailable => BoardErrorCode::Unavailable,
            BoardError::PostDenied => BoardErrorCode::PostDenied,
            BoardError::Conflict => BoardErrorCode::Conflict,
            BoardError::TooLarge => BoardErrorCode::TooLarge,
            BoardError::Exhausted => BoardErrorCode::Exhausted,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardWireRequest {
    Read {
        after: u64,
    },
    Get {
        i: u64,
    },
    Post {
        channel: String,
        key: u64,
        turn: u64,
        bytes: u64,
    },
}

impl BoardWireRequest {
    pub fn expected_body_bytes(&self) -> u64 {
        match self {
            BoardWireRequest::Read { .. } | BoardWireRequest::Get { .. } => 0,
            BoardWireRequest::Post { bytes, .. } => *bytes,
        }
    }

    /// Encodes this request header as a canonical JSON line ending in `\n`.
    pub fn encode_header_line(&self) -> io::Result<Vec<u8>> {
        let v = match self {
            BoardWireRequest::Read { after } => {
                serde_json::json!({"v": 1u64, "op": "read", "bytes": 0u64, "after": after})
            }
            BoardWireRequest::Get { i } => {
                serde_json::json!({"v": 1u64, "op": "get", "bytes": 0u64, "i": i})
            }
            BoardWireRequest::Post { channel, key, turn, bytes } => {
                serde_json::json!({
                    "v": 1u64,
                    "op": "post",
                    "bytes": bytes,
                    "channel": channel,
                    "key": key,
                    "turn": turn,
                })
            }
        };
        let mut line = to_canonical_json(&v)?;
        line.push('\n');
        if line.len() > MAX_BOARD_HEADER_BYTES {
            return Err(invalid_data_error("wire request header exceeds 1 KiB"));
        }
        Ok(line.into_bytes())
    }
}

/// Validates a wire request header line (INCLUDING its trailing `\n`).
/// Strictly enforces 1 KiB ceiling, `v == 1`, closed per-op fields (never `from`), and body bounds.
pub fn parse_wire_request_header(header_with_lf: &[u8]) -> Result<BoardWireRequest, BoardErrorCode> {
    if header_with_lf.is_empty()
        || header_with_lf.len() > MAX_BOARD_HEADER_BYTES
        || !header_with_lf.ends_with(b"\n")
    {
        return Err(BoardErrorCode::Invalid);
    }
    let body = &header_with_lf[..header_with_lf.len() - 1];
    if body.contains(&b'\n') || body.contains(&b'\r') {
        return Err(BoardErrorCode::Invalid);
    }
    let s = std::str::from_utf8(body).map_err(|_| BoardErrorCode::Invalid)?;
    let val = parse_strict_json(s).map_err(|_| BoardErrorCode::Invalid)?;
    let obj = val.as_object().ok_or(BoardErrorCode::Invalid)?;

    if obj.get("v").and_then(Value::as_u64) != Some(1) {
        return Err(BoardErrorCode::Invalid);
    }
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or(BoardErrorCode::Invalid)?;
    let bytes = obj
        .get("bytes")
        .and_then(Value::as_u64)
        .ok_or(BoardErrorCode::Invalid)?;

    match op {
        "read" => {
            if obj.len() != 4 || bytes != 0 {
                return Err(BoardErrorCode::Invalid);
            }
            let after = obj
                .get("after")
                .and_then(Value::as_u64)
                .ok_or(BoardErrorCode::Invalid)?;
            Ok(BoardWireRequest::Read { after })
        }
        "get" => {
            if obj.len() != 4 || bytes != 0 {
                return Err(BoardErrorCode::Invalid);
            }
            let i = obj
                .get("i")
                .and_then(Value::as_u64)
                .ok_or(BoardErrorCode::Invalid)?;
            Ok(BoardWireRequest::Get { i })
        }
        "post" => {
            if obj.len() != 6 {
                return Err(BoardErrorCode::Invalid);
            }
            let channel = obj
                .get("channel")
                .and_then(Value::as_str)
                .filter(|c| is_valid_board_name(c))
                .ok_or(BoardErrorCode::Invalid)?
                .to_owned();
            let key = obj
                .get("key")
                .and_then(Value::as_u64)
                .ok_or(BoardErrorCode::Invalid)?;
            let turn = obj
                .get("turn")
                .and_then(Value::as_u64)
                .ok_or(BoardErrorCode::Invalid)?;
            if bytes == 0 {
                return Err(BoardErrorCode::Invalid);
            }
            if bytes > MAX_BODY_BYTES {
                return Err(BoardErrorCode::TooLarge);
            }
            Ok(BoardWireRequest::Post {
                channel,
                key,
                turn,
                bytes,
            })
        }
        _ => Err(BoardErrorCode::Invalid),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadEntryJson<'a> {
    pub i: u64,
    pub from: &'a str,
    pub channel: &'a str,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// A reply frame. A `Get` body is named by its length only: the bytes go to the wire as they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardWireReply<'a> {
    Read {
        turn: u64,
        write: Vec<&'a str>,
        entries: Vec<ReadEntryJson<'a>>,
    },
    Get {
        body_bytes: u64,
    },
    Post {
        key: u64,
    },
    Error(BoardErrorCode),
}

impl BoardWireReply<'_> {
    /// Encodes the reply header line (with its `\n`), checking `MAX_BOARD_REPLY_BYTES` for header
    /// and body together.
    pub fn encode_header(&self) -> io::Result<Vec<u8>> {
        let (mut line, body_bytes) = match self {
            BoardWireReply::Read { turn, write, entries } => {
                (encode_read_header(*turn, write, entries)?, 0)
            }
            BoardWireReply::Get { body_bytes } => (
                to_canonical_json(&serde_json::json!({"ok": true, "bytes": body_bytes}))?,
                *body_bytes,
            ),
            BoardWireReply::Post { key } => (
                to_canonical_json(&serde_json::json!({"ok": true, "bytes": 0u64, "key": key}))?,
                0,
            ),
            BoardWireReply::Error(code) => (
                to_canonical_json(
                    &serde_json::json!({"ok": false, "bytes": 0u64, "error": code.as_str()}),
                )?,
                0,
            ),
        };
        line.push('\n');
        if (line.len() as u64).saturating_add(body_bytes) > MAX_BOARD_REPLY_BYTES {
            return Err(invalid_data_error("wire reply exceeds 128 KiB limit"));
        }
        Ok(line.into_bytes())
    }
}

/// Writes `{"bytes":0,"entries":[..],"ok":true,"turn":..,"write":[..]}` directly in canonical form.
/// Replaying a board derives every recorded `read` reply again, so this must not build a tree.
fn encode_read_header(turn: u64, write: &[&str], entries: &[ReadEntryJson]) -> io::Result<String> {
    if write.len() > MAX_JSON_ARRAY_LEN || entries.len() > MAX_JSON_ARRAY_LEN {
        return Err(invalid_data_error(
            "wal_envelope: canonical JSON array exceeds maximum element bound",
        ));
    }
    let mut out = String::with_capacity(128 + entries.len() * 200);
    out.push_str(r#"{"bytes":0,"entries":["#);
    for (k, e) in entries.iter().enumerate() {
        out.push_str(if k == 0 { r#"{"bytes":"# } else { r#",{"bytes":"# });
        push_u64(&mut out, e.bytes);
        out.push_str(r#","channel":"#);
        push_json_string(&mut out, e.channel)?;
        out.push_str(r#","from":"#);
        push_json_string(&mut out, e.from)?;
        out.push_str(r#","i":"#);
        push_u64(&mut out, e.i);
        out.push_str(r#","sha256":""#);
        out.push_str(&encode_hex(&e.sha256));
        out.push_str(r#""}"#);
    }
    out.push_str(r#"],"ok":true,"turn":"#);
    push_u64(&mut out, turn);
    out.push_str(r#","write":["#);
    for (k, name) in write.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        push_json_string(&mut out, name)?;
    }
    out.push_str("]}");
    Ok(out)
}

fn push_u64(out: &mut String, n: u64) {
    write!(out, "{n}").expect("writing to a String cannot fail");
}

// ============================================================================
// Content-addressed immutable ObjectStore (`objects/<sha256>`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobRef {
    pub sha256: [u8; 32],
    pub bytes: u64,
}

impl BlobRef {
    pub fn to_value(&self) -> Value {
        serde_json::json!({
            "sha256": encode_hex(&self.sha256),
            "bytes": self.bytes,
        })
    }

    pub fn from_value(v: &Value) -> io::Result<Self> {
        let o = v
            .as_object()
            .ok_or_else(|| invalid_data_error("blob ref must be an object"))?;
        if o.len() != 2 {
            return Err(invalid_data_error("blob ref must have exact fields sha256, bytes"));
        }
        let hex = o
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error("blob ref missing sha256"))?;
        let sha256 =
            decode_hex_32(hex).ok_or_else(|| invalid_data_error("blob ref invalid sha256 hex"))?;
        let bytes = o
            .get("bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid_data_error("blob ref missing bytes"))?;
        if bytes == 0 || bytes > MAX_BOARD_REPLY_BYTES {
            return Err(invalid_data_error("blob ref bytes out of range (1..=131072)"));
        }
        Ok(Self { sha256, bytes })
    }
}

/// Content-addressed storage port for immutable board payload blobs.
pub trait ObjectStore {
    fn put(&mut self, bytes: &[u8]) -> io::Result<[u8; 32]>;
    fn get(&self, hash: &[u8; 32], expected_len: u64) -> io::Result<Vec<u8>>;
    fn verify(&self, hash: &[u8; 32], expected_len: u64) -> io::Result<()> {
        let _ = self.get(hash, expected_len)?;
        Ok(())
    }
}

/// Production filesystem CAS store under `<board_dir>/objects/<64-hex>`.
/// Temp (`0600`, `O_CREAT|O_EXCL|O_NOFOLLOW`) -> `sync_all` -> no-clobber `hard_link` -> `fsync_dir`.
/// Tracks `dir_dirty` so a prior failed `fsync_dir` after a hard-link is re-established before
/// any subsequent `put` can treat the existing object as durable.
pub struct FileObjectStore {
    dir: PathBuf,
    dir_dirty: bool,
}

impl FileObjectStore {
    pub fn open_or_create(objects_dir: &Path) -> io::Result<Self> {
        if !objects_dir.exists() {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(objects_dir)?;
            let parent = objects_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fsync_dir(parent)?;
        } else {
            let meta = fs::symlink_metadata(objects_dir)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(invalid_data_error("objects path is not a real directory"));
            }
        }
        fsync_dir(objects_dir)?;
        Ok(Self {
            dir: objects_dir.to_path_buf(),
            dir_dirty: false,
        })
    }

    /// Opens an EXISTING `objects/` directory for writing without ever creating it, and fsyncs
    /// it. Used on reopen so trust checks and opens never mutate missing directories.
    pub fn open_existing(objects_dir: &Path) -> io::Result<Self> {
        let meta = fs::symlink_metadata(objects_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(invalid_data_error("objects path is not a real directory"));
        }
        fsync_dir(objects_dir)?;
        Ok(Self {
            dir: objects_dir.to_path_buf(),
            dir_dirty: false,
        })
    }

    pub fn open_readonly(objects_dir: &Path) -> io::Result<Self> {
        let meta = fs::symlink_metadata(objects_dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(invalid_data_error("objects path is not a real directory"));
        }
        Ok(Self {
            dir: objects_dir.to_path_buf(),
            dir_dirty: false,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn verify_existing(&self, target: &Path, expected_hash: &[u8; 32], expected_bytes: &[u8]) -> io::Result<()> {
        let f = open_regular_nofollow(target)?;
        let mut existing = Vec::new();
        f.take(MAX_BOARD_REPLY_BYTES.saturating_add(1))
            .read_to_end(&mut existing)?;
        let actual_hash = sha256(&existing);
        if actual_hash != *expected_hash || existing != expected_bytes {
            return Err(invalid_data_error(format!(
                "corrupt existing CAS object {}",
                target.display()
            )));
        }
        Ok(())
    }
}

impl ObjectStore for FileObjectStore {
    fn put(&mut self, bytes: &[u8]) -> io::Result<[u8; 32]> {
        if bytes.is_empty() || bytes.len() as u64 > MAX_BOARD_REPLY_BYTES {
            return Err(invalid_data_error(
                "CAS object size out of range (1..=131072)",
            ));
        }
        let hash = sha256(bytes);
        let hex = encode_hex(&hash);
        let target = self.dir.join(&hex);
        if target.symlink_metadata().is_ok() {
            self.verify_existing(&target, &hash, bytes)?;
            if self.dir_dirty {
                fsync_dir(&self.dir)?;
                self.dir_dirty = false;
            }
            return Ok(hash);
        }

        let seq = OBJ_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!(".tmp.{hex}.{}.{seq}", std::process::id()));
        // Only remove `tmp` if `create_new_nofollow` actually created it.
        let mut f = create_new_nofollow(&tmp, 0o600)?;
        let write_res = f.write_all(bytes).and_then(|()| f.sync_all());
        drop(f);
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }

        let link_res = fs::hard_link(&tmp, &target);
        let _ = fs::remove_file(&tmp);
        match link_res {
            Ok(()) => {
                if let Err(err) = fsync_dir(&self.dir) {
                    self.dir_dirty = true;
                    return Err(err);
                }
                self.dir_dirty = false;
                Ok(hash)
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                self.verify_existing(&target, &hash, bytes)?;
                if self.dir_dirty {
                    fsync_dir(&self.dir)?;
                    self.dir_dirty = false;
                }
                Ok(hash)
            }
            Err(e) => Err(e),
        }
    }

    fn get(&self, hash: &[u8; 32], expected_len: u64) -> io::Result<Vec<u8>> {
        if expected_len == 0 || expected_len > MAX_BOARD_REPLY_BYTES {
            return Err(invalid_data_error(
                "requested CAS object size out of range (1..=131072)",
            ));
        }
        let hex = encode_hex(hash);
        let path = self.dir.join(&hex);
        let f = open_regular_nofollow(&path)?;
        let mut buf = Vec::with_capacity((expected_len as usize).min(1 << 16));
        f.take(expected_len.saturating_add(1)).read_to_end(&mut buf)?;
        if buf.len() as u64 != expected_len {
            return Err(invalid_data_error(format!(
                "CAS object {hex} length mismatch: expected {expected_len}, got {}",
                buf.len()
            )));
        }
        let actual = sha256(&buf);
        if actual != *hash {
            return Err(invalid_data_error(format!(
                "CAS object {hex} digest mismatch"
            )));
        }
        Ok(buf)
    }
}

// ============================================================================
// Durable ABI event structures (`Open`, `Grant`, `Issue`, `Call`, `Finish`, `Close`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrustDomain {
    KvmComputer,
    LocalCooperative,
}

impl TrustDomain {
    pub fn as_str(self) -> &'static str {
        match self {
            TrustDomain::KvmComputer => "kvm-computer",
            TrustDomain::LocalCooperative => "local-cooperative",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "kvm-computer" => Some(TrustDomain::KvmComputer),
            "local-cooperative" => Some(TrustDomain::LocalCooperative),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelConfig {
    pub name: String,
    pub from: String,
    pub to: Vec<String>,
    pub wake: Vec<String>,
    pub allow: Option<Vec<[u8; 32]>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentSlotConfig {
    pub name: String,
    pub max_requests: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberConfig {
    pub name: String,
    pub agents: Vec<AgentSlotConfig>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardLimits {
    pub max_posts_per_member: u64,
    pub max_calls_per_member: u64,
    pub max_body_bytes: u64,
}

impl BoardLimits {
    /// v1 has shared limits, not per-agent overrides. One opening plus one
    /// refresh per possible VM post. A Read includes <=64 writable names of
    /// <=32 bytes and <=256 bytes per new entry (hex doubles both). Even with
    /// one entry per Read, 16 KiB covers both Call envelopes and Get: bodies
    /// are CAS references. No calls are charged for looking up prior receipts.
    pub fn human_slot(&self, peers: usize) -> io::Result<AgentSlotConfig> {
        if !(1..MAX_BOARD_MEMBERS).contains(&peers)
            || self.max_posts_per_member > MAX_FRESH_POSTS_PER_MEMBER
        {
            return Err(invalid_data_error("invalid human board bounds"));
        }
        let inbound = peers as u64 * self.max_posts_per_member;
        if 1 + inbound > MAX_BOARD_REQUESTS_PER_MEMBER
            || 2 * inbound + self.max_posts_per_member > self.max_calls_per_member
            || inbound * 16384 > READ_WAL_POOL_BYTES / (peers as u64 + 1)
        {
            return Err(invalid_data_error("human board exceeds grant, call or WAL budget"));
        }
        Ok(AgentSlotConfig { name: "human".into(), max_requests: 1 + inbound })
    }
}

impl Default for BoardLimits {
    fn default() -> Self {
        Self {
            max_posts_per_member: MAX_FRESH_POSTS_PER_MEMBER,
            max_calls_per_member: MAX_CALLS_PER_MEMBER,
            max_body_bytes: MAX_BODY_BYTES,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplaySourcePub {
    pub wal_pos: u64,
    pub from: String,
    pub channel: String,
    pub body: BlobRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayOpenConfig {
    pub root: [u8; 32],
    pub reader: String,
    pub cuts: Vec<u64>,
    pub source_pubs: Vec<ReplaySourcePub>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardOpenConfig {
    pub mode: BoardMode,
    pub channels: Vec<ChannelConfig>,
    pub members: Vec<MemberConfig>,
    pub limits: BoardLimits,
    pub replay: Option<ReplayOpenConfig>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BoardBindings {
    pub group: Option<[u8; 32]>,
    pub runs: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameRecord {
    pub header_hex: String,
    pub body: Option<BlobRef>,
}

impl FrameRecord {
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("header_hex".to_owned(), Value::String(self.header_hex.clone()));
        if let Some(b) = &self.body {
            map.insert("body".to_owned(), b.to_value());
        }
        Value::Object(map)
    }

    pub fn from_value_bounded(v: &Value, max_header_bytes: usize) -> io::Result<Self> {
        let o = v
            .as_object()
            .ok_or_else(|| invalid_data_error("frame record must be an object"))?;
        let expected_len = if o.contains_key("body") { 2 } else { 1 };
        if o.len() != expected_len {
            return Err(invalid_data_error("frame record has unexpected fields"));
        }
        let header_hex_str = o
            .get("header_hex")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error("frame record missing header_hex"))?;
        if decode_hex_bytes_bounded(header_hex_str, max_header_bytes).is_none() {
            return Err(invalid_data_error(
                "frame record header_hex is malformed or exceeds bound",
            ));
        }
        let header_hex = header_hex_str.to_owned();
        let body = match o.get("body") {
            None => None,
            Some(bv) => Some(BlobRef::from_value(bv)?),
        };
        Ok(Self { header_hex, body })
    }

    pub fn from_value(v: &Value) -> io::Result<Self> {
        Self::from_value_bounded(v, MAX_BOARD_REPLY_BYTES as usize)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallResultRecord {
    Fresh { channel: String, key: u64 },
    Retry { channel: String, key: u64 },
    Read { after: u64, count: u64 },
    Get { local_index: u64 },
    Refused { error: BoardErrorCode },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentExitStatus {
    Ok,
    Failed,
    Unknown,
    NotIssued,
}

impl AgentExitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            AgentExitStatus::Ok => "ok",
            AgentExitStatus::Failed => "failed",
            AgentExitStatus::Unknown => "unknown",
            AgentExitStatus::NotIssued => "not_issued",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ok" => Some(AgentExitStatus::Ok),
            "failed" => Some(AgentExitStatus::Failed),
            "unknown" => Some(AgentExitStatus::Unknown),
            "not_issued" => Some(AgentExitStatus::NotIssued),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentExitObs {
    pub agent: String,
    pub status: AgentExitStatus,
    pub evidence: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardWalEvent {
    Open {
        trust: TrustDomain,
        attempt: u64,
        config: BoardOpenConfig,
        bindings: BoardBindings,
    },
    Grant {
        members: Vec<(String, u64)>,
        cut: u64,
    },
    Issue {
        member: String,
        n: u64,
        agent: String,
    },
    Call {
        member: String,
        n: u64,
        request: FrameRecord,
        reply: Option<FrameRecord>,
        result: CallResultRecord,
    },
    Finish {
        member: String,
        n: u64,
        exits: Vec<AgentExitObs>,
    },
    Close {
        reason: CloseReason,
    },
}

fn mode_to_str(m: BoardMode) -> &'static str {
    match m {
        BoardMode::KvmLive => "live",
        BoardMode::KvmReplay => "replay",
        BoardMode::LocalCooperative => "local",
    }
}

fn mode_from_str(s: &str) -> Option<BoardMode> {
    match s {
        "live" => Some(BoardMode::KvmLive),
        "replay" => Some(BoardMode::KvmReplay),
        "local" => Some(BoardMode::LocalCooperative),
        _ => None,
    }
}

fn close_reason_to_str(r: CloseReason) -> &'static str {
    match r {
        CloseReason::Normal => "normal",
        CloseReason::Failure => "failure",
        CloseReason::Cancelled => "cancelled",
    }
}

fn close_reason_from_str(s: &str) -> Option<CloseReason> {
    match s {
        "normal" => Some(CloseReason::Normal),
        "failure" => Some(CloseReason::Failure),
        "cancelled" => Some(CloseReason::Cancelled),
        _ => None,
    }
}

/// Compiles a validated `BoardOpenConfig` into the flat integer representation required by
/// `rules::board::BoardCore`, along with deterministic name-to-index lookup tables.
pub struct CompiledBoardSpec {
    pub member_names: Vec<String>,
    pub member_to_idx: BTreeMap<String, usize>,
    pub member_agents: Vec<Vec<String>>,
    pub channel_names: Vec<String>,
    pub channel_to_idx: BTreeMap<String, usize>,
    pub channels: Vec<ChannelSpec>,
    pub members: Vec<MemberSpec>,
    pub agent_max_requests: Vec<u64>,
    pub allowlist: Vec<(u128, u128)>,
    pub replay_cuts: Vec<u64>,
    pub replay_pubs: Vec<Publication>,
    pub replay_pub_meta: Vec<ReplaySourcePub>,
}

impl BoardOpenConfig {
    /// Validates and compiles this configuration into flat `rules::board` specs.
    pub fn compile(&self, trust: TrustDomain) -> io::Result<CompiledBoardSpec> {
        match (trust, self.mode) {
            (TrustDomain::KvmComputer, BoardMode::KvmLive | BoardMode::KvmReplay) => {}
            (TrustDomain::LocalCooperative, BoardMode::LocalCooperative) => {}
            _ => {
                return Err(invalid_data_error(
                    "trust domain does not match board mode",
                ));
            }
        }
        if self.members.is_empty() || self.members.len() > MAX_BOARD_MEMBERS {
            return Err(invalid_data_error("member count out of range (1..=32)"));
        }
        if self.channels.len() > MAX_BOARD_CHANNELS {
            return Err(invalid_data_error("channel count exceeds 64"));
        }
        if self.limits.max_posts_per_member > MAX_FRESH_POSTS_PER_MEMBER
            || self.limits.max_calls_per_member > MAX_CALLS_PER_MEMBER
            || self.limits.max_body_bytes == 0
            || self.limits.max_body_bytes > MAX_BODY_BYTES
        {
            return Err(invalid_data_error("board limits out of v1 bounds"));
        }

        let mut member_names = Vec::with_capacity(self.members.len());
        let mut member_to_idx = BTreeMap::new();
        let mut member_agents = Vec::with_capacity(self.members.len());
        let mut members = Vec::with_capacity(self.members.len());
        let mut agent_max_requests = Vec::new();

        for (idx, m) in self.members.iter().enumerate() {
            if !is_valid_board_name(&m.name) {
                return Err(invalid_data_error(format!("invalid member name: {}", m.name)));
            }
            if member_to_idx.insert(m.name.clone(), idx).is_some() {
                return Err(invalid_data_error(format!("duplicate member name: {}", m.name)));
            }
            if m.agents.len() > MAX_AGENTS_PER_MEMBER {
                return Err(invalid_data_error("too many agents for member"));
            }
            if matches!(self.mode, BoardMode::KvmLive | BoardMode::KvmReplay) && m.agents.is_empty()
            {
                return Err(invalid_data_error("KVM member must declare at least one agent"));
            }
            let agents_start = agent_max_requests.len();
            let mut agent_names = Vec::with_capacity(m.agents.len());
            let mut seen_agents = BTreeSet::new();
            let mut max_req: u64 = 0;
            for ag in &m.agents {
                if !is_valid_board_name(&ag.name) {
                    return Err(invalid_data_error(format!("invalid agent name: {}", ag.name)));
                }
                if !seen_agents.insert(ag.name.clone()) {
                    return Err(invalid_data_error(format!(
                        "duplicate agent {} in member {}",
                        ag.name, m.name
                    )));
                }
                if ag.max_requests == 0 || ag.max_requests > MAX_BOARD_REQUESTS_PER_MEMBER {
                    return Err(invalid_data_error("agent max_requests out of range (1..=100)"));
                }
                max_req = max_req.max(ag.max_requests);
                agent_names.push(ag.name.clone());
                agent_max_requests.push(ag.max_requests);
            }
            member_names.push(m.name.clone());
            member_agents.push(agent_names);
            members.push(MemberSpec {
                max_requests: max_req,
                agents_start,
                agents_len: m.agents.len(),
            });
        }

        let mut channel_names = Vec::with_capacity(self.channels.len());
        let mut channel_to_idx = BTreeMap::new();
        let mut channels = Vec::with_capacity(self.channels.len());
        let mut allowlist = Vec::new();

        for (cidx, ch) in self.channels.iter().enumerate() {
            if !is_valid_board_name(&ch.name) {
                return Err(invalid_data_error(format!("invalid channel name: {}", ch.name)));
            }
            if channel_to_idx.insert(ch.name.clone(), cidx).is_some() {
                return Err(invalid_data_error(format!("duplicate channel name: {}", ch.name)));
            }
            let &from = member_to_idx
                .get(&ch.from)
                .ok_or_else(|| invalid_data_error(format!("unknown channel sender: {}", ch.from)))?;
            let mut to_mask: u32 = 0;
            let mut prev_to: Option<&str> = None;
            for target in &ch.to {
                if prev_to.is_some_and(|p| p >= target.as_str()) {
                    return Err(invalid_data_error("channel 'to' list must be strictly sorted & unique"));
                }
                prev_to = Some(target.as_str());
                let &tidx = member_to_idx
                    .get(target)
                    .ok_or_else(|| invalid_data_error(format!("unknown channel target: {target}")))?;
                to_mask |= 1u32 << (tidx as u32);
            }
            let mut wake_mask: u32 = 0;
            let mut prev_wake: Option<&str> = None;
            for w in &ch.wake {
                if prev_wake.is_some_and(|p| p >= w.as_str()) {
                    return Err(invalid_data_error("channel 'wake' list must be strictly sorted & unique"));
                }
                prev_wake = Some(w.as_str());
                let &widx = member_to_idx
                    .get(w)
                    .ok_or_else(|| invalid_data_error(format!("unknown channel wake target: {w}")))?;
                if (to_mask & (1u32 << (widx as u32))) == 0 {
                    return Err(invalid_data_error("channel 'wake' must be a subset of 'to'"));
                }
                wake_mask |= 1u32 << (widx as u32);
            }
            let (has_allowlist, allow_start, allow_len) = match &ch.allow {
                None => (false, 0, 0),
                Some(hashes) => {
                    if hashes.len() > MAX_ALLOWLIST_PER_CHANNEL
                        || allowlist.len().saturating_add(hashes.len()) > MAX_TOTAL_ALLOWLIST
                    {
                        return Err(invalid_data_error("channel allowlist exceeds v1 bound"));
                    }
                    let start = allowlist.len();
                    for (hi, h) in hashes.iter().enumerate() {
                        if hi > 0 && hashes[hi - 1] >= *h {
                            return Err(invalid_data_error(
                                "channel allowlist must be strictly sorted and unique",
                            ));
                        }
                        allowlist.push(digest_to_halves(h));
                    }
                    (true, start, hashes.len())
                }
            };
            channel_names.push(ch.name.clone());
            channels.push(ChannelSpec {
                from,
                to_mask,
                wake_mask,
                has_allowlist,
                allow_start,
                allow_len,
            });
        }

        let (replay_cuts, replay_pubs, replay_pub_meta) = match self.mode {
            BoardMode::KvmReplay => {
                let rc = self
                    .replay
                    .as_ref()
                    .ok_or_else(|| invalid_data_error("replay mode requires replay config"))?;
                if members.len() != 1 || !channels.is_empty() {
                    return Err(invalid_data_error(
                        "replay mode requires exactly 1 member and 0 channels",
                    ));
                }
                if rc.reader != member_names[0] {
                    return Err(invalid_data_error("replay reader must match the sole member"));
                }
                if rc.cuts.len() as u64 != members[0].max_requests {
                    return Err(invalid_data_error("replay cuts length must equal member max_requests"));
                }
                for w in rc.cuts.windows(2) {
                    if w[0] > w[1] {
                        return Err(invalid_data_error("replay cuts must be nondecreasing"));
                    }
                }
                if rc.source_pubs.len() > MAX_REPLAY_SOURCE_PUBS {
                    return Err(invalid_data_error("replay source_pubs exceeds 512 ceiling"));
                }
                let mut pubs = Vec::with_capacity(rc.source_pubs.len());
                for (i, sp) in rc.source_pubs.iter().enumerate() {
                    if i > 0 && rc.source_pubs[i - 1].wal_pos >= sp.wal_pos {
                        return Err(invalid_data_error(
                            "replay source_pubs must have strictly increasing wal_pos",
                        ));
                    }
                    if !is_valid_board_name(&sp.from) || !is_valid_board_name(&sp.channel) {
                        return Err(invalid_data_error("invalid replay source_pub names"));
                    }
                    if sp.body.bytes == 0 || sp.body.bytes > self.limits.max_body_bytes {
                        return Err(invalid_data_error(
                            "replay source_pub body bytes out of range (1..=max_body_bytes)",
                        ));
                    }
                    pubs.push(Publication {
                        wal_pos: sp.wal_pos,
                        from: 0,
                        channel: i,
                        key: i as u64,
                        body_hash: digest_to_halves(&sp.body.sha256),
                        body_bytes: sp.body.bytes,
                        to_mask: 1u32,
                        wake_mask: 0u32,
                        causal_cut: 0,
                    });
                }
                (rc.cuts.clone(), pubs, rc.source_pubs.clone())
            }
            BoardMode::KvmLive | BoardMode::LocalCooperative => {
                if self.replay.is_some() {
                    return Err(invalid_data_error("non-replay mode must not carry replay config"));
                }
                (Vec::new(), Vec::new(), Vec::new())
            }
        };

        Ok(CompiledBoardSpec {
            member_names,
            member_to_idx,
            member_agents,
            channel_names,
            channel_to_idx,
            channels,
            members,
            agent_max_requests,
            allowlist,
            replay_cuts,
            replay_pubs,
            replay_pub_meta,
        })
    }
}

impl BoardWalEvent {
    pub fn to_value(&self) -> Value {
        match self {
            BoardWalEvent::Open {
                trust,
                attempt,
                config,
                bindings,
            } => {
                let channels: Vec<Value> = config
                    .channels
                    .iter()
                    .map(|ch| {
                        let mut m = Map::new();
                        m.insert("name".into(), Value::String(ch.name.clone()));
                        m.insert("from".into(), Value::String(ch.from.clone()));
                        m.insert(
                            "to".into(),
                            Value::Array(ch.to.iter().cloned().map(Value::String).collect()),
                        );
                        m.insert(
                            "wake".into(),
                            Value::Array(ch.wake.iter().cloned().map(Value::String).collect()),
                        );
                        if let Some(allow) = &ch.allow {
                            m.insert(
                                "allow".into(),
                                Value::Array(
                                    allow.iter().map(|h| Value::String(encode_hex(h))).collect(),
                                ),
                            );
                        }
                        Value::Object(m)
                    })
                    .collect();
                let members: Vec<Value> = config
                    .members
                    .iter()
                    .map(|m| {
                        serde_json::json!({
                            "name": m.name,
                            "agents": m.agents.iter().map(|a| serde_json::json!({
                                "name": a.name,
                                "max_requests": a.max_requests,
                            })).collect::<Vec<_>>(),
                        })
                    })
                    .collect();
                let mut cfg_map = Map::new();
                cfg_map.insert("mode".into(), Value::String(mode_to_str(config.mode).into()));
                cfg_map.insert("channels".into(), Value::Array(channels));
                cfg_map.insert("members".into(), Value::Array(members));
                cfg_map.insert(
                    "limits".into(),
                    serde_json::json!({
                        "max_posts_per_member": config.limits.max_posts_per_member,
                        "max_calls_per_member": config.limits.max_calls_per_member,
                        "max_body_bytes": config.limits.max_body_bytes,
                    }),
                );
                if let Some(rc) = &config.replay {
                    cfg_map.insert(
                        "replay".into(),
                        serde_json::json!({
                            "root": encode_hex(&rc.root),
                            "reader": rc.reader,
                            "cuts": rc.cuts,
                            "source_pubs": rc.source_pubs.iter().map(|sp| serde_json::json!({
                                "wal_pos": sp.wal_pos,
                                "from": sp.from,
                                "channel": sp.channel,
                                "body": sp.body.to_value(),
                            })).collect::<Vec<_>>(),
                        }),
                    );
                }

                let mut bind_map = Map::new();
                if let Some(g) = &bindings.group {
                    bind_map.insert("group".into(), Value::String(encode_hex(g)));
                }
                let runs_obj: Map<String, Value> = bindings
                    .runs
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                    .collect();
                bind_map.insert("runs".into(), Value::Object(runs_obj));

                serde_json::json!({
                    "op": "open",
                    "trust": trust.as_str(),
                    "attempt": attempt,
                    "config": Value::Object(cfg_map),
                    "bindings": Value::Object(bind_map),
                })
            }
            BoardWalEvent::Grant { members, cut } => {
                let list: Vec<Value> = members
                    .iter()
                    .map(|(m, n)| serde_json::json!({"member": m, "n": n}))
                    .collect();
                serde_json::json!({
                    "op": "grant",
                    "members": list,
                    "cut": cut,
                })
            }
            BoardWalEvent::Issue { member, n, agent } => serde_json::json!({
                "op": "issue",
                "member": member,
                "n": n,
                "agent": agent,
            }),
            BoardWalEvent::Call {
                member,
                n,
                request,
                reply,
                result,
            } => {
                let res_val = match result {
                    CallResultRecord::Fresh { channel, key } => serde_json::json!({
                        "kind": "fresh",
                        "channel": channel,
                        "key": key,
                    }),
                    CallResultRecord::Retry { channel, key } => serde_json::json!({
                        "kind": "retry",
                        "channel": channel,
                        "key": key,
                    }),
                    CallResultRecord::Read { after, count } => serde_json::json!({
                        "kind": "read",
                        "after": after,
                        "count": count,
                    }),
                    CallResultRecord::Get { local_index } => serde_json::json!({
                        "kind": "get",
                        "i": local_index,
                    }),
                    CallResultRecord::Refused { error } => serde_json::json!({
                        "kind": "refused",
                        "error": error.as_str(),
                    }),
                };
                let mut m = Map::new();
                m.insert("op".into(), Value::String("call".into()));
                m.insert("member".into(), Value::String(member.clone()));
                m.insert("n".into(), Value::Number(Number::from(*n)));
                m.insert("request".into(), request.to_value());
                m.insert(
                    "reply".into(),
                    match reply {
                        Some(r) => r.to_value(),
                        None => Value::Null,
                    },
                );
                m.insert("result".into(), res_val);
                Value::Object(m)
            }
            BoardWalEvent::Finish { member, n, exits } => {
                let list: Vec<Value> = exits
                    .iter()
                    .map(|e| {
                        let mut m = Map::new();
                        m.insert("agent".into(), Value::String(e.agent.clone()));
                        m.insert("status".into(), Value::String(e.status.as_str().into()));
                        if let Some(ev) = &e.evidence {
                            m.insert("evidence".into(), Value::String(ev.clone()));
                        }
                        Value::Object(m)
                    })
                    .collect();
                serde_json::json!({
                    "op": "finish",
                    "member": member,
                    "n": n,
                    "exits": list,
                })
            }
            BoardWalEvent::Close { reason } => serde_json::json!({
                "op": "close",
                "reason": close_reason_to_str(*reason),
            }),
        }
    }

    pub fn from_value(v: &Value) -> io::Result<Self> {
        let o = v
            .as_object()
            .ok_or_else(|| invalid_data_error("board WAL event must be an object"))?;
        let op = o
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data_error("board WAL event missing op"))?;
        match op {
            "open" => {
                if o.len() != 5 {
                    return Err(invalid_data_error("open event has unexpected fields"));
                }
                let trust = o
                    .get("trust")
                    .and_then(Value::as_str)
                    .and_then(TrustDomain::parse)
                    .ok_or_else(|| invalid_data_error("invalid open.trust"))?;
                let attempt = o
                    .get("attempt")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid_data_error("missing open.attempt"))?;
                let cfg_o = o
                    .get("config")
                    .and_then(Value::as_object)
                    .ok_or_else(|| invalid_data_error("missing open.config"))?;
                let expected_cfg_len = if cfg_o.contains_key("replay") { 5 } else { 4 };
                if cfg_o.len() != expected_cfg_len {
                    return Err(invalid_data_error("open.config has unexpected fields"));
                }
                let mode = cfg_o
                    .get("mode")
                    .and_then(Value::as_str)
                    .and_then(mode_from_str)
                    .ok_or_else(|| invalid_data_error("invalid open.config.mode"))?;
                let channels_arr = cfg_o
                    .get("channels")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid_data_error("missing open.config.channels"))?;
                if channels_arr.len() > MAX_BOARD_CHANNELS {
                    return Err(invalid_data_error("open.config.channels exceeds 64"));
                }
                let mut channels = Vec::with_capacity(channels_arr.len());
                for cv in channels_arr {
                    let co = cv
                        .as_object()
                        .ok_or_else(|| invalid_data_error("channel must be an object"))?;
                    let expected_ch_len = if co.contains_key("allow") { 5 } else { 4 };
                    if co.len() != expected_ch_len {
                        return Err(invalid_data_error("channel has unexpected fields"));
                    }
                    let name = req_str(co, "name")?;
                    let from = req_str(co, "from")?;
                    let to = req_str_vec_bounded(co, "to", MAX_BOARD_MEMBERS)?;
                    let wake = req_str_vec_bounded(co, "wake", MAX_BOARD_MEMBERS)?;
                    let allow = match co.get("allow") {
                        None => None,
                        Some(av) => {
                            let arr = av
                                .as_array()
                                .ok_or_else(|| invalid_data_error("channel.allow must be array"))?;
                            if arr.len() > MAX_ALLOWLIST_PER_CHANNEL {
                                return Err(invalid_data_error("channel.allow exceeds bound"));
                            }
                            let mut hashes = Vec::with_capacity(arr.len());
                            for hv in arr {
                                let hs = hv.as_str().ok_or_else(|| {
                                    invalid_data_error("channel.allow entries must be hex strings")
                                })?;
                                let h = decode_hex_32(hs).ok_or_else(|| {
                                    invalid_data_error("channel.allow invalid sha256 hex")
                                })?;
                                hashes.push(h);
                            }
                            Some(hashes)
                        }
                    };
                    channels.push(ChannelConfig {
                        name,
                        from,
                        to,
                        wake,
                        allow,
                    });
                }
                let members_arr = cfg_o
                    .get("members")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid_data_error("missing open.config.members"))?;
                if members_arr.is_empty() || members_arr.len() > MAX_BOARD_MEMBERS {
                    return Err(invalid_data_error("open.config.members out of range (1..=32)"));
                }
                let mut members = Vec::with_capacity(members_arr.len());
                for mv in members_arr {
                    let mo = mv
                        .as_object()
                        .ok_or_else(|| invalid_data_error("member must be an object"))?;
                    if mo.len() != 2 {
                        return Err(invalid_data_error("member has unexpected fields"));
                    }
                    let name = req_str(mo, "name")?;
                    let ag_arr = mo
                        .get("agents")
                        .and_then(Value::as_array)
                        .ok_or_else(|| invalid_data_error("member missing agents"))?;
                    if ag_arr.len() > MAX_AGENTS_PER_MEMBER {
                        return Err(invalid_data_error("member agents exceeds 32"));
                    }
                    let mut agents = Vec::with_capacity(ag_arr.len());
                    for av in ag_arr {
                        let ao = av
                            .as_object()
                            .ok_or_else(|| invalid_data_error("agent must be an object"))?;
                        if ao.len() != 2 {
                            return Err(invalid_data_error("agent has unexpected fields"));
                        }
                        let aname = req_str(ao, "name")?;
                        let max_requests = ao
                            .get("max_requests")
                            .and_then(Value::as_u64)
                            .ok_or_else(|| invalid_data_error("agent missing max_requests"))?;
                        agents.push(AgentSlotConfig {
                            name: aname,
                            max_requests,
                        });
                    }
                    members.push(MemberConfig { name, agents });
                }
                let lim_o = cfg_o
                    .get("limits")
                    .and_then(Value::as_object)
                    .ok_or_else(|| invalid_data_error("missing open.config.limits"))?;
                if lim_o.len() != 3 {
                    return Err(invalid_data_error("limits has unexpected fields"));
                }
                let limits = BoardLimits {
                    max_posts_per_member: req_u64(lim_o, "max_posts_per_member")?,
                    max_calls_per_member: req_u64(lim_o, "max_calls_per_member")?,
                    max_body_bytes: req_u64(lim_o, "max_body_bytes")?,
                };
                let replay = match cfg_o.get("replay") {
                    None => None,
                    Some(rv) => {
                        let ro = rv
                            .as_object()
                            .ok_or_else(|| invalid_data_error("replay must be an object"))?;
                        if ro.len() != 4 {
                            return Err(invalid_data_error("replay has unexpected fields"));
                        }
                        let root_hex = req_str(ro, "root")?;
                        let root = decode_hex_32(&root_hex)
                            .ok_or_else(|| invalid_data_error("invalid replay.root"))?;
                        let reader = req_str(ro, "reader")?;
                        let cuts_arr = ro
                            .get("cuts")
                            .and_then(Value::as_array)
                            .ok_or_else(|| invalid_data_error("replay missing cuts"))?;
                        if cuts_arr.len() > MAX_BOARD_REQUESTS_PER_MEMBER as usize {
                            return Err(invalid_data_error("replay cuts exceeds 100"));
                        }
                        let mut cuts = Vec::with_capacity(cuts_arr.len());
                        for c in cuts_arr {
                            cuts.push(
                                c.as_u64()
                                    .ok_or_else(|| invalid_data_error("replay cut must be u64"))?,
                            );
                        }
                        let pubs_arr = ro
                            .get("source_pubs")
                            .and_then(Value::as_array)
                            .ok_or_else(|| invalid_data_error("replay missing source_pubs"))?;
                        if pubs_arr.len() > MAX_REPLAY_SOURCE_PUBS {
                            return Err(invalid_data_error("replay source_pubs exceeds 512"));
                        }
                        let mut source_pubs = Vec::with_capacity(pubs_arr.len());
                        for pv in pubs_arr {
                            let po = pv.as_object().ok_or_else(|| {
                                invalid_data_error("replay source_pub must be object")
                            })?;
                            if po.len() != 4 {
                                return Err(invalid_data_error(
                                    "replay source_pub has unexpected fields",
                                ));
                            }
                            let wal_pos = req_u64(po, "wal_pos")?;
                            let from = req_str(po, "from")?;
                            let channel = req_str(po, "channel")?;
                            let body = BlobRef::from_value(
                                po.get("body")
                                    .ok_or_else(|| invalid_data_error("source_pub missing body"))?,
                            )?;
                            source_pubs.push(ReplaySourcePub {
                                wal_pos,
                                from,
                                channel,
                                body,
                            });
                        }
                        Some(ReplayOpenConfig {
                            root,
                            reader,
                            cuts,
                            source_pubs,
                        })
                    }
                };
                let bind_o = o
                    .get("bindings")
                    .and_then(Value::as_object)
                    .ok_or_else(|| invalid_data_error("missing open.bindings"))?;
                let expected_bind_len = if bind_o.contains_key("group") { 2 } else { 1 };
                if bind_o.len() != expected_bind_len {
                    return Err(invalid_data_error("open.bindings has unexpected fields"));
                }
                let group = match bind_o.get("group") {
                    None => None,
                    Some(gv) => {
                        let gs = gv
                            .as_str()
                            .ok_or_else(|| invalid_data_error("bindings.group must be string"))?;
                        Some(
                            decode_hex_32(gs)
                                .ok_or_else(|| invalid_data_error("invalid bindings.group hex"))?,
                        )
                    }
                };
                let runs_o = bind_o
                    .get("runs")
                    .and_then(Value::as_object)
                    .ok_or_else(|| invalid_data_error("missing bindings.runs"))?;
                let mut runs = BTreeMap::new();
                for (k, v) in runs_o {
                    let rs = v
                        .as_str()
                        .ok_or_else(|| invalid_data_error("bindings.runs values must be strings"))?;
                    runs.insert(k.clone(), rs.to_owned());
                }
                Ok(BoardWalEvent::Open {
                    trust,
                    attempt,
                    config: BoardOpenConfig {
                        mode,
                        channels,
                        members,
                        limits,
                        replay,
                    },
                    bindings: BoardBindings { group, runs },
                })
            }
            "grant" => {
                if o.len() != 3 {
                    return Err(invalid_data_error("grant event has unexpected fields"));
                }
                let cut = req_u64(o, "cut")?;
                let arr = o
                    .get("members")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid_data_error("grant missing members"))?;
                if arr.is_empty() || arr.len() > MAX_BOARD_MEMBERS {
                    return Err(invalid_data_error("grant members out of range (1..=32)"));
                }
                let mut members = Vec::with_capacity(arr.len());
                for mv in arr {
                    let mo = mv
                        .as_object()
                        .ok_or_else(|| invalid_data_error("grant member must be object"))?;
                    if mo.len() != 2 {
                        return Err(invalid_data_error("grant member has unexpected fields"));
                    }
                    members.push((req_str(mo, "member")?, req_u64(mo, "n")?));
                }
                Ok(BoardWalEvent::Grant { members, cut })
            }
            "issue" => {
                if o.len() != 4 {
                    return Err(invalid_data_error("issue event has unexpected fields"));
                }
                Ok(BoardWalEvent::Issue {
                    member: req_str(o, "member")?,
                    n: req_u64(o, "n")?,
                    agent: req_str(o, "agent")?,
                })
            }
            "call" => {
                if o.len() != 6 {
                    return Err(invalid_data_error("call event has unexpected fields"));
                }
                let member = req_str(o, "member")?;
                let n = req_u64(o, "n")?;
                let request = FrameRecord::from_value_bounded(
                    o.get("request")
                        .ok_or_else(|| invalid_data_error("call missing request"))?,
                    MAX_BOARD_HEADER_BYTES,
                )?;
                let reply = match o.get("reply") {
                    Some(Value::Null) => None,
                    Some(rv) => Some(FrameRecord::from_value_bounded(
                        rv,
                        MAX_BOARD_REPLY_BYTES as usize,
                    )?),
                    None => return Err(invalid_data_error("call missing reply")),
                };
                let ro = o
                    .get("result")
                    .and_then(Value::as_object)
                    .ok_or_else(|| invalid_data_error("call missing result"))?;
                let kind = ro
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid_data_error("call.result missing kind"))?;
                let result = match kind {
                    "fresh" => {
                        if ro.len() != 3 {
                            return Err(invalid_data_error("call.result fresh unexpected fields"));
                        }
                        CallResultRecord::Fresh {
                            channel: req_str(ro, "channel")?,
                            key: req_u64(ro, "key")?,
                        }
                    }
                    "retry" => {
                        if ro.len() != 3 {
                            return Err(invalid_data_error("call.result retry unexpected fields"));
                        }
                        CallResultRecord::Retry {
                            channel: req_str(ro, "channel")?,
                            key: req_u64(ro, "key")?,
                        }
                    }
                    "read" => {
                        if ro.len() != 3 {
                            return Err(invalid_data_error("call.result read unexpected fields"));
                        }
                        CallResultRecord::Read {
                            after: req_u64(ro, "after")?,
                            count: req_u64(ro, "count")?,
                        }
                    }
                    "get" => {
                        if ro.len() != 2 {
                            return Err(invalid_data_error("call.result get unexpected fields"));
                        }
                        CallResultRecord::Get {
                            local_index: req_u64(ro, "i")?,
                        }
                    }
                    "refused" => {
                        if ro.len() != 2 {
                            return Err(invalid_data_error("call.result refused unexpected fields"));
                        }
                        let err_s = req_str(ro, "error")?;
                        let error = BoardErrorCode::parse(&err_s)
                            .ok_or_else(|| invalid_data_error("invalid call.result.error"))?;
                        CallResultRecord::Refused { error }
                    }
                    _ => return Err(invalid_data_error("unknown call.result.kind")),
                };
                Ok(BoardWalEvent::Call {
                    member,
                    n,
                    request,
                    reply,
                    result,
                })
            }
            "finish" => {
                if o.len() != 4 {
                    return Err(invalid_data_error("finish event has unexpected fields"));
                }
                let member = req_str(o, "member")?;
                let n = req_u64(o, "n")?;
                let arr = o
                    .get("exits")
                    .and_then(Value::as_array)
                    .ok_or_else(|| invalid_data_error("finish missing exits"))?;
                if arr.len() > MAX_AGENTS_PER_MEMBER {
                    return Err(invalid_data_error("finish exits exceeds 32"));
                }
                let mut exits = Vec::with_capacity(arr.len());
                for ev in arr {
                    let eo = ev
                        .as_object()
                        .ok_or_else(|| invalid_data_error("finish exit must be object"))?;
                    let expected_len = if eo.contains_key("evidence") { 3 } else { 2 };
                    if eo.len() != expected_len {
                        return Err(invalid_data_error("finish exit has unexpected fields"));
                    }
                    let agent = req_str(eo, "agent")?;
                    let st_s = req_str(eo, "status")?;
                    let status = AgentExitStatus::parse(&st_s)
                        .ok_or_else(|| invalid_data_error("invalid agent exit status"))?;
                    let evidence = match eo.get("evidence") {
                        None => None,
                        Some(v) => Some(
                            v.as_str()
                                .ok_or_else(|| invalid_data_error("exit evidence must be string"))?
                                .to_owned(),
                        ),
                    };
                    exits.push(AgentExitObs {
                        agent,
                        status,
                        evidence,
                    });
                }
                Ok(BoardWalEvent::Finish { member, n, exits })
            }
            "close" => {
                if o.len() != 2 {
                    return Err(invalid_data_error("close event has unexpected fields"));
                }
                let reason = o
                    .get("reason")
                    .and_then(Value::as_str)
                    .and_then(close_reason_from_str)
                    .ok_or_else(|| invalid_data_error("invalid close.reason"))?;
                Ok(BoardWalEvent::Close { reason })
            }
            other => Err(invalid_data_error(format!(
                "unknown board WAL op: {other:?}"
            ))),
        }
    }

    pub fn referenced_blobs(&self) -> Vec<BlobRef> {
        let mut blobs = Vec::new();
        match self {
            BoardWalEvent::Open { config, .. } => {
                if let Some(rc) = &config.replay {
                    for sp in &rc.source_pubs {
                        blobs.push(sp.body);
                    }
                }
            }
            BoardWalEvent::Call { request, reply, .. } => {
                if let Some(b) = request.body {
                    blobs.push(b);
                }
                if let Some(r) = reply {
                    if let Some(b) = r.body {
                        blobs.push(b);
                    }
                }
            }
            _ => {}
        }
        blobs
    }
}

/// A `Call` record read without building a JSON tree.
pub struct CanonicalCall<'a> {
    pub seq: u64,
    pub prev: [u8; 32],
    pub hash: [u8; 32],
    /// The exact canonical text of `ev`, which the chain hash covers.
    pub ev: &'a str,
    pub event: BoardWalEvent,
}

/// Reads a WAL line (with its `\n`) that has exactly the bytes the writer gives a `Call` record.
///
/// `Some` is exact and `None` decides nothing. Every byte is matched against one fixed template
/// whose only holes are board names, canonical `u64`s, lowercase hex and closed word lists, none of
/// which JSON escapes. So an accepted line is canonical JSON with no duplicate, missing or extra
/// key, and the strict decoder would read the same record from it. The caller must hand every
/// refused line to the strict decoder, which alone may reject it.
pub fn decode_canonical_call(line: &[u8]) -> Option<CanonicalCall<'_>> {
    let text = std::str::from_utf8(line).ok()?;
    let mut t = Template { rest: text };
    t.lit(r#"{"ev":"#)?;
    let ev_start = text.len() - t.rest.len();
    t.lit(r#"{"member":""#)?;
    let member = t.name()?;
    t.lit(r#"","n":"#)?;
    let n = t.number()?;
    t.lit(r#","op":"call","reply":"#)?;
    let reply = match t.lit("null") {
        Some(()) => None,
        None => Some(t.frame(MAX_BOARD_REPLY_BYTES as usize)?),
    };
    t.lit(r#","request":"#)?;
    let request = t.frame(MAX_BOARD_HEADER_BYTES)?;
    t.lit(r#","result":"#)?;
    let result = t.call_result()?;
    t.lit("}")?;
    let ev = &text[ev_start..text.len() - t.rest.len()];
    t.lit(r#","hash":""#)?;
    let hash = t.digest()?;
    t.lit(r#"","prev":""#)?;
    let prev = t.digest()?;
    t.lit(r#"","seq":"#)?;
    let seq = t.number()?;
    t.lit("}\n")?;
    if !t.rest.is_empty() {
        return None;
    }
    let event = BoardWalEvent::Call {
        member: member.to_owned(),
        n,
        request,
        reply,
        result,
    };
    Some(CanonicalCall { seq, prev, hash, ev, event })
}

/// What is left of a line being matched left to right by `decode_canonical_call`.
struct Template<'a> {
    rest: &'a str,
}

impl<'a> Template<'a> {
    fn lit(&mut self, expected: &str) -> Option<()> {
        self.rest = self.rest.strip_prefix(expected)?;
        Some(())
    }

    /// Everything up to the next `"`, which is left in place.
    fn until_quote(&mut self) -> Option<&'a str> {
        let (inside, rest) = self.rest.split_at(self.rest.find('"')?);
        self.rest = rest;
        Some(inside)
    }

    fn name(&mut self) -> Option<&'a str> {
        self.until_quote().filter(|s| is_valid_board_name(s))
    }

    /// A `u64` in its only canonical spelling: no sign, no leading zero.
    fn number(&mut self) -> Option<u64> {
        let end = self
            .rest
            .bytes()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(self.rest.len());
        let (digits, rest) = self.rest.split_at(end);
        if digits.len() > 1 && digits.starts_with('0') {
            return None;
        }
        self.rest = rest;
        digits.parse().ok()
    }

    fn digest(&mut self) -> Option<[u8; 32]> {
        decode_hex_32(self.until_quote()?)
    }

    fn blob(&mut self) -> Option<BlobRef> {
        self.lit(r#"{"bytes":"#)?;
        let bytes = self.number()?;
        self.lit(r#","sha256":""#)?;
        let sha256 = self.digest()?;
        self.lit(r#""}"#)?;
        (1..=MAX_BOARD_REPLY_BYTES)
            .contains(&bytes)
            .then_some(BlobRef { sha256, bytes })
    }

    fn frame(&mut self, max_header_bytes: usize) -> Option<FrameRecord> {
        let body = match self.lit(r#"{"body":"#) {
            Some(()) => {
                let blob = self.blob()?;
                self.lit(",")?;
                Some(blob)
            }
            None => {
                self.lit("{")?;
                None
            }
        };
        self.lit(r#""header_hex":""#)?;
        let hex = self.until_quote()?;
        self.lit(r#""}"#)?;
        // No early exit, so that the compiler can vectorize the check.
        let all_hex = hex.bytes().fold(true, |ok, b| {
            ok & (b.wrapping_sub(b'0') < 10 || b.wrapping_sub(b'a') < 6)
        });
        if !all_hex || !hex.len().is_multiple_of(2) || hex.len() / 2 > max_header_bytes {
            return None;
        }
        Some(FrameRecord { header_hex: hex.to_owned(), body })
    }

    fn call_result(&mut self) -> Option<CallResultRecord> {
        if self.lit(r#"{"after":"#).is_some() {
            let after = self.number()?;
            self.lit(r#","count":"#)?;
            let count = self.number()?;
            self.lit(r#","kind":"read"}"#)?;
            Some(CallResultRecord::Read { after, count })
        } else if self.lit(r#"{"channel":""#).is_some() {
            let channel = self.name()?.to_owned();
            self.lit(r#"","key":"#)?;
            let key = self.number()?;
            if self.lit(r#","kind":"fresh"}"#).is_some() {
                Some(CallResultRecord::Fresh { channel, key })
            } else {
                self.lit(r#","kind":"retry"}"#)?;
                Some(CallResultRecord::Retry { channel, key })
            }
        } else if self.lit(r#"{"i":"#).is_some() {
            let local_index = self.number()?;
            self.lit(r#","kind":"get"}"#)?;
            Some(CallResultRecord::Get { local_index })
        } else {
            self.lit(r#"{"error":""#)?;
            let error = BoardErrorCode::parse(self.until_quote()?)?;
            self.lit(r#"","kind":"refused"}"#)?;
            Some(CallResultRecord::Refused { error })
        }
    }
}

fn req_str(o: &Map<String, Value>, k: &str) -> io::Result<String> {
    o.get(k)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| invalid_data_error(format!("missing string field '{k}'")))
}

fn req_u64(o: &Map<String, Value>, k: &str) -> io::Result<u64> {
    o.get(k)
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid_data_error(format!("missing u64 field '{k}'")))
}

fn req_str_vec_bounded(o: &Map<String, Value>, k: &str, max_len: usize) -> io::Result<Vec<String>> {
    let arr = o
        .get(k)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid_data_error(format!("missing array field '{k}'")))?;
    if arr.len() > max_len {
        return Err(invalid_data_error(format!("array field '{k}' exceeds bound {max_len}")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_str()
                .ok_or_else(|| invalid_data_error(format!("array '{k}' entries must be strings")))?
                .to_owned(),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::symlink;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = OBJ_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "lab-prim-board-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn strict_json_rejects_duplicate_keys_floats_and_canonicalizes() {
        // Duplicate keys rejected at root and nested levels!
        let err = parse_strict_json(r#"{"a":1,"a":2}"#)
            .expect_err("duplicate key must be rejected at root");
        assert!(err.to_string().contains("duplicate key"), "{err}");
        let err2 = parse_strict_json(r#"{"x":{"k":1,"k":1}}"#)
            .expect_err("duplicate key must be rejected when nested");
        assert!(err2.to_string().contains("duplicate key"), "{err2}");

        // Negative, float, leading-zero, and trailing garbage rejected.
        assert!(parse_strict_json(r#"{"a":-1}"#).is_err());
        assert!(parse_strict_json(r#"{"a":1.5}"#).is_err());
        assert!(parse_strict_json(r#"{"a":1e2}"#).is_err());
        assert!(parse_strict_json(r#"{"a":01}"#).is_err());
        assert!(parse_strict_json(r#"{"a":1} trailing"#).is_err());

        // Canonical output sorts nested keys recursively.
        let v = parse_strict_json(r#"{"z":2,"a":{"d":4,"b":"hi\n\"x\""}}"#).unwrap();
        assert_eq!(
            to_canonical_json(&v).unwrap(),
            r#"{"a":{"b":"hi\n\"x\"","d":4},"z":2}"#
        );
    }

    #[test]
    fn wire_request_validation_enforces_closed_schema_and_bounds() {
        // Valid requests.
        assert_eq!(
            parse_wire_request_header(b"{\"v\":1,\"op\":\"read\",\"bytes\":0,\"after\":0}\n"),
            Ok(BoardWireRequest::Read { after: 0 })
        );
        assert_eq!(
            parse_wire_request_header(b"{\"v\":1,\"op\":\"get\",\"bytes\":0,\"i\":3}\n"),
            Ok(BoardWireRequest::Get { i: 3 })
        );
        assert_eq!(
            parse_wire_request_header(
                b"{\"v\":1,\"op\":\"post\",\"bytes\":14,\"channel\":\"neon\",\"key\":7,\"turn\":1}\n"
            ),
            Ok(BoardWireRequest::Post {
                channel: "neon".into(),
                key: 7,
                turn: 1,
                bytes: 14
            })
        );

        // Client-supplied `from` rejected!
        assert_eq!(
            parse_wire_request_header(
                b"{\"v\":1,\"op\":\"post\",\"from\":\"opus\",\"bytes\":1,\"channel\":\"neon\",\"key\":7,\"turn\":1}\n"
            ),
            Err(BoardErrorCode::Invalid)
        );
        // Duplicate key rejected!
        assert_eq!(
            parse_wire_request_header(
                b"{\"v\":1,\"op\":\"read\",\"bytes\":0,\"after\":0,\"after\":1}\n"
            ),
            Err(BoardErrorCode::Invalid)
        );
        // Empty post -> Invalid; oversize body -> TooLarge; oversize header (>1 KiB) -> Invalid; non-zero read bytes -> Invalid.
        assert_eq!(
            parse_wire_request_header(
                b"{\"v\":1,\"op\":\"post\",\"bytes\":0,\"channel\":\"neon\",\"key\":1,\"turn\":1}\n"
            ),
            Err(BoardErrorCode::Invalid)
        );
        assert_eq!(
            parse_wire_request_header(
                b"{\"v\":1,\"op\":\"post\",\"bytes\":65537,\"channel\":\"neon\",\"key\":1,\"turn\":1}\n"
            ),
            Err(BoardErrorCode::TooLarge)
        );
        let huge = format!("{{\"v\":1,\"op\":\"read\",\"bytes\":0,\"after\":0,\"pad\":\"{}\"}}\n", "a".repeat(1024));
        assert_eq!(parse_wire_request_header(huge.as_bytes()), Err(BoardErrorCode::Invalid));
        assert_eq!(
            parse_wire_request_header(b"{\"v\":1,\"op\":\"read\",\"bytes\":1,\"after\":0}\n"),
            Err(BoardErrorCode::Invalid)
        );
        // Derived key is 53-bit deterministic and separates channels.
        let k1 = derived_post_key("neon", b"hello");
        let k2 = derived_post_key("neon", b"hello");
        let k3 = derived_post_key("opus", b"hello");
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert!(k1 <= (1u64 << 53) - 1);
    }

    #[test]
    fn cas_object_store_is_atomic_no_clobber_and_verifies_digests() {
        let dir = TempDir::new("cas");
        let obj_dir = dir.0.join("objects");
        let mut store = FileObjectStore::open_or_create(&obj_dir).unwrap();

        // Empty blob is forbidden!
        assert!(store.put(b"").is_err());

        let h = store.put(b"hello world").unwrap();
        assert_eq!(store.put(b"hello world").unwrap(), h);
        assert_eq!(store.get(&h, 11).unwrap(), b"hello world");
        assert!(store.get(&h, 10).is_err());
        assert!(store.get(&h, 0).is_err());

        // Tampering existing object must fail both get() and no-clobber put()!
        let obj_path = obj_dir.join(encode_hex(&h));
        fs::write(&obj_path, b"corrupted!!").unwrap();
        assert!(store.get(&h, 11).is_err());
        assert!(store.put(b"hello world").is_err());

        // Symlink in objects dir with MATCHING digest must ALSO be rejected!
        let match_bytes = b"exact matching payload";
        let match_hash: [u8; 32] = Sha256::digest(match_bytes).into();
        let target = dir.0.join("outside_exact");
        fs::write(&target, match_bytes).unwrap();
        symlink(&target, obj_dir.join(encode_hex(&match_hash))).unwrap();
        assert!(store.get(&match_hash, match_bytes.len() as u64).is_err());
        assert!(store.put(match_bytes).is_err());
    }

    #[test]
    fn wal_events_round_trip_canonical_golden() {
        // Pinned literal v1 fixtures for all 6 event kinds + refusal, checking exact canonical
        // bytes, exact SHA-256 chain hashes, and exact decoded fields.
        let open_lit = concat!(
            r#"{"attempt":1,"bindings":{"runs":{"neon":"local","opus":"local"}},"#,
            r#""config":{"channels":[{"from":"neon","name":"neon","to":["opus"],"wake":["opus"]},"#,
            r#"{"from":"opus","name":"opus","to":["neon"],"wake":["neon"]}],"#,
            r#""limits":{"max_body_bytes":65536,"max_calls_per_member":256,"max_posts_per_member":16},"#,
            r#""members":[{"agents":[],"name":"neon"},{"agents":[],"name":"opus"}],"mode":"local"},"#,
            r#""op":"open","trust":"local-cooperative"}"#
        );
        let grant_lit = r#"{"cut":0,"members":[{"member":"neon","n":1}],"op":"grant"}"#;
        let issue_lit = r#"{"agent":"main","member":"neon","n":1,"op":"issue"}"#;
        let call_fresh_lit = concat!(
            r#"{"member":"neon","n":0,"op":"call","#,
            r#""reply":{"header_hex":"7b226279746573223a302c226b6579223a372c226f6b223a747275657d0a"},"#,
            r#""request":{"body":{"bytes":5,"sha256":"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"},"#,
            r#""header_hex":"7b226279746573223a352c226368616e6e656c223a226e656f6e222c226b6579223a372c226f70223a22706f7374222c227475726e223a302c2276223a317d0a"},"#,
            r#""result":{"channel":"neon","key":7,"kind":"fresh"}}"#
        );
        let call_refused_lit = concat!(
            r#"{"member":"neon","n":0,"op":"call","#,
            r#""reply":{"header_hex":"7b226279746573223a302c226572726f72223a22746f6f5f6c61726765222c226f6b223a66616c73657d0a"},"#,
            r#""request":{"header_hex":"7b226279746573223a37303030302c226368616e6e656c223a226e656f6e222c226b6579223a312c226f70223a22706f7374222c227475726e223a302c2276223a317d0a"},"#,
            r#""result":{"error":"too_large","kind":"refused"}}"#
        );
        let finish_lit = r#"{"exits":[{"agent":"main","evidence":"sha256:00","status":"ok"}],"member":"neon","n":1,"op":"finish"}"#;
        let close_lit = r#"{"op":"close","reason":"normal"}"#;

        let fixtures: &[(&str, u64)] = &[
            (open_lit, 0),
            (grant_lit, 1),
            (issue_lit, 2),
            (call_fresh_lit, 3),
            (call_refused_lit, 4),
            (finish_lit, 5),
            (close_lit, 6),
        ];

        let mut prev = BOARD_GENESIS_PREV_HASH;
        let mut hashes = Vec::new();
        for &(lit, seq) in fixtures {
            let parsed = parse_strict_json(lit).unwrap();
            let ev = BoardWalEvent::from_value(&parsed).unwrap();
            let re_canon = to_canonical_json(&ev.to_value()).unwrap();
            assert_eq!(re_canon, lit, "canonical mismatch at seq {seq}");
            let h = board_record_hash(seq, &prev, &re_canon);
            hashes.push(encode_hex(&h));
            prev = h;
        }
        // Check exact decoded variants for pinned literals.
        assert!(matches!(
            BoardWalEvent::from_value(&parse_strict_json(call_refused_lit).unwrap()).unwrap(),
            BoardWalEvent::Call {
                result: CallResultRecord::Refused { error: BoardErrorCode::TooLarge },
                ..
            }
        ));
        assert!(matches!(
            BoardWalEvent::from_value(&parse_strict_json(close_lit).unwrap()).unwrap(),
            BoardWalEvent::Close { reason: CloseReason::Normal }
        ));
        // Pin exact SHA-256 chain hash for seq 0 (`open_lit`) and seq 6 (`close_lit`) against
        // independent length-prefixed SHA-256 derivation.
        let expected_h0 = sha256_length_prefixed(&[
            b"rsc-board/1",
            &0u64.to_le_bytes(),
            &BOARD_GENESIS_PREV_HASH,
            open_lit.as_bytes(),
        ]);
        assert_eq!(hashes[0], encode_hex(&expected_h0));
        assert_ne!(hashes[0], hashes[6]);
        // Request header hex exceeding MAX_BOARD_HEADER_BYTES must be rejected at decode time.
        let big_req_hex = "61".repeat(MAX_BOARD_HEADER_BYTES + 1);
        let bad_call = format!(
            r#"{{"member":"neon","n":0,"op":"call","reply":null,"request":{{"header_hex":"{big_req_hex}"}},"result":{{"error":"invalid","kind":"refused"}}}}"#
        );
        assert!(BoardWalEvent::from_value(&parse_strict_json(&bad_call).unwrap()).is_err());
    }

    /// The strict decoder's reading of a whole WAL line, or `None` if it rejects the line.
    fn strict(line: &[u8]) -> Option<(u64, [u8; 32], [u8; 32], String, BoardWalEvent)> {
        let text = std::str::from_utf8(line).ok()?.strip_suffix('\n')?;
        let v = parse_strict_json(text).ok()?;
        let o = v.as_object().filter(|o| o.len() == 4)?;
        let hex = |k: &str| o.get(k).and_then(Value::as_str).and_then(decode_hex_32);
        let ev = o.get("ev")?;
        let canonical = to_canonical_json(&v).ok()? == text;
        canonical.then_some(())?;
        Some((
            o.get("seq")?.as_u64()?,
            hex("prev")?,
            hex("hash")?,
            to_canonical_json(ev).ok()?,
            BoardWalEvent::from_value(ev).ok()?,
        ))
    }

    /// Accepting is exact: whatever the fast decoder takes, the strict one reads the same.
    /// Returns whether it took the line.
    fn check_fast_path(line: &[u8]) -> bool {
        let Some(fast) = decode_canonical_call(line) else {
            return false;
        };
        let shown = String::from_utf8_lossy(line);
        let strict = strict(line)
            .unwrap_or_else(|| panic!("fast_path_unsound: strict decoder rejects {shown}"));
        assert_eq!(
            (fast.seq, fast.prev, fast.hash, fast.ev, fast.event),
            (strict.0, strict.1, strict.2, strict.3.as_str(), strict.4),
            "fast_path_unsound: decoders disagree on {shown}"
        );
        true
    }

    fn wal_line(seq: u64, ev: &BoardWalEvent) -> Vec<u8> {
        let env = serde_json::json!({
            "seq": seq, "prev": "0a".repeat(32), "hash": "f9".repeat(32), "ev": ev.to_value(),
        });
        (to_canonical_json(&env).unwrap() + "\n").into_bytes()
    }

    fn every_kind_of_call() -> Vec<Vec<u8>> {
        let blob = |b: u8, bytes| BlobRef { sha256: [b; 32], bytes };
        let frame = |hex: &str, body| FrameRecord { header_hex: hex.to_owned(), body };
        let mut results = vec![
            CallResultRecord::Fresh { channel: "neon".into(), key: 0 },
            CallResultRecord::Retry { channel: "a_9".into(), key: u64::MAX },
            CallResultRecord::Read { after: 10, count: 512 },
            CallResultRecord::Get { local_index: 7 },
        ];
        for code in ["invalid", "unavailable", "post_denied", "conflict", "too_large", "exhausted"] {
            results.push(CallResultRecord::Refused { error: BoardErrorCode::parse(code).unwrap() });
        }
        let mut lines = Vec::new();
        for (k, result) in results.into_iter().enumerate() {
            for (request, reply) in [
                (frame("7b7d0a", None), Some(frame("00ff", None))),
                (frame("", Some(blob(1, 1))), Some(frame("ab", Some(blob(0xfe, 131_072))))),
                (frame(&"6a".repeat(MAX_BOARD_HEADER_BYTES), Some(blob(2, 65_536))), None),
            ] {
                let (member, n) = ("m".repeat(1 + k), k as u64);
                let ev = BoardWalEvent::Call { member, n, request, reply, result: result.clone() };
                lines.push(wal_line([0, 9, 10, u64::MAX][k % 4], &ev));
            }
        }
        lines
    }

    #[test]
    fn fast_decoder_takes_every_call_the_writer_makes_and_nothing_the_strict_one_rejects() {
        for line in every_kind_of_call() {
            assert!(
                check_fast_path(&line),
                "a record in the writer's own form was left to the slow path: {}",
                String::from_utf8_lossy(&line)
            );
        }
        // Every other event kind is left to the strict decoder.
        let close = wal_line(3, &BoardWalEvent::Close { reason: CloseReason::Normal });
        assert!(strict(&close).is_some() && !check_fast_path(&close));

        // Spellings that JSON allows, or nearly allows, but the writer never uses.
        let base = r#"{"ev":{"member":"neon","n":3,"op":"call","reply":{"header_hex":"ab"},"request":{"body":{"bytes":5,"sha256":"SHA"},"header_hex":"cd"},"result":{"after":1,"count":2,"kind":"read"}},"hash":"SHA","prev":"SHA","seq":12}
"#
        .replace("SHA", &"0f".repeat(32));
        assert!(check_fast_path(base.as_bytes()));
        for (from, to) in [
            (r#""n":3"#, r#""n":03"#),
            (r#""n":3"#, r#""n":-3"#),
            (r#""n":3"#, r#""n":3.0"#),
            (r#""n":3"#, r#""n":3e0"#),
            (r#""n":3"#, r#""n":"3""#),
            (r#""n":3"#, r#""n":18446744073709551616"#),
            (r#""n":3"#, r#""n": 3"#),
            (r#""n":3"#, r#""n":3,"n":3"#),
            (r#""n":3"#, r#""n":3,"\u006e":3"#),
            (r#""member":"neon","n":3"#, r#""n":3,"member":"neon""#),
            (r#""neon""#, r#""n\u0065on""#),
            (r#""neon""#, r#""Neon""#),
            (r#""neon""#, r#""""#),
            (r#""neon""#, r#""n\ud800n""#),
            (r#""neon""#, r#"null"#),
            (r#""op":"call""#, r#""op":"cal\u006c""#),
            (r#"{"header_hex":"ab"}"#, r#"{"header_hex":"AB"}"#),
            (r#"{"header_hex":"ab"}"#, r#"{"header_hex":"abc"}"#),
            (r#"{"header_hex":"ab"}"#, r#"{"header_hex":"g0"}"#),
            (r#"{"header_hex":"ab"}"#, r#"{"header_hex":"\u0061b"}"#),
            (r#"{"header_hex":"ab"}"#, r#"{"header_hex":"ab","header_hex":"ab"}"#),
            (r#"{"header_hex":"ab"}"#, r#"{}"#),
            (r#"{"header_hex":"ab"}"#, r#"[]"#),
            (r#"{"header_hex":"ab"}"#, r#"true"#),
            (r#""bytes":5"#, r#""bytes":0"#),
            (r#""bytes":5"#, r#""bytes":131073"#),
            (r#""kind":"read""#, r#""kind":"get""#),
            (r#""kind":"read""#, r#""kind":"read","x":1"#),
            (r#""after":1,"#, ""),
            (r#""seq":12}"#, r#""seq":012}"#),
            (r#""seq":12}"#, r#""seq":12,"x":1}"#),
            (r#""seq":12}"#, r#""seq":12} "#),
            (r#""seq":12}"#, "\"seq\":12}\r"),
            (r#"{"ev":"#, r#" {"ev":"#),
            (r#"{"ev":"#, "\u{feff}{\"ev\":"),
        ] {
            assert!(base.contains(from), "{from}");
            let line = base.replacen(from, to, 1);
            assert!(!check_fast_path(line.as_bytes()), "fast_path_unsound: took {line}");
        }
        assert!(!check_fast_path(base.trim_end().as_bytes()), "no final newline");
        assert!(!check_fast_path((base.clone() + "\n").as_bytes()));
        for (max, field) in [(MAX_BOARD_HEADER_BYTES, r#""header_hex":"cd""#), (MAX_BOARD_REPLY_BYTES as usize, r#""header_hex":"ab""#)] {
            for (len, fits) in [(max, true), (max + 1, false)] {
                let line = base.replacen(field, &format!(r#""header_hex":"{}""#, "00".repeat(len)), 1);
                assert_eq!(check_fast_path(line.as_bytes()), fits, "{field} of {len} bytes");
                assert_eq!(strict(line.as_bytes()).is_some(), fits, "{field} of {len} bytes");
            }
        }
    }

    #[test]
    fn fast_decoder_agrees_with_the_strict_one_on_every_small_edit() {
        // Every one-byte replacement, insertion and deletion, with the bytes that matter to JSON.
        let bytes = b"\"\\{}[]:, \t\n\r0129afgAFuntl_-+.eE/\x00\x1f\x7f\x80\xc3\xff";
        let (mut taken, mut strict_only) = (0u64, 0u64);
        let mut check = |line: &[u8]| {
            if check_fast_path(line) {
                taken += 1;
            } else if let Some((.., BoardWalEvent::Call { member, result, .. })) = strict(line) {
                let channel = match &result {
                    CallResultRecord::Fresh { channel, .. }
                    | CallResultRecord::Retry { channel, .. } => channel,
                    _ => &member,
                };
                // Replay rejects a record with any other name.
                strict_only += u64::from(is_valid_board_name(&member) && is_valid_board_name(channel));
            }
        };
        // The third frame of each kind has a 1 KiB header; the first two cover every field.
        for line in every_kind_of_call().iter().filter(|l| l.len() < 1024) {
            for at in 0..line.len() {
                let mut edit = line.clone();
                edit.remove(at);
                check(&edit);
                for &b in bytes {
                    let mut edit = line.clone();
                    edit[at] = b;
                    check(&edit);
                    edit = line.clone();
                    edit.insert(at, b);
                    check(&edit);
                }
            }
        }
        assert!(taken > 10_000, "edits within a field must still be taken: {taken}");
        assert_eq!(strict_only, 0, "valid records with ordinary names were left to the slow path");
    }

    #[test]
    fn direct_read_reply_encoder_matches_the_tree_encoder() {
        let names = ["a", "neon", "z_9", "needs \"escaping\"\n\u{1f}\u{e9}", ""];
        for count in [0usize, 1, 2, 9, 10, 11, 512, 1024, 1025] {
            let entries: Vec<ReadEntryJson> = (0..count)
                .map(|k| ReadEntryJson {
                    i: [k as u64 + 1, u64::MAX, 0][k % 3],
                    from: names[k % names.len()],
                    channel: names[(k / 2) % names.len()],
                    bytes: (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (k % 64),
                    sha256: [(k * 37) as u8; 32],
                })
                .collect();
            for write in [vec![], vec!["neon"], names.to_vec()] {
                let tree = serde_json::json!({
                    "ok": true, "bytes": 0u64, "turn": count as u64, "write": write,
                    "entries": entries.iter().map(|e| serde_json::json!({
                        "i": e.i, "from": e.from, "channel": e.channel, "bytes": e.bytes,
                        "sha256": encode_hex(&e.sha256),
                    })).collect::<Vec<_>>(),
                });
                let direct = encode_read_header(count as u64, &write, &entries);
                match to_canonical_json(&tree) {
                    Ok(expected) => assert_eq!(direct.unwrap(), expected, "{count} entries"),
                    Err(_) => assert!(direct.is_err(), "{count} entries exceed the array bound"),
                }
            }
        }
    }
}
