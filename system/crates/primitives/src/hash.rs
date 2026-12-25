//! Domain-separated SHA-256 hashing and lowercase hexadecimal codecs.

use sha2::{Digest, Sha256 as PortableSha256};
use std::io::{self, Read};

/// Incremental SHA-256 for bulk hashing. `sha2` uses SHA-NI on x86, but on Apple Silicon it is
/// software only (its `asm` feature would add a C build dependency), so macOS uses CommonCrypto.
/// Both compute the same function; `sha256_backend_matches_sha2` holds them to it.
pub struct Sha256(backend::State);

impl Sha256 {
    pub fn new() -> Self {
        Self(backend::new())
    }

    pub fn update(&mut self, bytes: &[u8]) {
        backend::update(&mut self.0, bytes);
    }

    pub fn finalize(self) -> [u8; 32] {
        backend::finalize(self.0)
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize()
}

#[cfg(not(target_os = "macos"))]
mod backend {
    use sha2::Digest;
    pub type State = sha2::Sha256;

    pub fn new() -> State {
        State::new()
    }
    pub fn update(state: &mut State, bytes: &[u8]) {
        Digest::update(state, bytes);
    }
    pub fn finalize(state: State) -> [u8; 32] {
        state.finalize().into()
    }
}

#[cfg(target_os = "macos")]
mod backend {
    use std::ffi::{c_int, c_void};

    /// `CC_SHA256_CTX` of `<CommonCrypto/CommonDigest.h>`, in libSystem, which is always linked.
    #[repr(C)]
    pub struct State {
        count: [u32; 2],
        hash: [u32; 8],
        wbuf: [u32; 16],
    }

    extern "C" {
        fn CC_SHA256_Init(c: *mut State) -> c_int;
        fn CC_SHA256_Update(c: *mut State, data: *const c_void, len: u32) -> c_int;
        fn CC_SHA256_Final(md: *mut u8, c: *mut State) -> c_int;
    }

    pub fn new() -> State {
        let mut state = State {
            count: [0; 2],
            hash: [0; 8],
            wbuf: [0; 16],
        };
        // SAFETY: `state` is a valid, exclusively owned CC_SHA256_CTX.
        unsafe { CC_SHA256_Init(&mut state) };
        state
    }

    pub fn update(state: &mut State, bytes: &[u8]) {
        // The length parameter is 32 bits wide.
        for part in bytes.chunks(1 << 30) {
            // SAFETY: `state` was initialized by `new`; `part` is valid for `part.len()` bytes.
            unsafe { CC_SHA256_Update(state, part.as_ptr().cast(), part.len() as u32) };
        }
    }

    pub fn finalize(mut state: State) -> [u8; 32] {
        let mut out = [0u8; 32];
        // SAFETY: `state` was initialized by `new`; `out` holds the 32 bytes that are written.
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), &mut state) };
        out
    }
}

/// Hashes all that `r` yields.
pub fn sha256_reader(mut r: impl Read) -> io::Result<[u8; 32]> {
    let (mut hasher, mut buf) = (PortableSha256::new(), vec![0; 1 << 20]);
    loop {
        match r.read(&mut buf) {
            Ok(0) => return Ok(hasher.finalize().into()),
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Hashes an ordered sequence of byte slices using explicit u64-LE length prefixing
/// so part boundaries are cryptographically unambiguous.
pub fn sha256_length_prefixed(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize()
}

/// Encodes raw bytes as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    // Arithmetic instead of a table, so that the compiler can vectorize the loop.
    let digit = |n: u8| n + if n < 10 { b'0' } else { b'a' - 10 };
    let mut out = vec![0u8; bytes.len() * 2];
    for (pair, &b) in out.chunks_exact_mut(2).zip(bytes) {
        pair[0] = digit(b >> 4);
        pair[1] = digit(b & 0x0f);
    }
    String::from_utf8(out).expect("hex digits are ASCII")
}

/// Whether `hex` is exactly `encode_hex(bytes)`, without building it.
pub fn hex_encodes(hex: &str, bytes: &[u8]) -> bool {
    let digit = |n: u8| n + if n < 10 { b'0' } else { b'a' - 10 };
    // No early exit, so that the compiler can vectorize the comparison.
    hex.len() == bytes.len() * 2
        && hex.as_bytes().chunks_exact(2).zip(bytes).fold(true, |same, (pair, &b)| {
            same & (pair[0] == digit(b >> 4)) & (pair[1] == digit(b & 0x0f))
        })
}

/// Decodes a 64-character lowercase hexadecimal SHA-256 digest into 32 bytes.
pub fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = s.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_length_prefixed_separates_boundaries_and_round_trips_hex() {
        let h1 = sha256_length_prefixed(&[b"ab", b"c"]);
        let h2 = sha256_length_prefixed(&[b"a", b"bc"]);
        assert_ne!(h1, h2);

        let encoded = encode_hex(&h1);
        assert_eq!(encoded.len(), 64);
        assert_eq!(decode_hex_32(&encoded), Some(h1));
        assert_eq!(decode_hex_32(&encoded.to_ascii_uppercase()), None);
        assert_eq!(decode_hex_32("short"), None);

        let every_byte: Vec<u8> = (0..=255).collect();
        let slow: String = every_byte.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(encode_hex(&every_byte), slow);
        assert!(hex_encodes(&slow, &every_byte));
        assert!(!hex_encodes(&slow[2..], &every_byte));
        assert!(!hex_encodes(&slow.to_ascii_uppercase(), &every_byte));
        for at in 0..slow.len() {
            let mut wrong = slow.clone().into_bytes();
            wrong[at] = if wrong[at] == b'0' { b'1' } else { b'0' };
            assert!(!hex_encodes(std::str::from_utf8(&wrong).unwrap(), &every_byte), "digit {at}");
        }
    }

    #[test]
    fn sha256_backend_matches_sha2() {
        assert_eq!(
            encode_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let data: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for len in (0..300).chain([4095, 4096, 4097, 65_536, 200_000]) {
            let expected: [u8; 32] = PortableSha256::digest(&data[..len]).into();
            assert_eq!(sha256(&data[..len]), expected, "length {len}");
            // Split at every kind of offset within and across the 64-byte block.
            for cut in [0, 1, 55, 56, 63, 64, 65, len / 2] {
                let (a, b) = data[..len].split_at(cut.min(len));
                let mut hasher = Sha256::new();
                hasher.update(a);
                hasher.update(b);
                assert_eq!(hasher.finalize(), expected, "length {len} cut {cut}");
            }
        }
    }
}
