//! Domain-separated SHA-256 hashing and lowercase hexadecimal codecs.

use sha2::{Digest, Sha256};
use std::io::{self, Read};

/// Hashes all that `r` yields.
pub fn sha256_reader(mut r: impl Read) -> io::Result<[u8; 32]> {
    let (mut hasher, mut buf) = (Sha256::new(), vec![0; 1 << 20]);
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
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

/// Encodes raw bytes as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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
    }
}
