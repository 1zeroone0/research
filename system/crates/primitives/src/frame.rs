//! Bounded JSON-line and `<json header>\n<exact bytes>` wire framing and content-addressed job hashing.

use crate::{
    constants::{MAX_JOB_PAYLOAD_BYTES, MAX_JSON_LINE_BYTES},
    hash::sha256_length_prefixed,
    io::{invalid_data_error, io_error},
};
use serde_json::Value;
use std::io::{self, BufRead, BufReader, Read, Write};

/// Reads a single newline-terminated JSON object bounded by `MAX_JSON_LINE_BYTES`.
pub fn read_json_line(r: &mut impl BufRead) -> io::Result<Value> {
    let mut line = String::new();
    Read::take(&mut *r, MAX_JSON_LINE_BYTES).read_line(&mut line)?;
    if !line.ends_with('\n') {
        return Err(io_error("header line too long or connection closed early"));
    }
    serde_json::from_str(&line).map_err(io::Error::from)
}

/// Writes a framed payload (`<json header>\n<raw body>`) and flushes.
pub fn write_frame(mut out: impl Write, head: &Value, body: &[u8]) -> io::Result<()> {
    writeln!(out, "{head}")?;
    out.write_all(body)?;
    out.flush()
}

fn read_frame_from_bufread(
    reader: &mut impl BufRead,
    max_bytes: u64,
) -> io::Result<(Value, Vec<u8>)> {
    let head = read_json_line(reader)?;
    let n = head["bytes"].as_u64().ok_or_else(|| io_error("no size"))?;
    if n > max_bytes {
        return Err(io_error(format!(
            "payload {n} bytes exceeds limit {max_bytes} bytes ({} MB)",
            max_bytes >> 20
        )));
    }
    let n_usize = usize::try_from(n).map_err(|_| io_error("payload size overflows usize"))?;
    let mut body = Vec::with_capacity(n_usize.min(1 << 20));
    let read_n = reader.take(n).read_to_end(&mut body)? as u64;
    if read_n != n {
        return Err(io_error("connection closed early"));
    }
    assert_eq!(body.len() as u64, n);
    Ok((head, body))
}

/// Reads a framed payload checking `head["bytes"] <= max_bytes` BEFORE allocating,
/// capping initial vector capacity at 1 MiB to prevent OOM from forged headers.
pub fn read_frame_bounded(r: impl Read, max_bytes: u64) -> io::Result<(Value, Vec<u8>)> {
    let mut reader = BufReader::new(r);
    read_frame_from_bufread(&mut reader, max_bytes)
}

/// Reads a single complete framed payload and rejects any trailing bytes after the declared body.
pub fn read_frame_bounded_exact(r: impl Read, max_bytes: u64) -> io::Result<(Value, Vec<u8>)> {
    let mut reader = BufReader::new(r);
    let (head, body) = read_frame_from_bufread(&mut reader, max_bytes)?;
    let mut extra = [0u8; 1];
    loop {
        match reader.read(&mut extra) {
            Ok(0) => return Ok((head, body)),
            Ok(_) => return Err(invalid_data_error("trailing bytes after frame")),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Reads a framed job bounded by `MAX_JOB_PAYLOAD_BYTES`.
pub fn read_frame(r: impl Read) -> io::Result<(Value, Vec<u8>)> {
    read_frame_bounded(r, MAX_JOB_PAYLOAD_BYTES)
}

/// Content-addressed job identity: identical args, again counter, and body map to one hash.
pub fn job_content_hash(head: &Value, body: &[u8]) -> [u8; 32] {
    sha256_length_prefixed(&[
        head["args"].to_string().as_bytes(),
        head["again"].to_string().as_bytes(),
        body,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn frame_round_trip_and_bounds_check() {
        let mut wire = Vec::new();
        let head = json!({"args": ["base", "run.py"], "again": 0, "bytes": 5});
        write_frame(&mut wire, &head, b"hello").unwrap();

        let (got_head, got_body) = read_frame(&wire[..]).unwrap();
        assert_eq!(got_head, head);
        assert_eq!(got_body, b"hello");

        // Rejects payload larger than max_bytes before allocating.
        let huge_head = json!({"bytes": 999_999_999u64});
        let mut huge_wire = Vec::new();
        writeln!(&mut huge_wire, "{huge_head}").unwrap();
        assert!(read_frame_bounded(&huge_wire[..], 1024).is_err());

        // Rejects truncated body.
        assert!(read_frame(&wire[..wire.len() - 1]).is_err());

        // Exact frame reader accepts exact payload and rejects any trailing bytes.
        let (exact_head, exact_body) = read_frame_bounded_exact(&wire[..], 1024).unwrap();
        assert_eq!(exact_head, head);
        assert_eq!(exact_body, b"hello");
        let mut with_trailing = wire.clone();
        with_trailing.extend_from_slice(b"X");
        let err = read_frame_bounded_exact(&with_trailing[..], 1024).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Content hash sensitivity.
        let h1 = job_content_hash(&head, b"hello");
        let h2 = job_content_hash(&head, b"hell!");
        assert_ne!(h1, h2);
    }
}
