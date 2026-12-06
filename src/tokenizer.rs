//! The pieces of a SentencePiece model (`tokenizer.model`), read when the model loads, so that
//! no part of the model is built into PoodPim (its code is MIT, the model isn't).
//!
//! The file is a protobuf `ModelProto`. Only its field 1 (`pieces`, repeated) is read, and of
//! each `SentencePiece` only field 1 (`piece`, the text) and field 3 (`type`). Everything else
//! is skipped by its wire type.

use anyhow::{Result, anyhow, bail};

/// SentencePiece types whose text isn't text: UNKNOWN (2), CONTROL (3), UNUSED (5).
const NOT_TEXT: [u64; 3] = [2, 3, 5];

/// The pieces in id order; pieces that aren't text (`<unk>`, `<s>`, `</s>`) are "".
pub fn read_pieces(bytes: &[u8]) -> Result<Vec<String>> {
    let mut pieces = Vec::new();
    let mut r = Reader { buf: bytes, pos: 0 };
    while !r.done() {
        let (field, wire) = r.key()?;
        if field == 1 && wire == 2 {
            pieces.push(read_piece(r.bytes()?)?);
        } else {
            r.skip(wire)?;
        }
    }
    if pieces.is_empty() {
        bail!("no pieces in the tokenizer model");
    }
    Ok(pieces)
}

fn read_piece(bytes: &[u8]) -> Result<String> {
    let mut r = Reader { buf: bytes, pos: 0 };
    let (mut text, mut kind) = (String::new(), 1u64);
    while !r.done() {
        match r.key()? {
            (1, 2) => text = String::from_utf8(r.bytes()?.to_vec()).map_err(|_| anyhow!("a tokenizer piece isn't UTF-8"))?,
            (3, 0) => kind = r.varint()?,
            (_, wire) => r.skip(wire)?,
        }
    }
    Ok(if NOT_TEXT.contains(&kind) { String::new() } else { text })
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn done(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).ok_or_else(|| anyhow!("tokenizer model cut short"))?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("tokenizer model: a number is too long")
    }

    /// A field's number and wire type.
    fn key(&mut self) -> Result<(u64, u64)> {
        let k = self.varint()?;
        Ok((k >> 3, k & 7))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or_else(|| anyhow!("tokenizer model cut short"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// A length-delimited field's bytes.
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.varint()? as usize;
        self.take(n)
    }

    fn skip(&mut self, wire: u64) -> Result<()> {
        match wire {
            0 => self.varint().map(drop),
            1 => self.take(8).map(drop),
            2 => self.bytes().map(drop),
            5 => self.take(4).map(drop),
            _ => bail!("tokenizer model: unsupported wire type {wire}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A protobuf length-delimited field (bodies under 128 bytes).
    fn field(n: u8, body: &[u8]) -> Vec<u8> {
        let mut v = vec![(n << 3) | 2, body.len() as u8];
        v.extend_from_slice(body);
        v
    }

    /// A ModelProto `pieces` entry: piece text, score 1.0 (fixed32), type (varint).
    fn piece(text: &str, kind: u8) -> Vec<u8> {
        let mut p = field(1, text.as_bytes());
        p.extend_from_slice(&[(2 << 3) | 5, 0, 0, 0x80, 0x3f]);
        p.extend_from_slice(&[3 << 3, kind]);
        field(1, &p)
    }

    #[test]
    fn reads_pieces_in_order_and_skips_the_rest() {
        let mut model = piece("<unk>", 2);
        model.extend(piece("\u{2581}\u{0E17}\u{0E35}\u{0E48}", 1));
        model.extend(field(2, &[0x08, 0x96, 0x01])); // trainer_spec, skipped whole
        model.extend(piece("ab", 1));
        assert_eq!(read_pieces(&model).unwrap(), ["", "\u{2581}\u{0E17}\u{0E35}\u{0E48}", "ab"]);
    }

    #[test]
    fn a_cut_short_file_is_an_error() {
        let model = piece("abc", 1);
        assert!(read_pieces(&model[..model.len() - 2]).is_err());
        assert!(read_pieces(&[]).is_err());
    }

    /// The model's pieces equal SentencePiece's (`id_to_piece`, "" for unknown, control and
    /// unused): the SHA-256 of all of them joined by "\n" (plan, Task 2 step 1).
    #[test]
    #[ignore = "needs the OpenThai2.1 model files (POODPIM_OT21_DIR)"]
    fn reads_the_openthai21_tokenizer() {
        use sha2::{Digest, Sha256};
        let dir = std::env::var_os("POODPIM_OT21_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/TEN-SSD/Mac-Offload/asr-eval/models/openthai2.1-edge".into());
        let pieces = read_pieces(&std::fs::read(dir.join("tokenizer.model")).unwrap()).unwrap();
        assert_eq!(pieces.len(), 2048);
        assert_eq!(pieces[0], "");
        assert_eq!(pieces[1], "\u{0E35}\u{0E48}");
        assert_eq!(pieces[6], "\u{0E17}\u{0E35}\u{0E48}");
        let sha: String = Sha256::digest(pieces.join("\n").as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(sha, "9cbef0229906d578166bc5f980176807317fd6f43a0eb45eba323e0e74a3a40d");
    }
}
