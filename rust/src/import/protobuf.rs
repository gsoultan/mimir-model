use crate::bytes::arr;
use crate::error::{bail, Result};

/// The payload of a field in the wire format of protocol buffers.
#[derive(Clone, Copy)]
enum Payload<'a> {
    Varint(u64),
    Fixed64([u8; 8]),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

/// A field of a message.
#[derive(Clone, Copy)]
pub(super) struct Field<'a> {
    pub number: u64,
    payload: Payload<'a>,
}

/// The fields of a message. Nothing follows a malformed one.
pub(super) struct Fields<'a>(pub &'a [u8]);

fn varint(b: &mut &[u8]) -> Result<u64> {
    let mut v = 0;
    for (i, byte) in b.iter().enumerate().take(10) {
        let bits = u64::from(byte & 0x7F);
        if i == 9 && *byte > 1 {
            break; // beyond 64 bits
        }
        v |= bits << (7 * i);
        if byte & 0x80 == 0 {
            *b = b.get(i + 1..).unwrap_or(&[]);
            return Ok(v);
        }
    }
    bail!(BadSource, "protobuf: a bad varint")
}

impl<'a> Fields<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let split = usize::try_from(n)
            .ok()
            .and_then(|n| self.0.split_at_checked(n));
        let Some((taken, rest)) = split else {
            bail!(BadSource, "protobuf: a field past the end of its message");
        };
        self.0 = rest;
        Ok(taken)
    }

    fn field(&mut self) -> Result<Field<'a>> {
        let key = varint(&mut self.0)?;
        let number = key >> 3;
        let payload = match key & 7 {
            _ if number == 0 => bail!(BadSource, "protobuf: field number 0"),
            0 => Payload::Varint(varint(&mut self.0)?),
            1 => Payload::Fixed64(arr(self.take(8)?, 0)),
            2 => {
                let n = varint(&mut self.0)?;
                Payload::Bytes(self.take(n)?)
            }
            5 => Payload::Fixed32(arr(self.take(4)?, 0)),
            wire => bail!(BadSource, "protobuf: field {number} of wire type {wire}"),
        };
        Ok(Field { number, payload })
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<Field<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let field = self.field();
        if field.is_err() {
            self.0 = &[];
        }
        Some(field)
    }
}

impl<'a> Field<'a> {
    fn fail<T>(&self, want: &str) -> Result<T> {
        bail!(BadSource, "protobuf: field {} is not {want}", self.number)
    }

    pub fn int(&self) -> Result<i64> {
        match self.payload {
            Payload::Varint(v) => Ok(v as i64),
            _ => self.fail("an integer"),
        }
    }

    pub fn bytes(&self) -> Result<&'a [u8]> {
        match self.payload {
            Payload::Bytes(b) => Ok(b),
            _ => self.fail("a string or a message"),
        }
    }

    pub fn message(&self) -> Result<Fields<'a>> {
        self.bytes().map(Fields)
    }

    pub fn str(&self) -> Result<&'a str> {
        match std::str::from_utf8(self.bytes()?) {
            Ok(s) => Ok(s),
            Err(_) => self.fail("UTF-8"),
        }
    }

    pub fn float(&self) -> Result<f32> {
        match self.payload {
            Payload::Fixed32(b) => Ok(f32::from_le_bytes(b)),
            Payload::Bytes(b) if b.len() == 4 => Ok(f32::from_le_bytes(arr(b, 0))),
            _ => self.fail("a float"),
        }
    }

    /// Appends the integers of a repeated field, packed or not.
    pub fn ints(&self, to: &mut Vec<i64>) -> Result<()> {
        match self.payload {
            Payload::Varint(v) => to.push(v as i64),
            Payload::Bytes(mut b) => {
                while !b.is_empty() {
                    to.push(varint(&mut b)? as i64);
                }
            }
            _ => return self.fail("a list of integers"),
        }
        Ok(())
    }

    pub fn floats(&self, to: &mut Vec<f32>) -> Result<()> {
        match self.payload {
            Payload::Fixed32(b) => to.push(f32::from_le_bytes(b)),
            Payload::Bytes(b) if b.len() % 4 == 0 => {
                to.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(arr(c, 0))));
            }
            _ => return self.fail("a list of floats"),
        }
        Ok(())
    }

    pub fn doubles(&self, to: &mut Vec<f64>) -> Result<()> {
        match self.payload {
            Payload::Fixed64(b) => to.push(f64::from_le_bytes(b)),
            Payload::Bytes(b) if b.len() % 8 == 0 => {
                to.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(arr(c, 0))));
            }
            _ => return self.fail("a list of doubles"),
        }
        Ok(())
    }
}
