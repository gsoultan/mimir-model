/// A message in the wire format of protocol buffers, being written: only
/// the types ONNX uses.
#[derive(Default)]
pub(super) struct Message(pub Vec<u8>);

impl Message {
    pub fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    fn tag(&mut self, field: u64, wire: u64) {
        self.varint(field << 3 | wire);
    }

    /// Negative values take ten bytes, as in proto3.
    pub fn int(mut self, field: u64, v: i64) -> Self {
        self.tag(field, 0);
        self.varint(v as u64);
        self
    }

    pub fn float(mut self, field: u64, v: f32) -> Self {
        self.tag(field, 5);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// Starts a field of `len` bytes, which the caller writes.
    pub fn start(&mut self, field: u64, len: u64) {
        self.tag(field, 2);
        self.varint(len);
    }

    fn bytes(mut self, field: u64, v: &[u8]) -> Self {
        self.start(field, v.len() as u64);
        self.0.extend_from_slice(v);
        self
    }

    pub fn str(self, field: u64, v: &str) -> Self {
        self.bytes(field, v.as_bytes())
    }

    pub fn message(self, field: u64, v: &Message) -> Self {
        self.bytes(field, &v.0)
    }

    /// A packed list of integers.
    pub fn ints(self, field: u64, v: impl IntoIterator<Item = i64>) -> Self {
        let v = v.into_iter();
        let mut packed = Message::default();
        v.for_each(|v| packed.varint(v as u64));
        self.message(field, &packed)
    }
}

// The attributes of a node.

fn attr(name: &str) -> Message {
    Message::default().str(1, name)
}

pub(super) fn int(name: &str, v: i64) -> Message {
    attr(name).int(3, v).int(20, 2)
}

pub(super) fn float(name: &str, v: f64) -> Message {
    attr(name).float(2, v as f32).int(20, 1)
}

pub(super) fn string(name: &str, v: &str) -> Message {
    attr(name).str(4, v).int(20, 3)
}

pub(super) fn ints(name: &str, v: impl IntoIterator<Item = i64>) -> Message {
    attr(name).ints(8, v).int(20, 7)
}
