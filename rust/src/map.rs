//! Files as the operating system maps them into memory, read only as they
//! are used.
//!
//! This module contains `unsafe`, as do only `sha256_hw.rs` and `simd.rs`
//! besides: the calls that map a file, give advice on it and undo it, and the slice of what was
//! mapped. The slice covers what the system said it mapped and lives no
//! longer than the mapping.
//!
//! What cannot be ruled out here is that another program writes to the file
//! or cuts it short meanwhile; [`map`] says what that does. This crate's own
//! writers never change a file in place: they replace it, which leaves a
//! mapping of the old one as it was.

use crate::error::Result;
use std::fmt;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;

/// The bytes of a file, from [`map`].
pub struct Mapped(Bytes);

enum Bytes {
    #[cfg(any(all(unix, target_pointer_width = "64"), windows))]
    View(sys::View),
    Read(Vec<u8>),
}

/// Opens a file without reading it: the system reads what is looked at, when
/// it is first looked at, and shares the memory with every other process
/// that maps the file. This takes the same time for a file of any size.
/// Parse the result with [`File::parse`](crate::File::parse).
///
/// Where this is not possible, such as for a pipe or on a 32-bit system, it
/// reads the file as [`read`](crate::read) does.
///
/// # The file must stay as it is
///
/// Nobody may write to the file or shorten it while it is mapped; replacing
/// it by another, as this crate's writers do, is fine. On Windows the system
/// sees to that. Elsewhere nothing does: if the file is cut short, reading
/// the part that is gone ends the process with a signal (`SIGBUS`), as does
/// a disk that fails, and if it is written to, the bytes of the slice
/// change, which Rust does not allow for: anything may follow. Use
/// [`read`](crate::read) for a file that others may change.
pub fn map(path: impl AsRef<Path>) -> Result<Mapped> {
    let path = path.as_ref();
    #[cfg(any(all(unix, target_pointer_width = "64"), windows))]
    {
        let file = sys::open(path)?;
        let meta = file.metadata()?;
        // An empty file cannot be mapped.
        if meta.is_file() && meta.len() > 0 {
            let len = crate::bytes::to_usize(meta.len())?;
            return Ok(Mapped(Bytes::View(sys::View::new(file, len)?)));
        }
    }
    Ok(Mapped(Bytes::Read(crate::read(path)?)))
}

impl Mapped {
    /// Tells the system that all of the file is needed soon, so that it
    /// starts to read what it does not have in memory yet. That is faster
    /// than a read for each part when it is first used, unless only a little
    /// of the file is. It takes some time itself: about 60 ms for 800 MB on
    /// a disk, and 4 ms if the system has them in memory. On Windows it does
    /// nothing.
    pub fn prefetch(&self) {
        #[cfg(all(unix, target_pointer_width = "64"))]
        if let Bytes::View(view) = &self.0 {
            view.prefetch();
        }
    }
}

impl Deref for Mapped {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.0 {
            #[cfg(any(all(unix, target_pointer_width = "64"), windows))]
            Bytes::View(view) => view.bytes(),
            Bytes::Read(bytes) => bytes,
        }
    }
}

impl fmt::Debug for Mapped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Mapped({} bytes)", self.len())
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod sys {
    use super::{File, Path};
    use std::ffi::{c_int, c_void};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::ptr::{self, NonNull};

    // The same on Linux, macOS and the BSDs.
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    const MADV_WILLNEED: c_int = 3;

    extern "C" {
        // `off_t` has 64 bits on every 64-bit Unix.
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    pub(super) fn open(path: &Path) -> io::Result<File> {
        File::open(path)
    }

    pub(super) struct View {
        at: NonNull<u8>,
        len: usize,
    }

    // SAFETY: the memory is only read, and belongs to no thread.
    unsafe impl Send for View {}
    // SAFETY: as above.
    unsafe impl Sync for View {}

    impl View {
        /// Maps the first `len` bytes, which must not be none, of a file.
        pub fn new(file: File, len: usize) -> io::Result<View> {
            // SAFETY: with no address given, the system picks memory that is
            // not in use, so this changes nothing that Rust knows of. The
            // mapping outlives the file descriptor.
            let at = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            // MAP_FAILED is -1.
            match NonNull::new(at.cast::<u8>()) {
                Some(at) if at.as_ptr().addr() != usize::MAX => Ok(View { at, len }),
                _ => Err(io::Error::last_os_error()),
            }
        }

        pub fn prefetch(&self) {
            // Linux reads no more than this for one advice.
            const PART: usize = 128 << 10;
            for part in self.bytes().chunks(PART) {
                let at = part.as_ptr().cast_mut().cast();
                // SAFETY: the part is mapped and starts at a page, and the
                // advice changes no byte of it. If the system does not take
                // it, that costs time only.
                unsafe {
                    madvise(at, part.len(), MADV_WILLNEED);
                }
            }
        }

        pub fn bytes(&self) -> &[u8] {
            // SAFETY: `len` bytes are mapped at `at` until `self` is dropped,
            // and a mapping is never longer than `isize::MAX`. That they do
            // not change is what `map` asks of its caller.
            unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
        }
    }

    impl Drop for View {
        fn drop(&mut self) {
            // SAFETY: this is what `mmap` mapped, and no slice of it is left,
            // since each borrows `self`.
            unsafe {
                munmap(self.at.as_ptr().cast(), self.len);
            }
        }
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod sys {
    use super::{File, Path};
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
    use std::ptr::{self, NonNull};

    const PAGE_READONLY: u32 = 2;
    const FILE_MAP_READ: u32 = 4;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_DELETE: u32 = 4;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            file: RawHandle,
            attributes: *const c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> RawHandle;
        fn MapViewOfFile(
            mapping: RawHandle,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            len: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(at: *const c_void) -> i32;
    }

    /// Opens a file that nobody else can open for writing meanwhile.
    pub(super) fn open(path: &Path) -> io::Result<File> {
        File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
            .open(path)
    }

    pub(super) struct View {
        at: NonNull<u8>,
        len: usize,
        /// While it is open, nobody can write to it.
        _file: File,
    }

    // SAFETY: the memory is only read, and belongs to no thread.
    unsafe impl Send for View {}
    // SAFETY: as above.
    unsafe impl Sync for View {}

    impl View {
        /// Maps the first `len` bytes, which must not be none, of a file.
        pub fn new(file: File, len: usize) -> io::Result<View> {
            // SAFETY: the handle is open, and null stands for the defaults.
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: the handle is new and nobody else's. The view keeps
            // the mapping after it is closed.
            let mapping = unsafe { OwnedHandle::from_raw_handle(mapping) };
            // SAFETY: the system picks memory that is not in use.
            let at = unsafe { MapViewOfFile(mapping.as_raw_handle(), FILE_MAP_READ, 0, 0, len) };
            match NonNull::new(at.cast::<u8>()) {
                Some(at) => Ok(View {
                    at,
                    len,
                    _file: file,
                }),
                None => Err(io::Error::last_os_error()),
            }
        }

        pub fn bytes(&self) -> &[u8] {
            // SAFETY: `len` bytes are mapped at `at` until `self` is dropped,
            // and nobody can write to the file until then.
            unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
        }
    }

    impl Drop for View {
        fn drop(&mut self) {
            // SAFETY: this is what `MapViewOfFile` mapped, and no slice of it
            // is left, since each borrows `self`.
            unsafe {
                UnmapViewOfFile(self.at.as_ptr().cast());
            }
        }
    }
}
