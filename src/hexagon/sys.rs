//! FastRPC through the system's `libcdsprpc.so`, which talks to the
//! `adsprpc` kernel driver: the compute DSP runs a process of ours, an
//! unsigned protection domain, which loads shared objects we write and runs
//! their functions.
//!
//! The library is public to apps (`/vendor/etc/public.libraries.txt`), but
//! SELinux decides which processes may reach the driver. Since Android 12,
//! apps and `adb shell` usually may not open its node themselves: the
//! library gets it from the vendor's DSP service (`IDspService`), for the
//! processes the vendor allows. Where none is allowed, every call fails.
//!
//! The library serves the DSP's requests for files, so the DSP loads shared
//! objects from the host's file system.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::Path,
    sync::OnceLock,
};

/// `CDSP_DOMAIN_ID`.
pub(super) const CDSP: u32 = 3;

/// `DSPRPC_GET_DSP_INFO`, a request of `remote_handle_control`.
const GET_DSP_INFO: u32 = 2;
/// `DSPRPC_CONTROL_UNSIGNED_MODULE`, a request of `remote_session_control`.
const CONTROL_UNSIGNED_MODULE: u32 = 2;
/// `RPCMEM_HEAP_ID_SYSTEM`.
const HEAP_SYSTEM: c_int = 25;
/// `RPCMEM_DEFAULT_FLAGS`: cached.
const RPCMEM_CACHED: u32 = 1;
/// `FASTRPC_MAP_FD`: a mapping in our process on the DSP, kept until
/// unmapped, which calls that pass the buffer use.
const MAP_FD: c_int = 2;

/// Attributes of the DSP, from `enum remote_dsp_attributes`.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(super) enum Attribute {
    DomainSupport = 0,
    UnsignedPd = 1,
    Hvx128 = 3,
    VtcmPage = 4,
    VtcmCount = 5,
    ArchVersion = 6,
    HmxDepth = 7,
    HmxSpatial = 8,
}

#[repr(C)]
struct Capability {
    domain: u32,
    attribute: u32,
    capability: u32,
}

#[repr(C)]
struct UnsignedModule {
    domain: c_int,
    enable: c_int,
}

/// A buffer argument of a remote call.
#[repr(C)]
#[derive(Clone, Copy)]
struct Buf {
    ptr: *const c_void,
    len: usize,
}

struct Library {
    handle_control: unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int,
    session_control: unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int,
    open: unsafe extern "C" fn(*const c_char, *mut u64) -> c_int,
    invoke: unsafe extern "C" fn(u64, u32, *mut Buf) -> c_int,
    close: unsafe extern "C" fn(u64) -> c_int,
    alloc: unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void),
    to_fd: unsafe extern "C" fn(*mut c_void) -> c_int,
    mmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int,
    munmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int,
    register: unsafe extern "C" fn(*mut c_void, c_int, c_int),
}

/// Loads the library, once.
fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| unsafe {
            let handle = libc::dlopen(c"libcdsprpc.so".as_ptr(), libc::RTLD_NOW);
            if handle.is_null() {
                return None;
            }
            // A function of the library, as the pointer type it is put in.
            fn function<F>(f: *mut c_void) -> F {
                assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
                unsafe { std::mem::transmute_copy(&f) }
            }
            let symbol = |name: &CStr| {
                let f = libc::dlsym(handle, name.as_ptr());
                (!f.is_null()).then_some(f)
            };
            Some(Library {
                handle_control: function(symbol(c"remote_handle_control")?),
                session_control: function(symbol(c"remote_session_control")?),
                open: function(symbol(c"remote_handle64_open")?),
                invoke: function(symbol(c"remote_handle64_invoke")?),
                close: function(symbol(c"remote_handle64_close")?),
                alloc: function(symbol(c"rpcmem_alloc")?),
                free: function(symbol(c"rpcmem_free")?),
                to_fd: function(symbol(c"rpcmem_to_fd")?),
                mmap: function(symbol(c"fastrpc_mmap")?),
                munmap: function(symbol(c"fastrpc_munmap")?),
                register: function(symbol(c"remote_register_buf")?),
            })
        })
        .as_ref()
}

pub(super) fn available() -> bool {
    library().is_some()
}

/// An attribute of the DSP of `domain`, if the library tells it.
pub(super) fn capability(domain: u32, attribute: Attribute) -> Option<u32> {
    let library = library()?;
    let mut cap = Capability {
        domain,
        attribute: attribute as u32,
        capability: 0,
    };
    let status = unsafe {
        (library.handle_control)(
            GET_DSP_INFO,
            &mut cap as *mut _ as *mut c_void,
            size_of::<Capability>() as u32,
        )
    };
    (status == 0).then_some(cap.capability)
}

/// Makes the process of this one on the compute DSP an unsigned protection
/// domain, which loads shared objects that no one signed. Before it starts,
/// with the first module or mapping.
fn unsigned() -> Result<(), i32> {
    static DONE: OnceLock<Result<(), i32>> = OnceLock::new();
    *DONE.get_or_init(|| {
        let library = library().ok_or(-1)?;
        let mut control = UnsignedModule {
            domain: CDSP as c_int,
            enable: 1,
        };
        let status = unsafe {
            (library.session_control)(
                CONTROL_UNSIGNED_MODULE,
                &mut control as *mut _ as *mut c_void,
                size_of::<UnsignedModule>() as u32,
            )
        };
        match status {
            0 => Ok(()),
            e => Err(e),
        }
    })
}

/// A shared object loaded on the compute DSP.
pub(super) struct Module(u64);

// Calls of a module may come from any thread, at once.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Loads the shared object at `path`, and opens it through its function
    /// `symbol(handle, scalars, args)`.
    pub fn open(path: &Path, symbol: &str) -> Result<Self, i32> {
        unsigned()?;
        let library = library().ok_or(-1)?;
        let uri = format!("file:///{}?{symbol}&_modver=1.0&_dom=cdsp", path.display());
        let uri = CString::new(uri).unwrap();
        let mut handle = 0;
        match unsafe { (library.open)(uri.as_ptr(), &mut handle) } {
            0 => Ok(Self(handle)),
            e => Err(e),
        }
    }

    /// Calls `method` with input buffers, then output buffers. Buffers in
    /// [`Shared`] memory are passed without copies.
    pub fn invoke(
        &self,
        method: u32,
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
    ) -> Result<(), i32> {
        let library = library().unwrap();
        // Empty slices point nowhere: the library takes them for memory.
        let buf = |ptr: *const u8, len: usize| Buf {
            ptr: if len == 0 {
                std::ptr::null()
            } else {
                ptr as *const c_void
            },
            len,
        };
        let mut args: Vec<Buf> = (inputs.iter().map(|b| buf(b.as_ptr(), b.len())))
            .chain(outputs.iter().map(|b| buf(b.as_ptr(), b.len())))
            .collect();
        let scalars =
            (method & 0x1f) << 24 | (inputs.len() as u32) << 16 | (outputs.len() as u32) << 8;
        match unsafe { (library.invoke)(self.0, scalars, args.as_mut_ptr()) } {
            0 => Ok(()),
            e => Err(e),
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let library = library().unwrap();
        unsafe { (library.close)(self.0) };
    }
}

/// Host memory that the DSP maps too. Its address there is what a module
/// sees when it is passed as an argument.
pub(super) struct Shared {
    pub ptr: *mut u8,
    pub size: usize,
    fd: c_int,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(size: usize) -> Result<Self, String> {
        unsigned().map_err(|e| format!("unsigned PD: {e:#x}"))?;
        let library = library().ok_or("no FastRPC")?;
        let size = size.max(1).next_multiple_of(4096);
        let ptr = unsafe { (library.alloc)(HEAP_SYSTEM, RPCMEM_CACHED, size as c_int) };
        if ptr.is_null() {
            return Err(format!("rpcmem_alloc of {size} bytes failed"));
        }
        let fd = unsafe { (library.to_fd)(ptr) };
        // Calls pass the buffer by its file, not copied.
        unsafe { (library.register)(ptr, size as c_int, fd) };
        let status = unsafe { (library.mmap)(CDSP as c_int, fd, ptr, 0, size, MAP_FD) };
        if status != 0 {
            unsafe { (library.free)(ptr) };
            return Err(format!("fastrpc_mmap of {size} bytes: {status:#x}"));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            size,
            fd,
        })
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let library = library().unwrap();
        unsafe {
            (library.munmap)(CDSP as c_int, self.fd, self.ptr as *mut c_void, self.size);
            (library.register)(self.ptr as *mut c_void, self.size as c_int, -1);
            (library.free)(self.ptr as *mut c_void);
        }
    }
}
