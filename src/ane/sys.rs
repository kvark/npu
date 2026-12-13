//! The Neural Engine through the private `AppleNeuralEngine.framework`: the
//! `aned` daemon compiles MIL programs and runs them on IOSurfaces.
//!
//! Objective-C objects are reached through the runtime directly. Those kept
//! are retained, and every call that makes temporary ones runs in an
//! autorelease pool of its own.

use std::{
    ffi::{CStr, CString, OsStr, c_char, c_void},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr,
    sync::OnceLock,
};

type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_retain(object: Id) -> Id;
    fn objc_release(object: Id);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: *const c_void);
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: Id;
    static kIOSurfaceHeight: Id;
    static kIOSurfaceBytesPerElement: Id;
    static kIOSurfaceBytesPerRow: Id;
    static kIOSurfaceAllocSize: Id;
    static kIOSurfacePixelFormat: Id;
    fn IOSurfaceCreate(properties: Id) -> Id;
    fn IOSurfaceLock(surface: Id, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: Id, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(surface: Id) -> *mut u8;
}

/// Sends a message: `send!(Ret; receiver, "selector:", arg => Type, ..)`.
macro_rules! send {
    ($ret:ty; $obj:expr, $sel:literal $(, $arg:expr => $ty:ty)*) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f($obj, sel_registerName(concat!($sel, "\0").as_ptr() as *const c_char) $(, $arg)*)
    }};
}

/// `QOS_CLASS_USER_INITIATED`.
const QOS: u32 = 0x19;

/// The user's temporary directory, as the system gives it.
pub(crate) fn temporary() -> PathBuf {
    let mut buffer = [0u8; 1024];
    let length = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            buffer.as_mut_ptr() as *mut c_char,
            buffer.len(),
        )
    };
    assert!(
        length > 1 && length <= buffer.len(),
        "No temporary directory"
    );
    PathBuf::from(OsStr::from_bytes(&buffer[..length - 1]))
}

/// Loads the framework, once. Whether it is there, with a Neural Engine.
pub(super) fn available() -> bool {
    static LOADED: OnceLock<bool> = OnceLock::new();
    *LOADED.get_or_init(|| {
        let path =
            c"/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW) };
        let class = |name: &CStr| unsafe { objc_getClass(name.as_ptr()) };
        !handle.is_null()
            && !class(c"_ANEClient").is_null()
            && !class(c"_ANEDeviceInfo").is_null()
            && unsafe { send!(bool; class(c"_ANEDeviceInfo"), "hasANE") }
    })
}

/// What the framework tells of the Neural Engine.
pub(super) struct Info {
    /// The architecture, like `h15g`.
    pub architecture: String,
    pub cores: u32,
    /// The build of the system, whose compiler the programs go through.
    pub build: String,
    /// The chip, like `Apple M3`, or else the model of the device, like
    /// `iPhone14,6`.
    pub chip: String,
}

/// A string the kernel tells by name, if it has one.
fn sysctl(name: &CStr) -> Option<String> {
    let mut value = [0u8; 128];
    let mut size = value.len();
    let found = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            value.as_mut_ptr() as *mut c_void,
            &mut size,
            ptr::null_mut(),
            0,
        )
    } == 0;
    let value = CStr::from_bytes_until_nul(&value[..size]).ok()?;
    Some(value.to_string_lossy().into_owned()).filter(|v| found && !v.is_empty())
}

pub(super) fn info() -> Option<Info> {
    if !available() {
        return None;
    }
    let chip = sysctl(c"machdep.cpu.brand_string")
        .or_else(|| sysctl(c"hw.machine"))
        .unwrap_or_default();
    pooled(|| unsafe {
        let class = class(c"_ANEDeviceInfo");
        Some(Info {
            architecture: describe(send!(Id; class, "aneArchitectureType")),
            cores: send!(u32; class, "numANECores"),
            build: describe(send!(Id; class, "buildVersion")),
            chip,
        })
    })
}

/// Runs `f` in an autorelease pool.
fn pooled<T>(f: impl FnOnce() -> T) -> T {
    let pool = unsafe { objc_autoreleasePoolPush() };
    let result = f();
    unsafe { objc_autoreleasePoolPop(pool) };
    result
}

fn class(name: &CStr) -> Id {
    let class = unsafe { objc_getClass(name.as_ptr()) };
    assert!(!class.is_null(), "No class {name:?}");
    class
}

fn string(s: &str) -> Id {
    let s = CString::new(s).unwrap();
    unsafe { send!(Id; class(c"NSString"), "stringWithUTF8String:", s.as_ptr() => *const c_char) }
}

fn number(value: i64) -> Id {
    unsafe { send!(Id; class(c"NSNumber"), "numberWithLongLong:", value => i64) }
}

fn array(items: &[Id]) -> Id {
    unsafe {
        send!(Id; class(c"NSArray"), "arrayWithObjects:count:",
            items.as_ptr() => *const Id, items.len() => usize)
    }
}

fn dictionary(entries: &[(Id, Id)]) -> Id {
    let (keys, values): (Vec<Id>, Vec<Id>) = entries.iter().copied().unzip();
    unsafe {
        send!(Id; class(c"NSDictionary"), "dictionaryWithObjects:forKeys:count:",
            values.as_ptr() => *const Id, keys.as_ptr() => *const Id, keys.len() => usize)
    }
}

fn describe(object: Id) -> String {
    if object.is_null() {
        return "nil".to_string();
    }
    unsafe {
        let text = send!(Id; object, "description");
        let utf8 = send!(*const c_char; text, "UTF8String");
        CStr::from_ptr(utf8).to_string_lossy().into_owned()
    }
}

fn get(dict: Id, key: &str) -> Id {
    unsafe { send!(Id; dict, "objectForKey:", string(key) => Id) }
}

fn get_int(dict: Id, key: &str) -> usize {
    let value = get(dict, key);
    assert!(!value.is_null(), "No {key} in {}", describe(dict));
    unsafe { send!(i64; value, "longLongValue") as usize }
}

fn list(array: Id) -> Vec<Id> {
    unsafe {
        let count = send!(usize; array, "count");
        (0..count)
            .map(|i| send!(Id; array, "objectAtIndex:", i => usize))
            .collect()
    }
}

/// A retained object.
struct Object(Id);

impl Object {
    fn retain(object: Id) -> Self {
        assert!(!object.is_null());
        Self(unsafe { objc_retain(object) })
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        unsafe { objc_release(self.0) };
    }
}

/// Where the elements of a tensor are in its IOSurface: `fp16`, the last
/// three dimensions as channels, rows and columns, rows 64-byte aligned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub row_stride: usize,
    pub plane_stride: usize,
}

impl Layout {
    /// The layout `aned` gives a tensor of `shape`.
    pub fn of(shape: &[usize]) -> Self {
        assert!(!shape.is_empty() && shape.len() <= 3, "Shape {shape:?}");
        let dim = |back: usize| match shape.len().checked_sub(back) {
            Some(i) => shape[i],
            None => 1,
        };
        let (channels, height, width) = (dim(3), dim(2), dim(1));
        let row_stride = (width * 2).next_multiple_of(64);
        Self {
            channels,
            height,
            width,
            row_stride,
            plane_stride: height * row_stride,
        }
    }

    fn from_attributes(entry: Id) -> Self {
        let ty = describe(get(entry, "Type"));
        assert_eq!(ty, "Float16", "Input or output of type {ty}");
        for key in ["Batches", "Depth", "Interleave"] {
            assert_eq!(get_int(entry, key), 1, "{key} of {}", describe(entry));
        }
        Self {
            channels: get_int(entry, "Channels"),
            height: get_int(entry, "Height"),
            width: get_int(entry, "Width"),
            row_stride: get_int(entry, "RowStride"),
            plane_stride: get_int(entry, "PlaneStride"),
        }
    }

    pub fn size(&self) -> usize {
        self.channels * self.plane_stride
    }

    /// Byte offsets of the rows of the tensor, in order.
    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.channels).flat_map(move |c| {
            (0..self.height).map(move |h| c * self.plane_stride + h * self.row_stride)
        })
    }
}

/// Memory shared with the Neural Engine.
pub(super) struct Surface {
    surface: Id,
    object: Object,
    size: usize,
}

impl Surface {
    pub fn new(size: usize) -> Self {
        pooled(|| unsafe {
            let size = size.max(64) as i64;
            let properties = dictionary(&[
                (kIOSurfaceWidth, number(size)),
                (kIOSurfaceHeight, number(1)),
                (kIOSurfaceBytesPerElement, number(1)),
                (kIOSurfaceBytesPerRow, number(size)),
                (kIOSurfaceAllocSize, number(size)),
                (kIOSurfacePixelFormat, number(0)),
            ]);
            let surface = IOSurfaceCreate(properties);
            assert!(!surface.is_null(), "IOSurfaceCreate of {size} bytes failed");
            let object = Object::retain(send!(Id;
                class(c"_ANEIOSurfaceObject"), "objectWithIOSurface:", surface => Id));
            Self {
                surface,
                object,
                size: size as usize,
            }
        })
    }

    /// Accesses the bytes, while the surface is locked.
    pub fn access<T>(&self, f: impl FnOnce(&mut [u8]) -> T) -> T {
        unsafe {
            IOSurfaceLock(self.surface, 0, ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(self.surface);
            let result = f(std::slice::from_raw_parts_mut(base, self.size));
            IOSurfaceUnlock(self.surface, 0, ptr::null_mut());
            result
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { CFRelease(self.surface) };
    }
}

/// Surfaces bound to the inputs and outputs of a model, by index.
pub(super) struct Request(Object);

impl Request {
    pub fn new(inputs: &[&Surface], outputs: &[&Surface]) -> Self {
        let objects =
            |surfaces: &[&Surface]| array(&surfaces.iter().map(|s| s.object.0).collect::<Vec<_>>());
        let indices = |count: usize| array(&(0..count as i64).map(number).collect::<Vec<_>>());
        pooled(|| unsafe {
            Self(Object::retain(send!(Id; class(c"_ANERequest"),
                "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:",
                objects(inputs) => Id, indices(inputs.len()) => Id,
                objects(outputs) => Id, indices(outputs.len()) => Id,
                ptr::null_mut::<c_void>() => Id, ptr::null_mut::<c_void>() => Id,
                number(0) => Id)))
        })
    }
}

/// A compiled program, loaded on the Neural Engine.
pub(super) struct Model {
    client: Object,
    model: Object,
    options: Object,
    /// Names and layouts of the inputs and outputs, in the order requests
    /// bind them.
    pub inputs: Vec<(String, Layout)>,
    pub outputs: Vec<(String, Layout)>,
}

impl Model {
    /// Compiles the MIL program in `dir` (`model.mil`, with its weights in
    /// `weights/`), unless `aned` has it already, and loads it. Where it
    /// compiles, `prepare` runs first: `aned` keeps what it compiled, and
    /// loads that without the weights.
    ///
    /// `aned` keeps programs of an app by `identifier`, wherever their
    /// directory moves: iOS moves the app's own with every update.
    pub fn load(dir: &Path, identifier: &str, prepare: impl FnOnce()) -> Result<Self, String> {
        pooled(|| unsafe {
            let url = send!(Id; class(c"NSURL"), "fileURLWithPath:isDirectory:",
                string(dir.to_str().unwrap()) => Id, true => bool);
            let model = Object::retain(send!(Id; class(c"_ANEModel"),
                "modelAtURLWithSourceURL:sourceURL:key:cacheURLIdentifier:",
                url => Id, url => Id, string("npu") => Id, string(identifier) => Id));
            let client = send!(Id; class(c"_ANEClient"), "sharedConnection");
            if client.is_null() {
                return Err("No connection to aned".to_string());
            }
            let client = Object::retain(client);
            let mut error: Id = ptr::null_mut();
            if !send!(bool; client.0, "compiledModelExistsFor:", model.0 => Id) {
                // A compile cut short leaves what fails the next one.
                send!(bool; client.0, "purgeCompiledModel:", model.0 => Id);
                prepare();
                let options = dictionary(&[(string("kANEFModelType"), string("kANEFModelMIL"))]);
                if !send!(bool; client.0, "compileModel:options:qos:error:",
                    model.0 => Id, options => Id, QOS => u32, &mut error => *mut Id)
                {
                    return Err(format!("compiling: {}", describe(error)));
                }
            }
            let options = Object::retain(dictionary(&[]));
            if !send!(bool; client.0, "loadModel:options:qos:error:",
                model.0 => Id, options.0 => Id, QOS => u32, &mut error => *mut Id)
            {
                return Err(format!("loading: {}", describe(error)));
            }

            let attributes = send!(Id; model.0, "modelAttributes");
            let network = send!(Id; get(attributes, "NetworkStatusList"), "firstObject");
            let entries = |key| {
                list(get(network, key))
                    .into_iter()
                    .map(|entry| {
                        let name = describe(get(entry, "Name"));
                        let name = name.strip_suffix("@output").unwrap_or(&name).to_string();
                        (name, Layout::from_attributes(entry))
                    })
                    .collect()
            };
            Ok(Self {
                client,
                model,
                options,
                inputs: entries("LiveInputList"),
                outputs: entries("LiveOutputList"),
            })
        })
    }

    pub fn evaluate(&self, request: &Request) -> Result<(), String> {
        pooled(|| unsafe {
            let mut error: Id = ptr::null_mut();
            match send!(bool; self.client.0, "evaluateWithModel:options:request:qos:error:",
                self.model.0 => Id, self.options.0 => Id, request.0.0 => Id, QOS => u32,
                &mut error => *mut Id)
            {
                true => Ok(()),
                false => Err(describe(error)),
            }
        })
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        pooled(|| unsafe {
            let mut error: Id = ptr::null_mut();
            send!(bool; self.client.0, "unloadModel:options:qos:error:",
                self.model.0 => Id, self.options.0 => Id, QOS => u32, &mut error => *mut Id);
        });
    }
}
