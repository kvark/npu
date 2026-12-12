//! Runs graphs on the Hexagon DSP of Qualcomm chips, through FastRPC.
//!
//! The DSP runs a [program](program) generated in Rust: its machine code is
//! assembled by [`asm`], with encodings derived from LLVM, into a shared
//! object written by [`elf`]. The DSP loads it from the host's file system
//! into an unsigned protection domain, where no one needs to sign it.
//!
//! Values live in memory that the host and the DSP share, coherently. A
//! segment of operations the DSP supports ([`plan`]) runs as one call of
//! the module by each of the workers, one per HVX context: host threads
//! that live as long as the session, so that the DSP's threads for them do.

mod asm;
#[cfg(test)]
mod check;
mod elf;
mod isa;
mod kernels;
mod plan;
mod program;
#[cfg(target_os = "android")]
mod sys;

#[cfg(target_os = "android")]
use std::sync::{Mutex, OnceLock, mpsc};

#[cfg(target_os = "android")]
use crate::{
    Device, NotSupportedError,
    ir::{Graph, NodeId},
    session::Step,
};
#[cfg(target_os = "android")]
use plan::{Patch, Plan};
#[cfg(target_os = "android")]
use sys::{Attribute, CDSP, Module, Shared};

/// The compute DSP that sessions run on.
#[cfg(target_os = "android")]
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    found().ok_or(NotSupportedError::NoSupportedDeviceFound)
}

/// The DSP, asked about once: the library opens the device on the first
/// call, and that is not safe from several threads at once.
#[cfg(target_os = "android")]
fn found() -> Option<Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE.get_or_init(query).clone()
}

#[cfg(target_os = "android")]
fn query() -> Option<Device> {
    if !sys::available() {
        return None;
    }
    let cap = |attribute| sys::capability(CDSP, attribute);
    if cap(Attribute::DomainSupport) != Some(1) {
        return None;
    }
    let mut details = Vec::new();
    let mut detail = |name: &str, value: String| details.push((name.to_string(), value));
    if let Some(version) = cap(Attribute::ArchVersion) {
        detail("architecture", format!("v{:x}", version & 0xff));
    }
    let chip = std::process::Command::new("getprop")
        .arg("ro.soc.model")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    for (name, attribute) in [
        ("unsigned PD", Attribute::UnsignedPd),
        ("HVX 128-byte contexts", Attribute::Hvx128),
        ("VTCM page", Attribute::VtcmPage),
        ("VTCM pages", Attribute::VtcmCount),
        ("HMX depth", Attribute::HmxDepth),
        ("HMX spatial", Attribute::HmxSpatial),
    ] {
        if let Some(value) = cap(attribute) {
            detail(name, value.to_string());
        }
    }
    let name = match chip.is_empty() {
        true => "Qualcomm Hexagon DSP".to_string(),
        false => format!("{chip} Hexagon DSP"),
    };
    Some(Device {
        name,
        driver: "adsprpc, through libcdsprpc.so".to_string(),
        details,
    })
}

/// Workers: HVX contexts, up to 4.
#[cfg(target_os = "android")]
fn workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let contexts = sys::capability(CDSP, Attribute::Hvx128).filter(|&n| n > 0);
        contexts.unwrap_or(1).min(4) as usize
    })
}

/// The program, loaded once per process, written to the temporary
/// directory under a name of its content.
#[cfg(target_os = "android")]
fn module() -> Option<&'static Module> {
    static MODULE: OnceLock<Option<Module>> = OnceLock::new();
    MODULE
        .get_or_init(|| {
            use std::hash::{Hash as _, Hasher as _};
            let code = program::module();
            let mut hasher = std::hash::DefaultHasher::new();
            code.hash(&mut hasher);
            let path =
                std::env::temp_dir().join(format!("libnpu_skel_{:016x}.so", hasher.finish()));
            if std::fs::read(&path).ok().as_ref() != Some(&code) {
                let partial = path.with_extension(format!("{}", std::process::id()));
                std::fs::write(&partial, &code).ok()?;
                std::fs::rename(&partial, &path).ok()?;
            }
            match Module::open(&path, program::SYMBOL) {
                Ok(module) => Some(module),
                Err(e) => {
                    log::warn!("Hexagon: loading {} failed: {e:#x}", path.display());
                    None
                }
            }
        })
        .as_ref()
}

/// Runs are one at a time in a process: the barrier of the workers is in
/// the module's data.
#[cfg(target_os = "android")]
static RUN: Mutex<()> = Mutex::new(());

/// A call of the module for a worker: its arguments and the pool.
#[cfg(target_os = "android")]
struct Job {
    args: Vec<u8>,
    pool: *mut u8,
    size: usize,
}

#[cfg(target_os = "android")]
unsafe impl Send for Job {}

#[cfg(target_os = "android")]
fn call(module: &Module, job: &Job) -> Result<(), i32> {
    // The pool stays alive and unmoved until every worker is done.
    let pool = unsafe { std::slice::from_raw_parts_mut(job.pool, job.size) };
    module.invoke(program::RUN, &[&job.args], &mut [pool])
}

/// Workers past the first, which is the thread of the run.
#[cfg(target_os = "android")]
struct Workers {
    jobs: Vec<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Result<(), i32>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(target_os = "android")]
impl Workers {
    fn new(module: &'static Module, count: usize) -> Self {
        let (report, done) = mpsc::channel();
        let mut jobs = Vec::new();
        let mut threads = Vec::new();
        for i in 1..count {
            let (send, receive) = mpsc::channel::<Job>();
            let report = report.clone();
            let thread = std::thread::Builder::new()
                .name(format!("npu-hexagon-{i}"))
                .spawn(move || {
                    for job in receive {
                        let _ = report.send(call(module, &job));
                    }
                })
                .expect("worker thread");
            jobs.push(send);
            threads.push(thread);
        }
        Self {
            jobs,
            done,
            threads,
        }
    }
}

#[cfg(target_os = "android")]
impl Drop for Workers {
    fn drop(&mut self) {
        self.jobs.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(target_os = "android")]
pub(crate) struct Backend {
    pool: Shared,
    plan: Plan,
    module: &'static Module,
    workers: Workers,
    count: usize,
}

#[cfg(target_os = "android")]
impl Backend {
    /// The backend of `graph`, whose values take `size` bytes at `offsets`,
    /// and the steps of a run; `None` without a DSP, or if it would run
    /// nothing.
    pub(crate) fn new(graph: &Graph, offsets: &[usize], size: usize) -> Option<(Self, Vec<Step>)> {
        found()?;
        let count = workers();
        let mut plan = Plan::new(graph, offsets, size, count)?;
        let module = module()?;
        let pool = match Shared::new(plan.size) {
            Ok(pool) => pool,
            Err(e) => {
                log::warn!("Hexagon: {e}");
                return None;
            }
        };
        unsafe { pool.ptr.write_bytes(0, plan.size) };
        let steps = std::mem::take(&mut plan.steps);
        let workers = Workers::new(module, count);
        let backend = Self {
            pool,
            plan,
            module,
            workers,
            count,
        };
        Some((backend, steps))
    }

    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool.ptr
    }

    /// Nothing to do: the DSP sees the host's writes.
    pub(crate) fn flush(&self, _offset: usize, _size: usize) {}

    /// Keeps `f32` copies of `bf16` weights that the DSP reads as such.
    pub(crate) fn set_parameter(&mut self, _graph: &Graph, id: NodeId, data: &[u8]) {
        for widened in self.plan.widened.iter().filter(|w| w.id == id) {
            let values = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b));
            let out = unsafe { self.pool.ptr.add(widened.offset) } as *mut u32;
            for (i, value) in values.enumerate() {
                unsafe { out.add(i).write((value as u32) << 16) };
            }
        }
    }

    fn read_u32(&self, offset: usize) -> u32 {
        unsafe { (self.pool.ptr.add(offset) as *const u32).read() }
    }

    pub(crate) fn run_segment(&mut self, index: usize, _graph: &Graph, _offsets: &[usize]) {
        let segment = &self.plan.segments[index];
        let mut commands = segment.commands.clone();
        for patch in &segment.patches {
            match *patch {
                Patch::Word {
                    command,
                    word,
                    position,
                    base,
                    scale,
                    limit,
                } => {
                    let position = self.read_u32(position);
                    assert!(
                        position <= limit,
                        "Position {position} past the end of a state"
                    );
                    commands[command][word] = base + position * scale;
                }
                Patch::Rope {
                    table,
                    position,
                    rows,
                    half,
                    theta,
                } => {
                    let position = self.read_u32(position) as usize;
                    let out = unsafe { self.pool.ptr.add(table) } as *mut f32;
                    for row in 0..rows {
                        for i in 0..half {
                            let angle = (position + row) as f32;
                            let (cos, sin) = crate::cpu::rotation(angle, i, theta, 2 * half);
                            unsafe {
                                out.add(row * 2 * half + i).write(cos);
                                out.add(row * 2 * half + half + i).write(sin);
                            }
                        }
                    }
                }
            }
        }
        let job = |worker: usize| {
            let scratch = self.plan.scratch + worker * self.plan.scratch_size;
            let header = [worker, self.count, commands.len(), scratch].map(|w| w as u32);
            let words = header.iter().chain(commands.iter().flatten());
            Job {
                args: words.flat_map(|w| w.to_le_bytes()).collect(),
                pool: self.pool.ptr,
                size: self.pool.size,
            }
        };
        let _turn = RUN.lock().unwrap_or_else(|e| e.into_inner());
        for (i, send) in self.workers.jobs.iter().enumerate() {
            send.send(job(i + 1)).expect("worker thread");
        }
        let mut result = call(self.module, &job(0));
        for _ in 1..self.count {
            let done = self.workers.done.recv().expect("worker thread");
            result = result.and(done);
        }
        if let Err(e) = result {
            panic!("Hexagon: a run failed: {e:#x}");
        }
    }
}
