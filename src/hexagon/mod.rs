//! Runs graphs on the Hexagon DSP of Qualcomm chips, through FastRPC.
//!
//! The DSP runs a [program] generated in Rust: its machine code is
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
mod hmx;
mod isa;
mod kernels;
mod matmul_hmx;
mod plan;
mod program;
#[cfg(target_os = "android")]
mod sys;

#[cfg(target_os = "android")]
use std::sync::{Mutex, OnceLock, mpsc};

#[cfg(target_os = "android")]
use crate::{
    Device, Fallback, NotSupportedError,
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
    // Apps may hear of no compute DSP until they open a session on it,
    // through the vendor's DSP service.
    if cap(Attribute::DomainSupport) != Some(1) && module().is_none() {
        log::warn!(
            "Hexagon: no compute DSP: {:?}",
            cap(Attribute::DomainSupport)
        );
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

/// The size of the VTCM that the HMX unit works in, once taken for the
/// process with the unit; `None` if the DSP does not give them.
#[cfg(target_os = "android")]
fn hmx() -> Option<usize> {
    static HMX: OnceLock<Option<usize>> = OnceLock::new();
    *HMX.get_or_init(|| {
        let module = module()?;
        let size = sys::capability(CDSP, Attribute::VtcmPage).filter(|&n| n > 0)?;
        let mut results = [0u32; program::SETUP_WORDS];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(results.as_mut_ptr() as *mut u8, 4 * results.len())
        };
        if let Err(e) = module.invoke(program::SETUP, &[&size.to_le_bytes()], &mut [bytes]) {
            log::warn!("Hexagon: setting HMX up failed: {e:#x}");
            return None;
        }
        let imports = results[0] & program::HMX_IMPORTS == program::HMX_IMPORTS;
        if !imports || results[5] == 0 || results[6] == 0 {
            log::warn!("Hexagon: no HMX: {results:x?}");
            return None;
        }
        Some(size as usize)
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

/// A call of the module for a worker: its arguments and the pool. Both
/// pointers stay alive and unmoved until every worker reports done.
#[cfg(target_os = "android")]
struct Job {
    args: (*const u8, usize),
    /// The pool, for worker 0.
    pool: Option<(*mut u8, usize)>,
}

#[cfg(target_os = "android")]
unsafe impl Send for Job {}

#[cfg(target_os = "android")]
fn call(module: &Module, job: &Job) -> Result<(), i32> {
    let args = unsafe { std::slice::from_raw_parts(job.args.0, job.args.1) };
    match job.pool {
        // The pool stays alive and unmoved until every worker is done.
        Some((ptr, size)) => {
            let pool = unsafe { std::slice::from_raw_parts_mut(ptr, size) };
            module.invoke(program::RUN, &[args], &mut [pool])
        }
        None => module.invoke(program::RUN, &[args], &mut []),
    }
}

/// Workers past the first, which is the thread of the run.
#[cfg(target_os = "android")]
struct Workers {
    jobs: Vec<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Result<(), i32>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// Calls the module for a worker of several. One whose call fails may not
/// have come to the DSP, where the others wait for it: they leave then.
#[cfg(target_os = "android")]
fn call_together(module: &Module, job: &Job) -> Result<(), i32> {
    let result = call(module, job);
    if result.is_err() {
        abort(module, true);
    }
    result
}

/// Turns the run off, or runs on again once every worker has left.
#[cfg(target_os = "android")]
fn abort(module: &Module, off: bool) {
    if let Err(e) = module.invoke(program::ABORT, &[&(off as u32).to_le_bytes()], &mut []) {
        log::error!("Hexagon: stopping workers failed: {e:#x}");
    }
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
                        let _ = report.send(call_together(module, &job));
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

/// Pre-serialized argument buffers for one segment's workers, patched in place
/// at each run so [`Backend::run_segment`] allocates nothing.
#[cfg(target_os = "android")]
struct Payloads {
    workers: Vec<Vec<u8>>,
    /// Byte offset of command `i`'s first word in each worker buffer.
    offsets: Vec<usize>,
}

#[cfg(target_os = "android")]
pub(crate) struct Backend {
    pool: Shared,
    plan: Plan,
    payloads: Vec<Payloads>,
    module: &'static Module,
    workers: Workers,
    count: usize,
}

/// What [`Backend::prepare`] finds that [`Backend::new`] takes: nothing.
#[cfg(target_os = "android")]
pub(crate) type Prepared = ();

#[cfg(target_os = "android")]
impl Backend {
    /// Weights that only HMX reads, from packed copies.
    pub(crate) fn prepare(
        graphs: &[Graph],
        desc: &crate::SessionDesc,
    ) -> (Vec<Vec<NodeId>>, Prepared) {
        let unstored = match found() {
            Some(_) => {
                let vtcm = desc.hmx.then(hmx).flatten();
                let count = workers();
                graphs
                    .iter()
                    .map(|g| plan::hmx_only(g, vtcm, count))
                    .collect()
            }
            None => vec![Vec::new(); graphs.len()],
        };
        (unstored, ())
    }

    /// The backend of `graphs`, whose values take `size` bytes at `offsets`,
    /// and the steps of each run; or why the CPU runs them.
    pub(crate) fn new(
        graphs: &[Graph],
        _: Prepared,
        offsets: &[Vec<usize>],
        size: usize,
        desc: &crate::SessionDesc,
    ) -> Result<(Self, Vec<Vec<Step>>), Fallback> {
        let no_dsp = |why: String| Fallback::NoNpu(why);
        found().ok_or_else(|| no_dsp("no Hexagon DSP".into()))?;
        let count = workers();
        let (plan, plans) =
            Plan::new_all(graphs, offsets, size, count, desc.hmx.then(hmx).flatten())
                .ok_or_else(|| no_dsp("the DSP takes none of the operations".into()))?;
        let module = module().ok_or_else(|| no_dsp("the DSP's module does not load".into()))?;
        let pool =
            Shared::new(plan.size).map_err(|e| no_dsp(format!("no pool for the DSP: {e}")))?;
        unsafe { pool.ptr.write_bytes(0, plan.size) };
        // A run of nothing, by one worker, tells whether the DSP takes the
        // pool, before workers wait for one another on it.
        let mut probe_args = [0u8; 16];
        probe_args[4..8].copy_from_slice(&1u32.to_le_bytes());
        let probe = Job {
            args: (probe_args.as_ptr(), probe_args.len()),
            pool: Some((pool.ptr, pool.size)),
        };
        let probed = {
            let _turn = RUN.lock().unwrap_or_else(|e| e.into_inner());
            call(module, &probe)
        };
        if let Err(e) = probed {
            let size = pool.size;
            return Err(no_dsp(format!(
                "a pool of {size} bytes is not for the DSP: {e:#x}"
            )));
        }
        log::debug!("Hexagon: a pool of {} bytes", pool.size);
        let payloads: Vec<Payloads> = plan
            .segments
            .iter()
            .map(|segment| {
                let mut offsets = Vec::with_capacity(segment.commands.len());
                let mut at = 16usize;
                for cmd in &segment.commands {
                    offsets.push(at);
                    at += cmd.len() * 4;
                }
                let workers = (0..count)
                    .map(|worker| {
                        let scratch = plan.scratch + worker * plan.scratch_size;
                        let header =
                            [worker, count, segment.commands.len(), scratch].map(|w| w as u32);
                        let mut bytes = Vec::with_capacity(at);
                        for word in header
                            .into_iter()
                            .chain(segment.commands.iter().flatten().copied())
                        {
                            bytes.extend_from_slice(&word.to_le_bytes());
                        }
                        bytes
                    })
                    .collect();
                Payloads { workers, offsets }
            })
            .collect();
        let workers = Workers::new(module, count);
        let backend = Self {
            pool,
            plan,
            payloads,
            module,
            workers,
            count,
        };
        Ok((backend, plans))
    }

    pub(crate) fn pool(&self) -> *mut u8 {
        self.pool.ptr
    }

    /// Nothing to do: the DSP sees the host's writes.
    pub(crate) fn flush(&self, _offset: usize, _size: usize) {}

    /// Nothing to do: the host sees the DSP's writes.
    pub(crate) fn invalidate(&self, _offset: usize, _size: usize) {}

    /// The DSP counts no cycles.
    pub(crate) fn timing(&self) -> Vec<(String, Vec<u64>)> {
        Vec::new()
    }

    /// Why the CPU runs a node.
    pub(crate) fn refusal(&self, _entry: usize, graph: &Graph, id: NodeId) -> Fallback {
        Fallback::Refused(plan::refusal(graph, id).into())
    }

    /// Keeps `f32` copies of `bf16` weights that the DSP reads as such.
    pub(crate) fn set_parameter(&mut self, entry: usize, _graph: &Graph, id: NodeId, data: &[u8]) {
        for packed in self
            .plan
            .packed
            .iter()
            .filter(|p| p.entry == entry && p.id == id)
        {
            let (n, k) = (packed.n, packed.k);
            if packed.int8 {
                // The codes, in the places of the tiles, and their scales.
                let (head, codes) = data.split_at(4 * n);
                unsafe {
                    let tiles =
                        std::slice::from_raw_parts_mut(self.pool.ptr.add(packed.offset), n * k);
                    matmul_hmx::pack(n, k, |c, i| codes[c * k + i], tiles);
                    let out = self.pool.ptr.add(packed.scales);
                    out.copy_from_nonoverlapping(head.as_ptr(), 4 * n);
                }
                continue;
            }
            // bf16 weights, as f16.
            let mut values = vec![0u16; n * k];
            let mut scales = vec![0f32; n];
            let w = |i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
            // A column's scale brings its largest value to [1, 2).
            for (c, scale) in scales.iter_mut().enumerate() {
                let largest = (0..k).map(|i| w(c * k + i) & 0x7fff).max().unwrap_or(0);
                let exponent = (largest >> 7) as u32;
                *scale = if exponent == 0 {
                    1.0
                } else {
                    f32::from_bits(exponent << 23)
                };
            }
            let value = |c: usize, i: usize| {
                matmul_hmx::f16(f32::from_bits((w(c * k + i) as u32) << 16) / scales[c])
            };
            matmul_hmx::pack(n, k, value, &mut values);
            unsafe {
                let out = self.pool.ptr.add(packed.offset) as *mut u16;
                out.copy_from_nonoverlapping(values.as_ptr(), values.len());
                let out = self.pool.ptr.add(packed.scales) as *mut f32;
                out.copy_from_nonoverlapping(scales.as_ptr(), n);
            }
        }
        for widened in self
            .plan
            .widened
            .iter()
            .filter(|w| w.entry == entry && w.id == id)
        {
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

    /// Runs a segment of the plan whole: the host waits for it.
    pub(crate) fn start_segment(
        &mut self,
        _entry: usize,
        index: usize,
        graph: &Graph,
        offsets: &[usize],
    ) -> Result<(), String> {
        self.run_segment(index, graph, offsets);
        Ok(())
    }

    /// Nothing runs past [`Self::start_segment`].
    pub(crate) fn finish_segment(&mut self) -> Result<(), String> {
        Ok(())
    }

    pub(crate) fn segment_done(&self) -> bool {
        true
    }

    pub(crate) fn run_segment(&mut self, index: usize, _graph: &Graph, _offsets: &[usize]) {
        let segment = &self.plan.segments[index];
        let payloads = &mut self.payloads[index];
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
                    let position = unsafe { (self.pool.ptr.add(position) as *const u32).read() };
                    assert!(
                        position <= limit,
                        "Position {position} past the end of a state"
                    );
                    let bytes = (base + position * scale).to_le_bytes();
                    let at = payloads.offsets[command] + 4 * word;
                    for args in &mut payloads.workers {
                        args[at..at + 4].copy_from_slice(&bytes);
                    }
                }
                Patch::Rope {
                    table,
                    position,
                    rows,
                    half,
                    theta,
                } => {
                    let position =
                        unsafe { (self.pool.ptr.add(position) as *const u32).read() } as usize;
                    let out = unsafe { self.pool.ptr.add(table) } as *mut f32;
                    for row in 0..rows {
                        for i in 0..half {
                            let angle = (position + row) as f32;
                            let frequency = crate::cpu::frequency(i, theta, 2 * half);
                            let (cos, sin) = crate::cpu::rotation(angle, frequency);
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
            let args = &payloads.workers[worker];
            Job {
                args: (args.as_ptr(), args.len()),
                pool: (worker == 0).then_some((self.pool.ptr, self.pool.size)),
            }
        };
        let _turn = RUN.lock().unwrap_or_else(|e| e.into_inner());
        for (i, send) in self.workers.jobs.iter().enumerate() {
            send.send(job(i + 1)).expect("worker thread");
        }
        let mut result = call_together(self.module, &job(0));
        for _ in 1..self.count {
            let done = self.workers.done.recv().expect("worker thread");
            result = result.and(done);
        }
        if let Err(e) = result {
            abort(self.module, false);
            panic!("Hexagon: a run failed: {e:#x}");
        }
    }
}

#[cfg(all(test, target_os = "android"))]
mod tests {
    use super::*;

    /// The process may power the HMX unit and take VTCM with it.
    #[test]
    fn hmx_resources() {
        if module().is_none() {
            eprintln!("Skipping: no DSP");
            return;
        }
        assert!(hmx().is_some(), "HMX and VTCM");
    }

    /// `f16` bits of `x`, which must be one exactly, and not subnormal.
    fn f16_bits(x: f32) -> u16 {
        if x == 0.0 {
            return 0;
        }
        let bits = x.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!(
            (1..31).contains(&exponent) && bits & 0x1fff == 0,
            "{x} is not an f16"
        );
        ((bits >> 16) & 0x8000) as u16 | (exponent as u16) << 10 | ((bits >> 13) & 0x3ff) as u16
    }

    fn f16_value(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let (exponent, mantissa) = ((h >> 10) & 0x1f, (h & 0x3ff) as f32);
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::NAN,
            e => (1.0 + mantissa / 1024.0) * 2f32.powi(e as i32 - 15),
        }
    }

    /// Where element (`row`, `column`) of an HMX tile is.
    fn tile_index(row: usize, column: usize) -> usize {
        64 * (row / 2) + 2 * column + row % 2
    }

    /// HMX multiplies a tile of activations by one of weights; the
    /// product as `f16`, and what remains past it, give it to `f32`.
    #[test]
    fn hmx_tile() {
        let Some(module) = module() else {
            eprintln!("Skipping: no DSP");
            return;
        };
        assert!(hmx().is_some(), "HMX and VTCM");
        // Values of `f16` that products of do not fit `f16`.
        let value = |i: usize| {
            let x = ((i * 2654435761) % 2001) as f32 / 1000.0 - 1.0;
            f16_value(f16_bits_rounded(x))
        };
        let a = |m: usize, k: usize| value(m * 32 + k);
        let w = |k: usize, n: usize| value(5000 + k * 32 + n);
        let mut input = vec![0u8; program::TILES + 3 * hmx::TILE];
        let mut put = |tile: usize, index: usize, value: f32| {
            let at = program::TILES + tile * hmx::TILE + 2 * index;
            input[at..at + 2].copy_from_slice(&f16_bits(value).to_le_bytes());
        };
        for row in 0..32 {
            for column in 0..32 {
                put(0, tile_index(row, column), a(row, column));
                put(1, tile_index(row, column), w(row, column));
                put(
                    2,
                    tile_index(row, column),
                    if row == column { -1.0 } else { 0.0 },
                );
            }
        }
        let mut output = vec![0u8; program::TILES + 2 * hmx::TILE];
        (module.invoke(program::TILE_PRODUCT, &[&input], &mut [&mut output])).unwrap();
        let word = |i: usize| u32::from_le_bytes(output[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!([word(0), word(1)], [0, 0], "Lock and unlock");
        let half = |tile: usize, index: usize| {
            let at = program::TILES + tile * hmx::TILE + 2 * index;
            f16_value(u16::from_le_bytes([output[at], output[at + 1]]))
        };
        let (mut worst_f16, mut worst) = (0f64, 0f64);
        for m in 0..32 {
            for n in 0..32 {
                let expected: f64 = (0..32).map(|k| a(m, k) as f64 * w(k, n) as f64).sum();
                let product = half(0, tile_index(m, n)) as f64;
                let rest = half(1, tile_index(m, n)) as f64;
                if m < 1 && n < 4 {
                    eprintln!("({m}, {n}): {product} + {rest} for {expected}");
                }
                worst_f16 = worst_f16.max((product - expected).abs());
                worst = worst.max((product + rest - expected).abs());
            }
        }
        eprintln!("Off by {worst_f16} as f16, by {worst} with what remains");
        assert!(worst_f16 <= 1e-2, "The product");
        assert!(worst <= 1e-5, "With what remains");
    }

    /// `f16` bits of `x`, rounded to the nearest, for normal values.
    fn f16_bits_rounded(x: f32) -> u16 {
        let bits = x.to_bits();
        let rounded = bits.wrapping_add(0xfff + ((bits >> 13) & 1)) & !0x1fff;
        if x.abs() < 2f32.powi(-14) {
            return 0;
        }
        f16_bits(f32::from_bits(rounded))
    }
}
