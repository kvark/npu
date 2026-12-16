//! Measures what the firmware takes per transaction command: register
//! writes, shim buffer descriptors with and without address patches, and
//! round trips of a kilobyte through a compute tile's DMA.
//!
//! Needs an XDNA NPU, through the `amdxdna` driver on Linux.

#[cfg(target_os = "linux")]
mod xdna {
    use npu::{
        aie2::{BufferDescriptor, Direction, Lock, Partition, Port, Program, Tile},
        amdxdna::{
            CommandEncoderDesc, ComputeUnitDesc, Context, ContextDesc, HwContextDesc, Memory,
            SyncDirection,
        },
    };

    const WORDS: u32 = 256;
    const COUNT: usize = 1000;
    const SHIM: Tile = Tile::new(0, 0);
    const CORE: Tile = Tile::new(0, 2);

    /// The core tile's DMA sends back each kilobyte it gets, between two locks.
    fn setup() -> Program {
        let mut p = Program::default();
        p.reset_channel(CORE, Direction::S2MM, 0);
        p.reset_channel(CORE, Direction::MM2S, 0);
        for id in 0..16 {
            p.set_lock(CORE, id, 0);
        }
        p.set_lock(CORE, 0, 1);
        let memory = Tile::new(0, 1);
        let input = p.shim_dma_port(SHIM, Direction::MM2S, 0);
        p.connect(SHIM, input, Port::North(1));
        p.connect(memory, Port::South(1), Port::North(1));
        p.connect(CORE, Port::South(1), Port::Dma(0));
        p.connect(CORE, Port::Dma(0), Port::South(3));
        p.connect(memory, Port::North(3), Port::South(3));
        let output = p.shim_dma_port(SHIM, Direction::S2MM, 0);
        p.connect(SHIM, Port::North(3), output);
        let lock = |id, value| Some(Lock { id, value });
        let bd = |acquire, release, next| BufferDescriptor {
            address: 0x4000,
            length: WORDS,
            acquire: lock(acquire, -1),
            release: lock(release, 1),
            next: Some(next),
            ..Default::default()
        };
        p.buffer_descriptor(CORE, 0, &bd(0, 1, 0));
        p.buffer_descriptor(CORE, 1, &bd(1, 0, 1));
        p.start_dma(CORE, Direction::S2MM, 0, 0, 1, false);
        p.start_dma(CORE, Direction::MM2S, 0, 1, 1, false);
        p.enable_tokens(SHIM, Direction::S2MM, 0);
        p
    }

    /// All of an argument.
    fn whole() -> BufferDescriptor {
        BufferDescriptor {
            length: WORDS,
            ..Default::default()
        }
    }

    /// Shim descriptors 0 and 1: the input and the output, patched.
    fn patched(p: &mut Program) {
        p.shim_buffer_descriptor(SHIM, 0, &whole(), 0);
        p.shim_buffer_descriptor(SHIM, 1, &whole(), 1);
    }

    fn round_trip(p: &mut Program) {
        p.start_dma(SHIM, Direction::MM2S, 0, 0, 1, false);
        p.start_dma(SHIM, Direction::S2MM, 0, 1, 1, true);
        p.wait_dma(0, Direction::S2MM, 0);
    }

    pub fn main() {
        let context = Context::init(ContextDesc::default()).expect("NPU");
        let image = context.upload("pdi", Memory::Device, &npu::amdxdna::pdi::empty());
        let image = image.unwrap();
        let hw = context
            .create_hw_context(HwContextDesc {
                name: "firmware",
                num_tiles: context.capabilities().array.core.count as u32,
                priority: Default::default(),
            })
            .unwrap();
        context
            .configure_hw_context(hw, &[ComputeUnitDesc { image, function: 0 }])
            .unwrap();
        let mut encoder = context
            .create_command_encoder(CommandEncoderDesc {
                name: "firmware",
                hw_context: hw,
            })
            .unwrap();
        let values: Vec<u32> = (0..WORDS).collect();
        let input = context.upload("input", Memory::Shared, &values).unwrap();
        let output = context.upload("output", Memory::Shared, &[0u32; WORDS as usize]);
        let output = output.unwrap();
        let addresses = [input, output].map(|b| b.device_address());
        let direct = |p: &mut Program| {
            for (id, address) in addresses.into_iter().enumerate() {
                p.shim_buffer_descriptor_at(SHIM, id as u8, &whole(), address);
            }
        };

        // The best time of a few runs of a transaction, in microseconds.
        let mut run = |p: &Program| {
            let words = p.transaction(Partition {
                columns: 1,
                rows: 6,
            });
            let instructions = context.upload("instructions", Memory::Device, &words);
            let instructions = instructions.unwrap();
            let best = (0..20)
                .map(|_| {
                    encoder.start();
                    encoder.transaction(instructions, words.len() as u32, &[input, output]);
                    let start = std::time::Instant::now();
                    let sync_point = context.submit(&mut encoder).unwrap();
                    assert!(context.wait_for(&sync_point, 5000).unwrap(), "Timed out");
                    start.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min);
            context.destroy_buffer(instructions);
            best
        };

        // Descriptors without patches move the right data.
        let mut p = setup();
        direct(&mut p);
        round_trip(&mut p);
        run(&p);
        context
            .sync_buffer(output.into(), output.size(), SyncDirection::FromDevice)
            .unwrap();
        let copied =
            unsafe { std::slice::from_raw_parts(output.data() as *const u32, values.len()) };
        assert_eq!(
            copied, values,
            "Descriptors without patches moved the wrong data"
        );

        type Case<'a> = (&'a str, &'a dyn Fn(&mut Program));
        let cases: [Case; 8] = [
            ("register write", &|p| p.write(CORE, 0x8000, 1)),
            ("block write of 8 words", &|p| {
                p.block_write(CORE, 0x8000, &[1; 8])
            }),
            ("block write of 128 words", &|p| {
                p.block_write(CORE, 0x8000, &[1; 128])
            }),
            ("block write of 128 words to a memory tile", &|p| {
                p.block_write(Tile::new(0, 1), 0x8000, &[1; 128])
            }),
            ("two patched descriptors", &patched),
            ("two descriptors", &direct),
            ("round trip", &round_trip),
            ("round trip, two patched descriptors", &|p| {
                patched(p);
                round_trip(p);
            }),
        ];
        for (name, case) in cases {
            let [base, more] = [0, COUNT].map(|count| {
                let mut p = setup();
                patched(&mut p);
                round_trip(&mut p);
                (0..count).for_each(|_| case(&mut p));
                run(&p)
            });
            println!("{name}: {:.2} us", (more - base) / COUNT as f64);
        }
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    xdna::main();
    #[cfg(not(target_os = "linux"))]
    eprintln!("Needs an XDNA NPU, through the `amdxdna` driver on Linux");
}
