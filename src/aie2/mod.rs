//! The AIE-ML ("AIE2") array of XDNA NPUs.
//!
//! A [`Program`] is everything a run does to the array, as register
//! commands: it configures tiles, loads core code, starts DMA transfers and
//! waits for them. The NPU firmware executes it as one transaction. Core code
//! comes from the [`Assembler`].

pub mod aie2p;
mod asm;
mod dma;
mod format;
pub mod isa;
mod switch;

pub use asm::{Assembler, Code, Label, MAX_CODE};
pub use dma::{BufferDescriptor, Lock, MEMORY_TILE_BYTES, MEMORY_TILE_LOCKS, Side};
pub use switch::Port;

/// The architecture of the cores: the array around them is the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arch {
    /// Phoenix and Hawk Point (NPU1).
    #[default]
    Aie2,
    /// Strix, Strix Halo and Krackan (NPU4 and on), whose cores encode
    /// instructions apart, see [`aie2p`].
    Aie2p,
}

/// Where a core sees its own tile's data memory.
pub const CORE_LOCAL_MEMORY: u32 = 0x7_0000;
/// Where a core sees its own tile's locks.
pub const CORE_LOCAL_LOCKS: u8 = 48;

/// Bits of a tile address taken by the column and the row.
const COLUMN_SHIFT: u32 = 25;
const ROW_SHIFT: u32 = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileKind {
    /// Row 0: the interface to host memory.
    Shim,
    /// Row 1: 512 KiB of memory and DMAs, no core.
    Memory,
    /// Rows 2 and up: a core with 64 KiB of data memory.
    Compute,
}

/// A tile, with the column relative to the partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tile {
    pub column: u8,
    pub row: u8,
}

impl Tile {
    pub const fn new(column: u8, row: u8) -> Self {
        Self { column, row }
    }

    pub fn kind(self) -> TileKind {
        match self.row {
            0 => TileKind::Shim,
            1 => TileKind::Memory,
            _ => TileKind::Compute,
        }
    }

    pub fn address(self, offset: u32) -> u32 {
        ((self.column as u32) << COLUMN_SHIFT) | ((self.row as u32) << ROW_SHIFT) | offset
    }
}

/// Registers of compute tiles.
mod reg {
    pub const PROGRAM_MEMORY: u32 = 0x2_0000;
    pub const CORE_CONTROL: u32 = 0x3_2000;
    pub const CORE_RESET: u32 = 1 << 1;
    pub const CORE_ENABLE: u32 = 1 << 0;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Stream to memory.
    S2MM,
    /// Memory to stream.
    MM2S,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Write {
        address: u32,
        value: u32,
    },
    MaskWrite {
        address: u32,
        mask: u32,
        value: u32,
    },
    BlockWrite {
        address: u32,
        data: Vec<u32>,
    },
    /// Writes the device address of buffer argument `arg`, plus `offset`,
    /// to the 64-bit address field of a shim buffer descriptor.
    Patch {
        address: u32,
        arg: u8,
        offset: u64,
    },
    /// Waits for a task of a shim DMA channel that issues a token.
    Sync {
        column: u8,
        direction: Direction,
        channel: u8,
    },
}

/// Geometry of the partition a program runs on.
#[derive(Clone, Copy, Debug)]
pub struct Partition {
    pub columns: u8,
    pub rows: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub commands: Vec<Command>,
}

impl Command {
    /// Words of the command in a transaction.
    fn size(&self) -> usize {
        match self {
            Command::Write { .. } => 6,
            Command::MaskWrite { .. } => 7,
            Command::BlockWrite { data, .. } => 4 + data.len(),
            Command::Patch { .. } => 12,
            Command::Sync { .. } => 4,
        }
    }
}

impl Program {
    /// Where command `index` starts in the transaction, in words.
    pub fn word(&self, index: usize) -> usize {
        4 + self.commands[..index]
            .iter()
            .map(Command::size)
            .sum::<usize>()
    }

    pub fn write(&mut self, tile: Tile, offset: u32, value: u32) {
        let address = tile.address(offset);
        self.commands.push(Command::Write { address, value });
    }

    pub fn mask_write(&mut self, tile: Tile, offset: u32, mask: u32, value: u32) {
        let address = tile.address(offset);
        self.commands.push(Command::MaskWrite {
            address,
            mask,
            value,
        });
    }

    pub fn block_write(&mut self, tile: Tile, offset: u32, data: &[u32]) {
        let address = tile.address(offset);
        let data = data.to_vec();
        self.commands.push(Command::BlockWrite { address, data });
    }

    /// Stops the core of a compute tile and loads its machine code.
    pub fn load_core(&mut self, tile: Tile, code: &[u8]) {
        assert_eq!(tile.kind(), TileKind::Compute);
        self.mask_write(tile, reg::CORE_CONTROL, reg::CORE_ENABLE, 0);
        let words: Vec<u32> = code
            .chunks(4)
            .map(|c| c.iter().rev().fold(0, |w, &b| (w << 8) | b as u32))
            .collect();
        self.block_write(tile, reg::PROGRAM_MEMORY, &words);
        self.mask_write(tile, reg::CORE_CONTROL, reg::CORE_RESET, reg::CORE_RESET);
        self.mask_write(tile, reg::CORE_CONTROL, reg::CORE_RESET, 0);
    }

    pub fn enable_core(&mut self, tile: Tile) {
        self.mask_write(tile, reg::CORE_CONTROL, reg::CORE_ENABLE, reg::CORE_ENABLE);
    }

    /// Serializes the program in the firmware's transaction format.
    pub fn transaction(&self, partition: Partition) -> Vec<u32> {
        let mut words = vec![0; 4];
        words.extend(self.words());
        const MINOR: u32 = 1;
        const GENERATION: u32 = 3; // NPU1: Phoenix and Hawk Point
        words[0] = (partition.rows as u32) << 24 | GENERATION << 16 | MINOR << 8;
        words[1] = 1 << 8 | partition.columns as u32; // one row of memory tiles
        words[2] = self.commands.len() as u32;
        words[3] = words.len() as u32 * 4;
        words
    }

    /// The commands, as they go in a transaction after its header.
    pub fn words(&self) -> Vec<u32> {
        const WRITE: u32 = 0;
        const BLOCK_WRITE: u32 = 1;
        const MASK_WRITE: u32 = 3;
        const SYNC: u32 = 0x80;
        const PATCH: u32 = 0x81;
        let mut words = Vec::new();
        for command in self.commands.iter() {
            match *command {
                Command::Write { address, value } => {
                    words.extend([WRITE, 0, address, 0, value, 24]);
                }
                Command::MaskWrite {
                    address,
                    mask,
                    value,
                } => words.extend([MASK_WRITE, 0, address, 0, value, mask, 28]),
                Command::BlockWrite { address, ref data } => {
                    let size = (4 + data.len() as u32) * 4;
                    words.extend([BLOCK_WRITE, 0, address, size]);
                    words.extend_from_slice(data);
                }
                Command::Patch {
                    address,
                    arg,
                    offset,
                } => words.extend([
                    PATCH,
                    48,
                    0,
                    0,
                    0,
                    0,
                    address,
                    0,
                    arg as u32,
                    0,
                    offset as u32,
                    (offset >> 32) as u32,
                ]),
                Command::Sync {
                    column,
                    direction,
                    channel,
                } => {
                    let direction = match direction {
                        Direction::S2MM => 0,
                        Direction::MM2S => 1,
                    };
                    let tile = direction | (column as u32) << 16;
                    let range = 1 << 8 | 1 << 16 | (channel as u32) << 24;
                    words.extend([SYNC, 16, tile, range]);
                }
            }
        }
        debug_assert_eq!(words.len() + 4, self.word(self.commands.len()));
        words
    }
}
