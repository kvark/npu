//! DMA buffer descriptors, channels and locks.

use super::{Command, Direction, Program, Tile, TileKind};

/// A lock of the tile a DMA or core runs on. Acquiring with a negative
/// value waits until the lock holds at least its magnitude and subtracts it;
/// releasing adds the value.
#[derive(Clone, Copy, Debug)]
pub struct Lock {
    pub id: u8,
    pub value: i8,
}

/// One transfer of a DMA channel. Sizes and steps count 32-bit words.
#[derive(Clone, Debug, Default)]
pub struct BufferDescriptor {
    /// Byte address in tile memory. In shim tiles, a byte offset into the
    /// buffer argument the descriptor is patched with.
    pub address: u32,
    pub length: u32,
    /// Access pattern as `(step, wrap)` pairs, innermost first. Contiguous
    /// when empty. Higher dimensions repeat until `length` is reached.
    pub dimensions: Vec<(u32, u32)>,
    pub acquire: Option<Lock>,
    pub release: Option<Lock>,
    pub next: Option<u8>,
}

struct Layout {
    descriptors: u32,
    s2mm: u32,
    mm2s: u32,
    locks: u32,
}

fn layout(kind: TileKind) -> Layout {
    match kind {
        TileKind::Shim => Layout {
            descriptors: 0x1_D000,
            s2mm: 0x1_D200,
            mm2s: 0x1_D210,
            locks: 0x1_4000,
        },
        TileKind::Memory => Layout {
            descriptors: 0xA_0000,
            s2mm: 0xA_0600,
            mm2s: 0xA_0630,
            locks: 0xC_0000,
        },
        TileKind::Compute => Layout {
            descriptors: 0x1_D000,
            s2mm: 0x1_DE00,
            mm2s: 0x1_DE10,
            locks: 0x1_F000,
        },
    }
}

const CHANNEL_RESET: u32 = 1 << 1;
/// Where host memory starts in the address space of shim DMAs: the firmware
/// adds it in patches.
pub const HOST_OFFSET: u64 = 0x8000_0000;
/// Packet ID of task completion tokens, which the firmware listens for.
const TOKEN_CONTROLLER: u32 = 0xF;

impl BufferDescriptor {
    fn dimension(&self, i: usize) -> (u32, u32) {
        self.dimensions
            .get(i)
            .map_or((0, 0), |&(step, wrap)| (step - 1, wrap))
    }

    /// Lock fields, given the positions of the release value, release ID,
    /// acquire enable and acquire value. Acquire IDs are at bit 0.
    fn locks(&self, [release_value, release_id, acquire, acquire_value]: [u32; 4]) -> u32 {
        let value = |v: i8| (v as u32) & 0x7F;
        let release = (self.release).map_or(0, |l| {
            value(l.value) << release_value | (l.id as u32) << release_id
        });
        let acquire = (self.acquire).map_or(0, |l| {
            1 << acquire | value(l.value) << acquire_value | l.id as u32
        });
        release | acquire
    }

    fn encode(&self, kind: TileKind) -> Vec<u32> {
        let (next, use_next) = (self.next.unwrap_or(0) as u32, self.next.is_some() as u32);
        let [(s0, w0), (s1, w1), (s2, w2)] = [0, 1, 2].map(|i| self.dimension(i));
        let (s3, _) = self.dimension(3);
        match kind {
            TileKind::Compute => {
                assert_eq!(self.address % 4, 0);
                assert!(self.dimensions.len() <= 3 && w2 == 0);
                vec![
                    (self.address / 4) << 14 | self.length,
                    0,
                    s1 << 13 | s0,
                    w1 << 21 | w0 << 13 | s2,
                    0,
                    next << 27 | use_next << 26 | 1 << 25 | self.locks([18, 13, 12, 5]),
                ]
            }
            TileKind::Memory => {
                assert_eq!(self.address % 4, 0);
                vec![
                    self.length,
                    next << 20 | use_next << 19 | (self.address / 4),
                    w0 << 17 | s0,
                    w1 << 17 | s1,
                    w2 << 17 | s2,
                    s3,
                    0,
                    1 << 31 | self.locks([24, 16, 15, 8]),
                ]
            }
            TileKind::Shim => {
                assert!(self.dimensions.len() <= 3 && w2 == 0);
                const BURST: u32 = 2 << 30; // 256-byte bursts on the host side
                const AXCACHE: u32 = 2 << 24;
                vec![
                    self.length,
                    self.address,
                    0,
                    w0 << 20 | s0,
                    BURST | w1 << 20 | s1,
                    AXCACHE | s2,
                    0,
                    next << 27 | use_next << 26 | 1 << 25 | self.locks([18, 13, 12, 5]),
                ]
            }
        }
    }
}

impl Program {
    /// Writes buffer descriptor `id` of a tile.
    pub fn buffer_descriptor(&mut self, tile: Tile, id: u8, bd: &BufferDescriptor) {
        let offset = layout(tile.kind()).descriptors + id as u32 * 0x20;
        self.block_write(tile, offset, &bd.encode(tile.kind()));
    }

    /// Writes buffer descriptor `id` of a shim tile, addressing buffer
    /// argument `arg` at byte offset `bd.address`.
    pub fn shim_buffer_descriptor(&mut self, tile: Tile, id: u8, bd: &BufferDescriptor, arg: u8) {
        assert_eq!(tile.kind(), TileKind::Shim);
        let offset = bd.address as u64;
        let bd = BufferDescriptor {
            address: 0,
            ..bd.clone()
        };
        self.buffer_descriptor(tile, id, &bd);
        let address = tile.address(layout(TileKind::Shim).descriptors + id as u32 * 0x20 + 4);
        self.commands.push(Command::Patch {
            address,
            arg,
            offset,
        });
    }

    /// Writes buffer descriptor `id` of a shim tile, addressing host memory
    /// at `address`, a device address: no patch for the firmware to apply.
    /// Shims see host memory at [`HOST_OFFSET`].
    pub fn shim_buffer_descriptor_at(
        &mut self,
        tile: Tile,
        id: u8,
        bd: &BufferDescriptor,
        address: u64,
    ) {
        assert_eq!(tile.kind(), TileKind::Shim);
        let address = address + HOST_OFFSET;
        let bd = BufferDescriptor {
            address: address as u32,
            ..bd.clone()
        };
        let mut words = bd.encode(TileKind::Shim);
        words[2] |= (address >> 32) as u32 & 0xFFFF;
        let offset = layout(TileKind::Shim).descriptors + id as u32 * 0x20;
        self.block_write(tile, offset, &words);
    }

    fn channel(tile: Tile, direction: Direction, channel: u8) -> u32 {
        let layout = layout(tile.kind());
        let base = match direction {
            Direction::S2MM => layout.s2mm,
            Direction::MM2S => layout.mm2s,
        };
        base + channel as u32 * 8
    }

    pub fn reset_channel(&mut self, tile: Tile, direction: Direction, channel: u8) {
        let control = Self::channel(tile, direction, channel);
        self.mask_write(tile, control, CHANNEL_RESET, CHANNEL_RESET);
        self.mask_write(tile, control, CHANNEL_RESET, 0);
    }

    /// Makes a shim channel issue task completion tokens when asked by
    /// [`start_dma`](Self::start_dma), to be waited on with [`Command::Sync`].
    pub fn enable_tokens(&mut self, tile: Tile, direction: Direction, channel: u8) {
        assert_eq!(
            tile.kind(),
            TileKind::Shim,
            "Only shim tasks can be waited on"
        );
        self.route_tokens(tile);
        let control = Self::channel(tile, direction, channel);
        self.mask_write(tile, control, 0x1F << 8, TOKEN_CONTROLLER << 8);
    }

    /// Queues a task on a DMA channel: `repeat` runs of the descriptor chain
    /// starting at `bd`, issuing a completion token if `token`.
    pub fn start_dma(
        &mut self,
        tile: Tile,
        direction: Direction,
        channel: u8,
        bd: u8,
        repeat: u8,
        token: bool,
    ) {
        assert!(repeat >= 1);
        let queue = Self::channel(tile, direction, channel) + 4;
        let value = (token as u32) << 31 | ((repeat - 1) as u32) << 16 | bd as u32;
        self.write(tile, queue, value);
    }

    pub fn wait_dma(&mut self, column: u8, direction: Direction, channel: u8) {
        self.commands.push(Command::Sync {
            column,
            direction,
            channel,
        });
    }

    pub fn set_lock(&mut self, tile: Tile, id: u8, value: u8) {
        let offset = layout(tile.kind()).locks + id as u32 * 0x10;
        self.write(tile, offset, value as u32);
    }
}
