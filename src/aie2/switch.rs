//! Stream switches: circuit-switched connections between ports of a tile.

use super::{Direction, Program, Tile, TileKind};

/// A port of a tile's stream switch. Neighbor ports connect to the
/// opposite port of the adjacent tile with the same index: `North(i)` of one
/// tile is `South(i)` of the tile above.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Port {
    Core,
    Dma(u8),
    South(u8),
    West(u8),
    North(u8),
    East(u8),
}

/// First index and count of each port group, as `[core, dma, south, west,
/// north, east]`, for the masters (outgoing) or slaves (incoming) of a tile.
fn groups(kind: TileKind, master: bool) -> [(u32, u32); 6] {
    match (kind, master) {
        (TileKind::Compute, true) => [(0, 1), (1, 2), (5, 4), (9, 4), (13, 6), (19, 4)],
        (TileKind::Compute, false) => [(0, 1), (1, 2), (5, 6), (11, 4), (15, 4), (19, 4)],
        (TileKind::Memory, true) => [(0, 0), (0, 6), (7, 4), (0, 0), (11, 6), (0, 0)],
        (TileKind::Memory, false) => [(0, 0), (0, 6), (7, 6), (0, 0), (13, 4), (0, 0)],
        (TileKind::Shim, true) => [(0, 0), (0, 0), (2, 6), (8, 4), (12, 6), (18, 4)],
        (TileKind::Shim, false) => [(0, 0), (0, 0), (2, 8), (10, 4), (14, 4), (18, 4)],
    }
}

impl Port {
    pub fn index(self, kind: TileKind, master: bool) -> u32 {
        let (group, i) = match self {
            Self::Core => (0, 0),
            Self::Dma(i) => (1, i),
            Self::South(i) => (2, i),
            Self::West(i) => (3, i),
            Self::North(i) => (4, i),
            Self::East(i) => (5, i),
        };
        let (first, count) = groups(kind, master)[group];
        assert!((i as u32) < count, "{self:?} is not a port of {kind:?}");
        first + i as u32
    }
}

fn base(kind: TileKind) -> u32 {
    match kind {
        TileKind::Memory => 0xB_0000,
        TileKind::Compute | TileKind::Shim => 0x3_F000,
    }
}

const ENABLE: u32 = 1 << 31;

impl Program {
    /// Connects incoming port `from` to outgoing port `to`. Several outgoing
    /// ports may take the same incoming one, which broadcasts it.
    pub fn connect(&mut self, tile: Tile, from: Port, to: Port) {
        let kind = tile.kind();
        let (slave, master) = (from.index(kind, false), to.index(kind, true));
        self.write(tile, base(kind) + master * 4, ENABLE | slave);
        self.write(tile, base(kind) + 0x100 + slave * 4, ENABLE);
    }

    /// Routes task completion tokens of a shim tile to the firmware: they
    /// are packets from the tile's control port, leaving through `South(0)`.
    pub(super) fn route_tokens(&mut self, tile: Tile) {
        const PACKET: u32 = 1 << 30;
        const TILE_CONTROL: u32 = 0;
        const SOUTH0: u32 = 2;
        // Master: arbiter 5, taking packets selected with "msel" 3.
        self.write(
            tile,
            base(TileKind::Shim) + SOUTH0 * 4,
            ENABLE | PACKET | 0b1000 << 3 | 5,
        );
        self.write(
            tile,
            base(TileKind::Shim) + 0x100 + TILE_CONTROL * 4,
            ENABLE | PACKET,
        );
        // Slot 0 of the control port: packet ID 0xF, exact match, to arbiter 5
        // with msel 3.
        let slot = 0xF << 24 | 0x1F << 16 | 1 << 8 | 3 << 4 | 5;
        self.write(
            tile,
            base(TileKind::Shim) + 0x200 + TILE_CONTROL * 0x10,
            slot,
        );
    }

    /// The switch port of a shim DMA channel, after routing it to the DMA:
    /// an incoming port for MM2S channels, an outgoing one for S2MM.
    pub fn shim_dma_port(&mut self, tile: Tile, direction: Direction, channel: u8) -> Port {
        assert_eq!(tile.kind(), TileKind::Shim);
        const MUX: u32 = 0x1_F000;
        const DEMUX: u32 = 0x1_F004;
        const DMA: u32 = 1;
        match (direction, channel) {
            (Direction::MM2S, 0) => {
                self.mask_write(tile, MUX, 3 << 10, DMA << 10);
                Port::South(3)
            }
            (Direction::MM2S, 1) => {
                self.mask_write(tile, MUX, 3 << 14, DMA << 14);
                Port::South(7)
            }
            (Direction::S2MM, 0) => {
                self.mask_write(tile, DEMUX, 3 << 4, DMA << 4);
                Port::South(2)
            }
            (Direction::S2MM, 1) => {
                self.mask_write(tile, DEMUX, 3 << 6, DMA << 6);
                Port::South(3)
            }
            _ => panic!("Shim tiles have two DMA channels each way"),
        }
    }
}
