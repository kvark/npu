//! Encodings of Hexagon instructions, derived from LLVM by
//! `tools/hexagon_isa.py`. Do not edit.

use super::asm::{Asm, D, Label, P, Q, R, V, W};

/// `immext`: bits 6 to 31 of the value go to these bits of the word.
pub(super) const IMMEXT: (u32, [u8; 26]) = (
    0x00000000,
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
        27,
    ],
);

/// `Rd = #i`: the word, and where the low 6 bits of `i` go.
#[allow(dead_code)]
pub(super) const TFRX: (u32, [u8; 6]) = (0x78000000, [5, 6, 7, 8, 9, 10]);
/// `Rd = add(pc, #i)`: the word, and where the low 6 bits of `i` go.
#[allow(dead_code)]
pub(super) const ADDPCX: (u32, [u8; 6]) = (0x6a490000, [7, 8, 9, 10, 11, 12]);

#[allow(dead_code)]
impl Asm {
    /// `nop`
    pub fn nop(&mut self) -> &mut Self {
        let word = 0x7f000000;
        self.emit(word)
    }
    /// `Rd = Rs`
    pub fn tfr(&mut self, d: R, s: R) -> &mut Self {
        let mut word = 0x70600000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd = #i`
    pub fn tfri(&mut self, d: R, i: i32) -> &mut Self {
        let mut word = 0x78000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(
            Self::field(i as i64, 16, 0, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 22, 23],
        );
        self.emit(word)
    }
    /// `Rd = add(Rs, Rt)`
    pub fn add(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xf3000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = add(Rs, #i)`
    pub fn addi(&mut self, d: R, s: R, i: i32) -> &mut Self {
        let mut word = 0xb0000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 16, 0, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 21, 22, 23, 24, 25, 26, 27],
        );
        self.emit(word)
    }
    /// `Rd = sub(Rt, Rs)`
    pub fn sub(&mut self, d: R, t: R, s: R) -> &mut Self {
        let mut word = 0xf3200000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd = mpyi(Rs, Rt)`
    pub fn mpyi(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xed000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = mpyi(Rs, #i)`
    pub fn mpyii(&mut self, d: R, s: R, i: u32) -> &mut Self {
        let mut word = 0xe0000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 8, 0, false),
            &[5, 6, 7, 8, 9, 10, 11, 12],
        );
        self.emit(word)
    }
    /// `Rd = add(pc, #i)`
    pub fn addpc(&mut self, d: R, i: u32) -> &mut Self {
        let mut word = 0x6a490000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(Self::field(i as i64, 6, 0, false), &[7, 8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = asl(Rs, #i)`
    pub fn asli(&mut self, d: R, s: R, i: u32) -> &mut Self {
        let mut word = 0x8c000040;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 5, 0, false), &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = lsr(Rs, #i)`
    pub fn lsri(&mut self, d: R, s: R, i: u32) -> &mut Self {
        let mut word = 0x8c000020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 5, 0, false), &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = asr(Rs, #i)`
    pub fn asri(&mut self, d: R, s: R, i: u32) -> &mut Self {
        let mut word = 0x8c000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 5, 0, false), &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = and(Rs, #i)`
    pub fn andi(&mut self, d: R, s: R, i: i32) -> &mut Self {
        let mut word = 0x76000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 10, 0, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 21],
        );
        self.emit(word)
    }
    /// `Rd = and(Rs, Rt)`
    pub fn and(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xf1000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = or(Rs, Rt)`
    pub fn or(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xf1200000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = xor(Rs, Rt)`
    pub fn xor(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xf1600000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = max(Rs, Rt)`
    pub fn max(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xd5c00000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = min(Rs, Rt)`
    pub fn min(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xd5a00000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd = mux(Pp, Rs, Rt)`
    pub fn mux(&mut self, d: R, p: P, s: R, t: R) -> &mut Self {
        let mut word = 0xf4000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(p.0 as u32, &[5, 6]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rdd = combine(Rs, Rt)`
    pub fn combine(&mut self, d: D, s: R, t: R) -> &mut Self {
        let mut word = 0xf5000000;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = memw(Rs + #i)`
    pub fn memw(&mut self, d: R, s: R, i: i32) -> &mut Self {
        let mut word = 0x91800000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 11, 2, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 26],
        );
        self.emit(word)
    }
    /// `memw(Rs + #i) = Rt`
    pub fn memw_st(&mut self, s: R, i: i32, t: R) -> &mut Self {
        let mut word = 0xa1800000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 11, 2, true),
            &[0, 1, 2, 3, 4, 5, 6, 7, 13, 25, 26],
        );
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rdd = memd(Rs + #i)`
    pub fn memd(&mut self, d: D, s: R, i: i32) -> &mut Self {
        let mut word = 0x91c00000;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 11, 3, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 26],
        );
        self.emit(word)
    }
    /// `memd(Rs + #i) = Rtt`
    pub fn memd_st(&mut self, s: R, i: i32, t: D) -> &mut Self {
        let mut word = 0xa1c00000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 11, 3, true),
            &[0, 1, 2, 3, 4, 5, 6, 7, 13, 25, 26],
        );
        word |= Self::scatter(t.0 as u32 >> 1, &[9, 10, 11, 12]);
        self.emit(word)
    }
    /// `l2fetch(Rs, Rtt)`
    pub fn l2fetch(&mut self, s: R, t: D) -> &mut Self {
        let mut word = 0xa6800000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32 >> 1, &[9, 10, 11, 12]);
        self.emit(word)
    }
    /// `barrier`
    pub fn barrier(&mut self) -> &mut Self {
        let word = 0xa8000000;
        self.emit(word)
    }
    /// `Rd = memw_locked(Rs)`
    pub fn memw_locked(&mut self, d: R, s: R) -> &mut Self {
        let mut word = 0x92000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `memw_locked(Rs, Pp) = Rt`
    pub fn memw_locked_st(&mut self, s: R, p: P, t: R) -> &mut Self {
        let mut word = 0xa0a00000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Pp = cmp.eq(Rs, Rt)`
    pub fn cmp_eq(&mut self, p: P, s: R, t: R) -> &mut Self {
        let mut word = 0xf2000000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Pp = cmp.eq(Rs, #i)`
    pub fn cmp_eqi(&mut self, p: P, s: R, i: i32) -> &mut Self {
        let mut word = 0x75000000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 10, 0, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 21],
        );
        self.emit(word)
    }
    /// `Pp = cmp.gt(Rs, Rt)`
    pub fn cmp_gt(&mut self, p: P, s: R, t: R) -> &mut Self {
        let mut word = 0xf2400000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Pp = cmp.gt(Rs, #i)`
    pub fn cmp_gti(&mut self, p: P, s: R, i: i32) -> &mut Self {
        let mut word = 0x75400000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 10, 0, true),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13, 21],
        );
        self.emit(word)
    }
    /// `Pp = cmp.gtu(Rs, Rt)`
    pub fn cmp_gtu(&mut self, p: P, s: R, t: R) -> &mut Self {
        let mut word = 0xf2600000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Pp = cmp.gtu(Rs, #i)`
    pub fn cmp_gtui(&mut self, p: P, s: R, i: u32) -> &mut Self {
        let mut word = 0x75800000;
        word |= Self::scatter(p.0 as u32, &[0, 1]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(
            Self::field(i as i64, 9, 0, false),
            &[5, 6, 7, 8, 9, 10, 11, 12, 13],
        );
        self.emit(word)
    }
    /// `jump o`
    pub fn jump(&mut self, o: Label) -> &mut Self {
        let word = 0x58000000;
        self.branch(
            word,
            o,
            22,
            2,
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            ],
        )
    }
    /// `if (Pp) jump:nt o`
    pub fn jump_if(&mut self, p: P, o: Label) -> &mut Self {
        let mut word = 0x5c000000;
        word |= Self::scatter(p.0 as u32, &[8, 9]);
        self.branch(
            word,
            o,
            15,
            2,
            &[1, 2, 3, 4, 5, 6, 7, 13, 16, 17, 18, 19, 20, 22, 23],
        )
    }
    /// `if (!Pp) jump:nt o`
    pub fn jump_unless(&mut self, p: P, o: Label) -> &mut Self {
        let mut word = 0x5c200000;
        word |= Self::scatter(p.0 as u32, &[8, 9]);
        self.branch(
            word,
            o,
            15,
            2,
            &[1, 2, 3, 4, 5, 6, 7, 13, 16, 17, 18, 19, 20, 22, 23],
        )
    }
    /// `call o`
    pub fn call(&mut self, o: Label) -> &mut Self {
        let word = 0x5a000000;
        self.branch(
            word,
            o,
            22,
            2,
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            ],
        )
    }
    /// `jumpr Rs`
    pub fn jumpr(&mut self, s: R) -> &mut Self {
        let mut word = 0x52800000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `callr Rs`
    pub fn callr(&mut self, s: R) -> &mut Self {
        let mut word = 0x50a00000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `loop0(o, Rs)`
    pub fn loop0(&mut self, o: Label, s: R) -> &mut Self {
        let mut word = 0x60000000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.branch(word, o, 7, 2, &[3, 4, 8, 9, 10, 11, 12])
    }
    /// `allocframe(#i)`
    pub fn allocframe(&mut self, i: u32) -> &mut Self {
        let mut word = 0xa09d0000;
        word |= Self::scatter(
            Self::field(i as i64, 11, 3, false),
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        );
        self.emit(word)
    }
    /// `deallocframe`
    pub fn deallocframe(&mut self) -> &mut Self {
        let word = 0x901e001e;
        self.emit(word)
    }
    /// `dealloc_return`
    pub fn dealloc_return(&mut self) -> &mut Self {
        let word = 0x961e001e;
        self.emit(word)
    }
    /// `Rd = sfadd(Rs, Rt)`
    pub fn sfadd(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xeb000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sfsub(Rs, Rt)`
    pub fn sfsub(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xeb000020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sfmpy(Rs, Rt)`
    pub fn sfmpy(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xeb400000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd += sfmpy(Rs, Rt)`
    pub fn sffma(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xef000080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd -= sfmpy(Rs, Rt)`
    pub fn sffms(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xef0000a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sfmax(Rs, Rt)`
    pub fn sfmax(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xeb800000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd, Pp = sfinvsqrta(Rs)`
    pub fn sfinvsqrta(&mut self, d: R, p: P, s: R) -> &mut Self {
        let mut word = 0x8be00000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(p.0 as u32, &[5, 6]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd, Pp = sfrecipa(Rs, Rt)`
    pub fn sfrecipa(&mut self, d: R, p: P, s: R, t: R) -> &mut Self {
        let mut word = 0xebe00080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(p.0 as u32, &[5, 6]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sffixupn(Rs, Rt)`
    pub fn sffixupn(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xebc00000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sffixupd(Rs, Rt)`
    pub fn sffixupd(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xebc00020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = sffixupr(Rs)`
    pub fn sffixupr(&mut self, d: R, s: R) -> &mut Self {
        let mut word = 0x8ba00000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd += sfmpy(Rs, Rt, Pp):scale`
    pub fn sffma_scale(&mut self, d: R, s: R, t: R, p: P) -> &mut Self {
        let mut word = 0xef600080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(p.0 as u32, &[5, 6]);
        self.emit(word)
    }
    /// `Rd -= sfmpy(Rs, Rt):lib`
    pub fn sffms_lib(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xef0000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd += sfmpy(Rs, Rt):lib`
    pub fn sffma_lib(&mut self, d: R, s: R, t: R) -> &mut Self {
        let mut word = 0xef0000c0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(t.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd = convert_w2sf(Rs)`
    pub fn w2sf(&mut self, d: R, s: R) -> &mut Self {
        let mut word = 0x8b400000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd = convert_sf2w(Rs)`
    pub fn sf2w(&mut self, d: R, s: R) -> &mut Self {
        let mut word = 0x8b800000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = vmem(Rs + #i)`
    pub fn vmem(&mut self, d: V, s: R, i: i32) -> &mut Self {
        let mut word = 0x28000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 4, 0, true), &[8, 9, 10, 13]);
        self.emit(word)
    }
    /// `vmem(Rs + #i) = Vt`
    pub fn vmem_st(&mut self, s: R, i: i32, t: V) -> &mut Self {
        let mut word = 0x28200000;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 4, 0, true), &[8, 9, 10, 13]);
        word |= Self::scatter(t.0 as u32, &[0, 1, 2, 3, 4]);
        self.emit(word)
    }
    /// `Vd = vmemu(Rs + #i)`
    pub fn vmemu(&mut self, d: V, s: R, i: i32) -> &mut Self {
        let mut word = 0x280000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 4, 0, true), &[8, 9, 10, 13]);
        self.emit(word)
    }
    /// `vmemu(Rs + #i) = Vt`
    pub fn vmemu_st(&mut self, s: R, i: i32, t: V) -> &mut Self {
        let mut word = 0x282000e0;
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 4, 0, true), &[8, 9, 10, 13]);
        word |= Self::scatter(t.0 as u32, &[0, 1, 2, 3, 4]);
        self.emit(word)
    }
    /// `Vd = vmem(Rx++#i)`
    pub fn vmem_pi(&mut self, d: V, x: R, i: i32) -> &mut Self {
        let mut word = 0x29000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(x.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 3, 0, true), &[8, 9, 10]);
        self.emit(word)
    }
    /// `vmem(Rx++#i) = Vt`
    pub fn vmem_st_pi(&mut self, x: R, i: i32, t: V) -> &mut Self {
        let mut word = 0x29200000;
        word |= Self::scatter(x.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 3, 0, true), &[8, 9, 10]);
        word |= Self::scatter(t.0 as u32, &[0, 1, 2, 3, 4]);
        self.emit(word)
    }
    /// `Vd = vmemu(Rx++#i)`
    pub fn vmemu_pi(&mut self, d: V, x: R, i: i32) -> &mut Self {
        let mut word = 0x290000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(x.0 as u32, &[16, 17, 18, 19, 20]);
        word |= Self::scatter(Self::field(i as i64, 3, 0, true), &[8, 9, 10]);
        self.emit(word)
    }
    /// `Vd = vsplat(Rs)`
    pub fn vsplat(&mut self, d: V, s: R) -> &mut Self {
        let mut word = 0x19a00020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = Vu`
    pub fn vassign(&mut self, d: V, u: V) -> &mut Self {
        let mut word = 0x1e0320e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Rd.w = vextract(Vu, Rs)`
    pub fn vextract(&mut self, d: R, u: V, s: R) -> &mut Self {
        let mut word = 0x92000020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(s.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = vand(Vu, Vv)`
    pub fn vand(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c2000a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = vor(Vu, Vv)`
    pub fn vor(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c2000c0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = vxor(Vu, Vv)`
    pub fn vxor(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c2000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vadd(Vu.w, Vv.w)`
    pub fn vadd_w(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c400000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vsub(Vu.w, Vv.w)`
    pub fn vsub_w(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c4000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.h = vadd(Vu.h, Vv.h)`
    pub fn vadd_h(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.h = vsub(Vu.h, Vv.h)`
    pub fn vsub_h(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c4000c0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.h = vasl(Vu.h, Rt)`
    pub fn vasl_h(&mut self, d: V, u: V, t: R) -> &mut Self {
        let mut word = 0x19800000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.h = vasl(Vu.h, Vv.h)`
    pub fn vasl_hv(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa000a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.h = vabs(Vu.h)`
    pub fn vabs_h(&mut self, d: V, u: V) -> &mut Self {
        let mut word = 0x1e000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vd.uh = vcl0(Vu.uh)`
    pub fn vcl0_h(&mut self, d: V, u: V) -> &mut Self {
        let mut word = 0x1e0200e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vd.uh = vmin(Vu.uh, Vv.uh)`
    pub fn vmin_uh(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1f000040;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vasl(Vu.w, Rt)`
    pub fn vasl_w(&mut self, d: V, u: V, t: R) -> &mut Self {
        let mut word = 0x196000e0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vasr(Vu.w, Rt)`
    pub fn vasr_w(&mut self, d: V, u: V, t: R) -> &mut Self {
        let mut word = 0x196000a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.uw = vlsr(Vu.uw, Rt)`
    pub fn vlsr_w(&mut self, d: V, u: V, t: R) -> &mut Self {
        let mut word = 0x19800020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vlsr(Vu.w, Vv.w)`
    pub fn vlsr_wv(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa00020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vasl(Vu.w, Vv.w)`
    pub fn vasl_wv(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa00080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.uw = vcl0(Vu.uw)`
    pub fn vcl0_w(&mut self, d: V, u: V) -> &mut Self {
        let mut word = 0x1e0200a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vd.w = vmax(Vu.w, Vv.w)`
    pub fn vmax_w(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1f200000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w = vmin(Vu.w, Vv.w)`
    pub fn vmin_w(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1f000080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vdd.h = vunpack(Vu.b)`
    pub fn vunpack_b(&mut self, d: W, u: V) -> &mut Self {
        let mut word = 0x1e010040;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vdd.w = vunpack(Vu.h)`
    pub fn vunpack_h(&mut self, d: W, u: V) -> &mut Self {
        let mut word = 0x1e010060;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vd.h = vpacke(Vu.w, Vv.w)`
    pub fn vpacke_w(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fc00060;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.b = vpacke(Vu.h, Vv.h)`
    pub fn vpacke_h(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fc00040;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vdd = vshuff(Vu, Vv, Rt)`
    pub fn vshuff(&mut self, d: W, u: V, v: V, t: R) -> &mut Self {
        let mut word = 0x1b002060;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[19, 20, 21, 22, 23]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18]);
        self.emit(word)
    }
    /// `Vdd = vdeal(Vu, Vv, Rt)`
    pub fn vdeal(&mut self, d: W, u: V, v: V, t: R) -> &mut Self {
        let mut word = 0x1b002080;
        word |= Self::scatter(d.0 as u32 >> 1, &[1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[19, 20, 21, 22, 23]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18]);
        self.emit(word)
    }
    /// `Vd = vror(Vu, Rt)`
    pub fn vror(&mut self, d: V, u: V, t: R) -> &mut Self {
        let mut word = 0x19600020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = valign(Vu, Vv, Rt)`
    pub fn valign(&mut self, d: V, u: V, v: V, t: R) -> &mut Self {
        let mut word = 0x1b000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[19, 20, 21, 22, 23]);
        word |= Self::scatter(t.0 as u32, &[16, 17, 18]);
        self.emit(word)
    }
    /// `Vd.w = vrmpy(Vu.b, Vv.b)`
    pub fn vrmpy_bb(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c000020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.w += vrmpy(Vu.b, Vv.b)`
    pub fn vrmpy_bb_acc(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1c002020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Qq = vcmp.gt(Vu.sf, Vv.sf)`
    pub fn vcmp_gt_sf(&mut self, q: Q, u: V, v: V) -> &mut Self {
        let mut word = 0x1c802070;
        word |= Self::scatter(q.0 as u32, &[0, 1]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Qq = vcmp.gt(Vu.w, Vv.w)`
    pub fn vcmp_gt_w(&mut self, q: Q, u: V, v: V) -> &mut Self {
        let mut word = 0x1f800018;
        word |= Self::scatter(q.0 as u32, &[0, 1]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd = vmux(Qq, Vu, Vv)`
    pub fn vmux(&mut self, d: V, q: Q, u: V, v: V) -> &mut Self {
        let mut word = 0x1ee02000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(q.0 as u32, &[5, 6]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vadd(Vu.sf, Vv.sf)`
    pub fn vadd_sf_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa02020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vadd(Vu.qf32, Vv.qf32)`
    pub fn vadd_qf_qf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa02000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vadd(Vu.qf32, Vv.sf)`
    pub fn vadd_qf_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa02040;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vsub(Vu.sf, Vv.sf)`
    pub fn vsub_sf_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa02080;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vsub(Vu.qf32, Vv.qf32)`
    pub fn vsub_qf_qf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa02060;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vsub(Vu.qf32, Vv.sf)`
    pub fn vsub_qf_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fa020a0;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vmpy(Vu.sf, Vv.sf)`
    pub fn vmpy_sf_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fe02020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.qf32 = vmpy(Vu.qf32, Vv.qf32)`
    pub fn vmpy_qf_qf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fe02000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.sf = Vu.qf32`
    pub fn vconv_sf_qf(&mut self, d: V, u: V) -> &mut Self {
        let mut word = 0x1e042000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        self.emit(word)
    }
    /// `Vd.sf = vmax(Vu.sf, Vv.sf)`
    pub fn vmax_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fc02020;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Vd.sf = vmin(Vu.sf, Vv.sf)`
    pub fn vmin_sf(&mut self, d: V, u: V, v: V) -> &mut Self {
        let mut word = 0x1fc02040;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(u.0 as u32, &[8, 9, 10, 11, 12]);
        word |= Self::scatter(v.0 as u32, &[16, 17, 18, 19, 20]);
        self.emit(word)
    }
    /// `Rd = ##i`
    pub fn tfrx(&mut self, d: R, i: u32) -> &mut Self {
        self.extend(i);
        let mut word = 0x78000000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(i & 0x3f, &[5, 6, 7, 8, 9, 10]);
        self.emit(word)
    }
    /// `Rd = add(pc, ##i)`
    pub fn addpcx(&mut self, d: R, i: u32) -> &mut Self {
        self.extend(i);
        let mut word = 0x6a490000;
        word |= Self::scatter(d.0 as u32, &[0, 1, 2, 3, 4]);
        word |= Self::scatter(i & 0x3f, &[7, 8, 9, 10, 11, 12]);
        self.emit(word)
    }
}
