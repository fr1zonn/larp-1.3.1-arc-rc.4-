//! Four bytes packed into a dword, kept from a fault of Intel's compiler.
//!
//! `x >> 24 | (x >> 8 & 0xFF00) | (x << 8 & 0xFF0000) | x << 24` and every like sum of four
//! bytes that each move come out with the lowest byte unmoved (`x & 0xFF` here) on an Arc
//! B580 (driver 32.0.101.9175): the compiler knows the pattern and drops that byte's shift.
//! It knows it only where the mask is the `and`'s second operand. With the mask first, the
//! same `and`, the code is right: 0 of 548 selectors of `v_perm_b32` wrong where 80 were
//! (`lower/perm.rs`, `perm_b32_constant_and_dynamic_selectors_match_rdna2` and
//! `packed_bytes_each_moved_are_right_on_the_card`).

use super::{Bin, Module, Op, V};

impl Module {
    /// Every `and` with the mask of one of the two middle bytes has the mask first; how many
    /// were turned round.
    pub(crate) fn byte_masks_first(&mut self) -> usize {
        let mut turned = 0;
        for at in 0..self.blocks.len() {
            for k in 0..self.blocks[at].body.len() {
                let i = self.blocks[at].body[k] as usize;
                let Op::Bin(Bin::And, x, mask) = self.insts[i].op else { continue };
                let value = |v: V| self.int_value(v).map(|k| k as u32);
                if value(x).is_none() && matches!(value(mask), Some(0xFF00 | 0xFF_0000)) {
                    self.insts[i].op = Op::Bin(Bin::And, mask, x);
                    turned += 1;
                }
            }
        }
        turned
    }
}
