//! The D3D9 multiply (`v_mul_legacy_f32`: zero times anything is +0) by blocks.
//!
//! The lowering gives each one as two compares, an `or`, a product and a select. On a card
//! without such an instruction (Intel's) a chain of them costs about 2.4 times the plain
//! products, and no cheaper form of one multiply alone is exact
//! (`larp-gpu` `rt_wave_test::legacy_mul_forms_cost`). A block's multiplies together have one:
//!
//! - `fma(a, b, +0.0)` is the legacy product of every two finite factors, the sign of a zero
//!   included. (A negative product below the least float is -0 by the rule and +0 here:
//!   `rt_wave_test::fma_with_zero_is_the_legacy_multiply_of_finite_factors`, which also shows why
//!   the call is marked precise.) Where a zero meets an infinity it is a NaN, where the rule
//!   gives +0.
//! - A NaN stays one through sums, products, square roots and selects. So the values that leave
//!   such a chain (read by a compare, a minimum, a store, another block) tell whether any
//!   product in it was one the two forms disagree on: none was where none of them is a NaN.
//!
//! Each piece of a block computes its chain with the fused form, asks once whether a value that
//! leaves it is a NaN, and only where one is computes the piece again with the rule itself,
//! behind a branch. A lane that does not need it keeps the fused results either way.

use super::{Attr, Bin, Func, FxHashMap, Inst, Module, Op, Term, V, for_each_operand, pred};
use super::opt::{Effect, map_operands};

/// Legacy multiplies a piece has to have for the question and the branch to pay.
const LEAST: usize = 8;

/// How an instruction of a piece is tied to its legacy multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tie {
    /// A NaN one of them makes reaches this value.
    Carries,
    /// Reads such a value or one made of it, and may hide the NaN.
    Reads,
}

/// A legacy multiply: its factors, and whether `fma` gives it for every value of them.
#[derive(Debug, Clone)]
struct Product {
    a: V,
    b: V,
    always: bool,
    /// The compares, the `or` and the product it is made of.
    parts: Vec<u32>,
}

/// What the pass did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Done {
    /// Multiplies now `fma(a, b, 0)`.
    pub fused: usize,
    /// Multiplies left as they were.
    pub left: usize,
    /// Pieces with a question and a second computation.
    pub pieces: usize,
    /// Values asked whether they are NaNs.
    pub asked: usize,
}

/// Whether the result of `f` (called with `opcode`) is a NaN for every NaN argument.
fn keeps_nan(f: &Func, opcode: Option<i64>) -> bool {
    match f.name.as_str() {
        // FAbs, Sqrt, Rsqrt
        "dx.op.unary.f32" => matches!(opcode, Some(6 | 24 | 25)),
        // FMad
        "dx.op.tertiary.f32" => opcode == Some(46),
        _ => false,
    }
}

/// Whether a call can be made a second time in a branch some lanes take: not a wave's or a
/// quad's, not one that reads the neighbours' values (derivatives), not a handle.
fn repeatable(f: &Func, effect: Effect, opcode: Option<i64>) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    matches!(effect, Effect::Pure | Effect::Reads)
        && !["sample.", "sampleBias", "sampleCmp.", "sampleCmpBias", "calculateLOD", "createHandle", "annotateHandle"]
            .iter()
            .any(|p| name.starts_with(p))
        // DerivCoarseX .. DerivFineY
        && !(name.starts_with("unary") && matches!(opcode, Some(83..=86)))
}

impl Module {
    fn opcode(&self, args: &[V]) -> Option<i64> {
        self.int_value(*args.first()?)
    }

    /// Marks every fused multiply-add of the program (`v_fma_f32`, `v_fmac_f32`) precise: one
    /// rounding, as the console's. Unmarked, the driver's compiler may round the product too,
    /// and does so or not by the code around it, which the pass below changes.
    pub(crate) fn precise_fmas(&mut self) {
        // (the constant the marks' node holds)
        self.i32(1);
        let Some(&f) = self.func_ids.get("dx.op.tertiary.f32") else { return };
        for i in self.blocks.iter().flat_map(|b| &b.body) {
            if let Op::Call(g, args) = &self.insts[*i as usize].op
                && *g == f
                && self.opcode(args) == Some(46)
            {
                self.precise.push(*i);
            }
        }
    }

    /// `i` as a legacy multiply.
    fn legacy_product(&self, i: u32) -> Option<Product> {
        let f32t = self.ty_f32?;
        let Inst { ty, op: Op::Select(V::Inst(cond), zero, V::Inst(product)) } = self.insts[i as usize] else {
            return None;
        };
        let is_zero = |v: V| self.float_k(v).is_some_and(|k| k.to_bits() == 0);
        if ty != f32t || !is_zero(zero) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[product as usize].op else { return None };
        let asks_zero = |v: V| -> Option<V> {
            let V::Inst(c) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[c as usize].op else { return None };
            // (either zero: `x == -0.0` holds for both too)
            self.float_k(y).is_some_and(|k| k == 0.0).then_some(x)
        };
        let normal = |v: V| self.float_k(v).is_some_and(|k| k.is_normal());
        match self.insts[cond as usize].op {
            Op::Bin(Bin::Or, l, r) => {
                let (x, y) = (asks_zero(l)?, asks_zero(r)?);
                if (x, y) != (a, b) && (x, y) != (b, a) {
                    return None;
                }
                let (V::Inst(l), V::Inst(r)) = (l, r) else { return None };
                let always = normal(a) || normal(b);
                Some(Product { a, b, always, parts: vec![product, cond, l, r] })
            }
            // the other factor a constant neither zero nor infinite
            Op::Cmp(..) => {
                let x = asks_zero(V::Inst(cond))?;
                let other = if x == a { b } else if x == b { a } else { return None };
                normal(other).then(|| Product { a, b, always: true, parts: vec![product, cond] })
            }
            _ => None,
        }
    }

    /// The legacy multiplies of the program as fused ones ([`self`](super::legacy)): those with a
    /// constant factor alone, the others by pieces of a block with at least [`LEAST`]. The
    /// instructions nothing reads any more are left for the dead-code pass.
    pub(crate) fn legacy_by_blocks(&mut self) -> Done {
        let mut done = Done::default();
        let Some(f32t) = self.ty_f32 else { return done };
        let mut products: FxHashMap<u32, Product> = FxHashMap::default();
        let mut parts: Vec<u32> = Vec::new();
        for block in &self.blocks {
            for &i in &block.body {
                if let Some(p) = self.legacy_product(i) {
                    parts.extend(&p.parts);
                    products.insert(i, p);
                }
            }
        }
        if products.is_empty() {
            return done;
        }
        // The parts only legacy multiplies read: gone with them.
        let mut inner = vec![false; self.insts.len()];
        for &p in &parts {
            inner[p as usize] = true;
        }
        loop {
            let mut changed = false;
            let keep = |inner: &mut Vec<bool>, v: V| {
                if let V::Inst(i) = v
                    && std::mem::replace(&mut inner[i as usize], false)
                {
                    return true;
                }
                false
            };
            for b in 0..self.blocks.len() {
                let block = &self.blocks[b];
                for &i in block.phis.iter().chain(&block.body) {
                    if inner[i as usize] || products.contains_key(&i) {
                        continue;
                    }
                    for_each_operand(&self.insts[i as usize].op, |v| changed |= keep(&mut inner, v));
                }
                if let Some(Term::CondBr(c, ..)) = block.term {
                    changed |= keep(&mut inner, c);
                }
            }
            // (what a part that stays reads stays: the loop above sees it next time)
            if !changed {
                break;
            }
        }
        // (the constant the marks' node holds)
        self.i32(1);
        let i32t = self.int(32);
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(fty);
        let fused = self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false);
        let V::Func(fused) = fused else { return done };
        let effects = self.effects();
        let blocks = self.blocks.len();
        for b in 0..blocks {
            let mut at = b;
            let mut from = 0;
            while let Some((end, ties)) = self.piece(at, from, &products, &inner, &effects) {
                let next = self.fuse_piece(at, from, end, &ties, &mut products, fused, &mut done);
                (at, from) = next;
            }
        }
        done
    }

    /// From instruction `from` of block `b`: where the next piece ends (before an instruction
    /// that reads what its multiplies make and cannot run twice, or a write behind a read that
    /// would run again), with the tie of each of its instructions; `None` at the block's end.
    fn piece(
        &self,
        b: usize,
        from: usize,
        products: &FxHashMap<u32, Product>,
        inner: &[bool],
        effects: &[Effect],
    ) -> Option<(usize, FxHashMap<u32, Tie>)> {
        let body = &self.blocks[b].body;
        if from >= body.len() {
            return None;
        }
        let mut ties: FxHashMap<u32, Tie> = FxHashMap::default();
        let mut reads = false;
        for (k, &i) in body.iter().enumerate().skip(from) {
            if inner.get(i as usize).copied().unwrap_or(false) {
                continue;
            }
            let op = &self.insts[i as usize].op;
            if let Some(p) = products.get(&i) {
                let carried = [p.a, p.b].into_iter().any(|v| matches!(v, V::Inst(x) if ties.contains_key(&x)));
                if !p.always || carried {
                    ties.insert(i, Tie::Carries);
                }
                continue;
            }
            let (mut tied, mut carried) = (false, false);
            for_each_operand(op, |v| {
                if let V::Inst(x) = v
                    && let Some(&t) = ties.get(&x)
                {
                    tied = true;
                    carried |= t == Tie::Carries;
                }
            });
            let effect = self.class(effects, i);
            if effect == Effect::Writes && (tied || reads) {
                return Some((k.max(from + 1), ties));
            }
            if !tied {
                continue;
            }
            let (again, keeps) = match op {
                Op::Call(f, args) => {
                    let (f, code) = (&self.funcs[*f as usize], self.opcode(args));
                    (repeatable(f, effect, code), keeps_nan(f, code))
                }
                Op::Bin(op, ..) => {
                    let float = Some(self.insts[i as usize].ty) == self.ty_f32;
                    (true, float && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv))
                }
                // (a condition made of such values reads values that were asked about)
                Op::Select(..) => (true, Some(self.insts[i as usize].ty) == self.ty_f32),
                Op::Phi(_) => (false, false),
                Op::Load(_) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Gep(..) => (true, false),
                _ => (false, false),
            };
            if !again {
                return Some((k.max(from + 1), ties));
            }
            reads |= effect == Effect::Reads;
            ties.insert(i, if carried && keeps { Tie::Carries } else { Tie::Reads });
        }
        Some((body.len(), ties))
    }

    /// Fuses the multiplies of instructions `from..end` of block `b`; the block and the
    /// instruction in it the next piece starts at: the block behind the branch, which has the
    /// rest of `b`, where this piece got one.
    #[allow(clippy::too_many_arguments)]
    fn fuse_piece(
        &mut self,
        b: usize,
        from: usize,
        end: usize,
        ties: &FxHashMap<u32, Tie>,
        products: &mut FxHashMap<u32, Product>,
        fused: u32,
        done: &mut Done,
    ) -> (usize, usize) {
        let piece: Vec<u32> = self.blocks[b].body[from..end].to_vec();
        let (zero, code) = (self.f32(0), self.i32(46));
        let fma = |p: &Product| Op::Call(fused, vec![code, p.a, p.b, zero]);
        // Those no value of the factors makes different, wherever they are.
        for &i in &piece {
            if let Some(p) = products.get(&i)
                && p.always
            {
                self.insts[i as usize].op = fma(p);
                self.precise.push(i);
                done.fused += 1;
            }
        }
        let own: Vec<u32> = piece
            .iter()
            .copied()
            .filter(|i| products.get(i).is_some_and(|p| !p.always))
            .collect();
        if own.len() < LEAST {
            return (b, end + self.leave(b, &piece, &own, products, done));
        }
        // What leaves the piece, and what of it has to be asked whether it is a NaN: a carrying
        // value read by anything that may hide one.
        let within: FxHashMap<u32, ()> = piece.iter().map(|&i| (i, ())).collect();
        let mut out: FxHashMap<u32, ()> = FxHashMap::default();
        let mut ask: FxHashMap<u32, ()> = FxHashMap::default();
        let carries = |v: V| matches!(v, V::Inst(x) if ties.get(&x) == Some(&Tie::Carries));
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                if !within.contains_key(&i) {
                    // (a product's compares may be in this piece, shared with another's)
                    let factors = products.get(&i).map_or([zero; 2], |p| [p.a, p.b]);
                    let mut seen = |v: V| {
                        if let V::Inst(x) = v
                            && ties.contains_key(&x)
                        {
                            out.insert(x, ());
                            if carries(v) {
                                ask.insert(x, ());
                            }
                        }
                    };
                    for_each_operand(op, &mut seen);
                    factors.into_iter().for_each(seen);
                } else if ties.get(&i) == Some(&Tie::Reads) {
                    for_each_operand(op, |v| {
                        if let V::Inst(x) = v
                            && carries(v)
                        {
                            ask.insert(x, ());
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = block.term
                && ties.contains_key(&c)
            {
                out.insert(c, ());
            }
        }
        // A value whose NaN another asked one has for sure (a sum's or a product's operand, not
        // a select's, which may take the other) need not be asked itself.
        let mut told: FxHashMap<u32, ()> = FxHashMap::default();
        for &i in piece.iter().rev() {
            let shown = ask.contains_key(&i) || told.contains_key(&i);
            let op = &self.insts[i as usize].op;
            if !shown || ties.get(&i) != Some(&Tie::Carries) || (matches!(op, Op::Select(..)) && !products.contains_key(&i)) {
                continue;
            }
            let mut tell = |v: V| {
                if let V::Inst(x) = v
                    && carries(v)
                {
                    told.insert(x, ());
                }
            };
            match products.get(&i) {
                Some(p) => [p.a, p.b].into_iter().for_each(tell),
                None => for_each_operand(op, &mut tell),
            }
        }
        let asked: Vec<u32> = piece
            .iter()
            .copied()
            .filter(|i| ask.contains_key(i) && !told.contains_key(i))
            .collect();
        // Each multiply loses two compares, an `or` and a select; a question is half a compare
        // and half an `or`, the branch a few instructions more.
        if asked.is_empty() || 4 * own.len() <= asked.len() + 8 {
            return (b, end + self.leave(b, &piece, &own, products, done));
        }
        done.fused += own.len();
        done.pieces += 1;
        done.asked += asked.len();

        let rest = self.blocks[b].body.split_off(end);
        let (slow, join) = (self.new_block(), self.new_block());
        // The piece again, by the rule.
        let mut again: FxHashMap<u32, V> = FxHashMap::default();
        for &i in &piece {
            if !ties.contains_key(&i) {
                continue;
            }
            let mapped = |v: V| match v {
                V::Inst(x) => again.get(&x).copied().unwrap_or(v),
                _ => v,
            };
            let made = match products.get(&i) {
                Some(p) if !p.always => {
                    let (x, y) = (mapped(p.a), mapped(p.b));
                    let m = self.bin(slow, Bin::Mul, x, y);
                    let xz = self.cmp(slow, pred::OEQ, x, zero);
                    let yz = self.cmp(slow, pred::OEQ, y, zero);
                    let z = self.bin(slow, Bin::Or, xz, yz);
                    self.select(slow, z, zero, m)
                }
                _ => {
                    let Inst { ty, mut op } = self.insts[i as usize].clone();
                    map_operands(&mut op, mapped);
                    let made = self.push(slow, ty, op);
                    if let V::Inst(new) = made
                        && self.precise.contains(&i)
                    {
                        self.precise.push(new);
                    }
                    made
                }
            };
            again.insert(i, made);
        }
        self.blocks[slow].term = Some(Term::Br(join));
        for &i in &own {
            self.insts[i as usize].op = fma(&products[&i]);
            self.precise.push(i);
        }
        let mut bad: Option<V> = None;
        for two in asked.chunks(2) {
            let (x, y) = (V::Inst(two[0]), V::Inst(*two.last().expect("one or two")));
            let nan = self.cmp(b, pred::UNO, x, y);
            bad = Some(match bad {
                Some(so_far) => self.bin(b, Bin::Or, so_far, nan),
                None => nan,
            });
        }
        let was = self.blocks[b].term;
        self.blocks[b].term = Some(Term::CondBr(bad.expect("something asked"), slow, join));
        // The rest of the block, behind the branch.
        for s in super::successors(was).iter().copied().collect::<Vec<_>>() {
            for p in self.blocks[s].phis.clone() {
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    for (_, block) in incoming.iter_mut().filter(|x| x.1 == b) {
                        *block = join;
                    }
                }
            }
        }
        self.blocks[join].body = rest;
        self.blocks[join].term = was;
        // What leaves the piece is joined there.
        let mut joined: FxHashMap<u32, V> = FxHashMap::default();
        for &i in piece.iter().filter(|i| out.contains_key(i)) {
            let phi = self.phi(join, self.insts[i as usize].ty);
            self.set_phi(phi, vec![(V::Inst(i), b), (again[&i], slow)]);
            joined.insert(i, phi);
        }
        let new: Vec<V> = joined.values().copied().collect();
        for n in 0..self.blocks.len() {
            if n == slow {
                continue;
            }
            let block = &self.blocks[n];
            let mut readers: Vec<u32> = block.phis.iter().chain(&block.body).copied().collect();
            if n == b {
                // (the piece itself, and the question behind it)
                readers = block.phis.iter().chain(&block.body[..from]).copied().collect();
            }
            for i in readers {
                if new.contains(&V::Inst(i)) {
                    continue;
                }
                map_operands(&mut self.insts[i as usize].op, |v| match v {
                    V::Inst(x) => joined.get(&x).copied().unwrap_or(v),
                    _ => v,
                });
            }
            if n != b
                && let Some(Term::CondBr(V::Inst(c), ..)) = &self.blocks[n].term
                && let Some(&v) = joined.get(c)
                && let Some(Term::CondBr(was, ..)) = &mut self.blocks[n].term
            {
                *was = v;
            }
        }
        for (_, p) in products.iter_mut().filter(|p| !within.contains_key(p.0)) {
            for v in [&mut p.a, &mut p.b] {
                if let V::Inst(x) = *v
                    && let Some(&new) = joined.get(&x)
                {
                    *v = new;
                }
            }
        }
        (join, 0)
    }

    /// Leaves the multiplies `own` of `piece` (in block `b`) to the rule. One made of
    /// instructions of an earlier piece, which may have read a fused value there, gets its own:
    /// how many instructions that puts into the piece.
    fn leave(&mut self, b: usize, piece: &[u32], own: &[u32], products: &FxHashMap<u32, Product>, done: &mut Done) -> usize {
        done.left += own.len();
        let mut put = 0;
        let zero = self.f32(0);
        for &i in own {
            let p = &products[&i];
            if p.parts.iter().all(|x| piece.contains(x)) {
                continue;
            }
            let behind = self.blocks[b].body.len();
            let m = self.bin(b, Bin::Mul, p.a, p.b);
            let az = self.cmp(b, pred::OEQ, p.a, zero);
            let bz = self.cmp(b, pred::OEQ, p.b, zero);
            let z = self.bin(b, Bin::Or, az, bz);
            self.insts[i as usize].op = Op::Select(z, zero, m);
            let body = &mut self.blocks[b].body;
            let new = body.split_off(behind);
            let at = body.iter().position(|&x| x == i).expect("in its block");
            put += new.len();
            body.splice(at..at, new);
        }
        put
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Cast, Const, TypeDef};
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (self.0 >> 33) as u32
        }
        fn below(&mut self, n: usize) -> usize {
            self.next() as usize % n
        }
        /// A float of every class, zeros and infinities often.
        fn float(&mut self) -> u32 {
            let sign = self.next() << 31;
            match self.below(12) {
                0 | 1 => sign,
                2 => sign | 0x7F80_0000,
                3 => 0x7FC0_0000,
                4 => sign | 0x3F80_0000,
                5 => sign | 0x7F00_0000 | (self.next() & 0x7F_FFFF),
                _ => sign | (0x3F00_0000 + (self.next() & 0x00FF_FFFF)),
            }
        }
    }

    const F32_UNARY: [u32; 3] = [6, 24, 25];

    fn op(m: &mut Module, b: usize, name: &str, attr: Attr, ret: super::super::Ty, code: u32, args: &[V]) -> V {
        let mut params = vec![m.int(32)];
        params.extend(args.iter().map(|&a| m.type_of(a)));
        let ty = m.func_ty(ret, params);
        m.ptr(ty);
        let f = m.function(name, ty, Some(attr), false);
        let mut all = vec![m.i32(code)];
        all.extend_from_slice(args);
        m.call(b, f, all)
    }

    /// A multiply as `lower::Lower::legacy_mul` gives it.
    fn legacy(m: &mut Module, b: usize, x: V, y: V) -> V {
        let product = m.bin(b, Bin::Mul, x, y);
        let zero = m.f32(0);
        let xz = m.cmp(b, pred::OEQ, x, zero);
        let yz = m.cmp(b, pred::OEQ, y, zero);
        let z = m.bin(b, Bin::Or, xz, yz);
        m.select(b, z, zero, product)
    }

    /// A program of random float code with legacy multiplies, compares, minima, outputs and
    /// reads between them, and a loop or a branch; its number of inputs and outputs.
    fn program(seed: u64) -> Module {
        let r = &mut Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut m = Module::default();
        let (void, f32t) = (m.void(), m.float());
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let entry = m.new_block();
        let mut pool: Vec<V> = (0..8)
            .map(|k| {
                let at = m.i32(k);
                op(&mut m, entry, "dx.op.loadInput.f32", Attr::ReadNone, f32t, 4, &[at])
            })
            .collect();
        for bits in [0x4000_0000, 0xBF80_0000, 0] {
            pool.push(m.f32(bits));
        }
        let mut outputs = 0;
        let code = |m: &mut Module, r: &mut Rng, b: usize, pool: &mut Vec<V>, outputs: &mut u32, n: usize| {
            for _ in 0..n {
                let (x, y, z) = (pool[r.below(pool.len())], pool[r.below(pool.len())], pool[r.below(pool.len())]);
                let v = match r.below(26) {
                    0..=12 => legacy(m, b, x, y),
                    13 | 14 => m.bin(b, Bin::Add, x, y),
                    15 => m.bin(b, Bin::Sub, x, y),
                    16 => m.bin(b, Bin::Mul, x, y),
                    17 => op(m, b, "dx.op.tertiary.f32", Attr::ReadNone, f32t, 46, &[x, y, z]),
                    18 => op(m, b, "dx.op.binary.f32", Attr::ReadNone, f32t, 35 + (r.next() & 1), &[x, y]),
                    19 => op(m, b, "dx.op.unary.f32", Attr::ReadNone, f32t, F32_UNARY[r.below(3)], &[x]),
                    20 => {
                        let c = m.cmp(b, pred::OLT, x, y);
                        m.select(b, c, y, z)
                    }
                    // a compare of a factor, shared with the multiplies of it, for something else
                    21 => {
                        let zero = m.f32(0);
                        let c = m.cmp(b, pred::OEQ, x, zero);
                        m.select(b, c, y, x)
                    }
                    22 => {
                        let (i32t, f32t) = (m.int(32), m.float());
                        let bits = m.cast(b, Cast::Bitcast, x, i32t);
                        let one = m.i32(1);
                        let bits = m.bin(b, Bin::Xor, bits, one);
                        m.cast(b, Cast::Bitcast, bits, f32t)
                    }
                    // a quad's value, which has to be the first computation's
                    23 => op(m, b, "dx.op.quadOp.f32", Attr::NoUnwind, f32t, 123, &[x]),
                    24 => op(m, b, "dx.op.rawBufferLoad.f32", Attr::ReadOnly, f32t, 139, &[x]),
                    _ => {
                        let at = m.i32(*outputs);
                        *outputs += 1;
                        let void = m.void();
                        op(m, b, "dx.op.storeOutput.f32", Attr::NoUnwind, void, 5, &[at, x]);
                        continue;
                    }
                };
                pool.push(v);
            }
        };
        let n = 10 + r.below(90);
        code(&mut m, r, entry, &mut pool, &mut outputs, n);
        // A loop of three rounds, with a float carried around it.
        let (head, side, latch, exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(head));
        let i32t = m.int(32);
        let (round, carried) = (m.phi(head, i32t), m.phi(head, f32t));
        let first = pool[r.below(pool.len())];
        pool.push(carried);
        let n = r.below(80);
        code(&mut m, r, head, &mut pool, &mut outputs, n);
        let (x, y) = (pool[r.below(pool.len())], pool[r.below(pool.len())]);
        let c = m.cmp(head, pred::OGT, x, y);
        m.terminate(head, Term::CondBr(c, side, latch));
        let mut inside = pool.clone();
        let n = r.below(60);
        code(&mut m, r, side, &mut inside, &mut outputs, n);
        m.terminate(side, Term::Br(latch));
        let met = m.phi(latch, f32t);
        m.set_phi(met, vec![(pool[r.below(pool.len())], head), (inside[r.below(inside.len())], side)]);
        pool.push(met);
        let n = r.below(40);
        code(&mut m, r, latch, &mut pool, &mut outputs, n);
        let (zero, one, three) = (m.i32(0), m.i32(1), m.i32(3));
        let next = m.bin(latch, Bin::Add, round, one);
        let last = pool[r.below(pool.len())];
        m.set_phi(round, vec![(zero, entry), (next, latch)]);
        m.set_phi(carried, vec![(first, entry), (last, latch)]);
        let more = m.cmp(latch, pred::IULT, next, three);
        m.terminate(latch, Term::CondBr(more, head, exit));
        let n = 20 + r.below(40);
        code(&mut m, r, exit, &mut pool, &mut outputs, n);
        for &v in pool.iter().rev().take(12) {
            let at = m.i32(outputs);
            outputs += 1;
            op(&mut m, exit, "dx.op.storeOutput.f32", Attr::NoUnwind, void, 5, &[at, v]);
        }
        m.terminate(exit, Term::Ret);
        m
    }

    /// Runs the program of one lane: every output call in order, and whether a NaN's bits were
    /// looked at (they are the host's to choose, and the interpreter's here).
    fn run(m: &Module, inputs: &[u32; 8]) -> Vec<(u32, u32)> {
        let mut values: Vec<u32> = vec![0; m.insts.len()];
        let mut out = Vec::new();
        let (mut b, mut from) = (0usize, usize::MAX);
        let canon = |v: f32| if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() };
        for _ in 0..10_000 {
            let get = |values: &[u32], v: V| match v {
                V::Inst(i) => values[i as usize],
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(x) => x as u32,
                    Const::Float(x) => x,
                    _ => panic!("constant"),
                },
                _ => panic!("value"),
            };
            let block = &m.blocks[b];
            let met: Vec<(u32, u32)> = block
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!() };
                    let v = incoming.iter().find(|x| x.1 == from).expect("a value for the way in").0;
                    (p, get(&values, v))
                })
                .collect();
            for (p, v) in met {
                values[p as usize] = v;
            }
            for &i in &block.body {
                let inst = &m.insts[i as usize];
                let float = m.types[inst.ty.0 as usize] == TypeDef::Float;
                let f = |v: V| f32::from_bits(get(&values, v));
                let v = match &inst.op {
                    Op::Bin(op, x, y) if float => canon(match op {
                        Bin::Add => f(*x) + f(*y),
                        Bin::Sub => f(*x) - f(*y),
                        Bin::Mul => f(*x) * f(*y),
                        _ => panic!("float op"),
                    }),
                    Op::Bin(op, x, y) => {
                        let (x, y) = (get(&values, *x), get(&values, *y));
                        match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            _ => panic!("int op"),
                        }
                    }
                    Op::Cmp(p, x, y) => u32::from(match *p {
                        pred::OEQ => f(*x) == f(*y),
                        pred::OLT => f(*x) < f(*y),
                        pred::OGT => f(*x) > f(*y),
                        pred::UNO => f(*x).is_nan() || f(*y).is_nan(),
                        pred::IULT => get(&values, *x) < get(&values, *y),
                        _ => panic!("compare"),
                    }),
                    Op::Select(c, x, y) => get(&values, if get(&values, *c) & 1 != 0 { *x } else { *y }),
                    Op::Cast(Cast::Bitcast, x) => {
                        let v = get(&values, *x);
                        if float { canon(f32::from_bits(v)) } else { v }
                    }
                    Op::Call(name, args) => {
                        let code = m.int_value(args[0]).expect("opcode");
                        let a = |k: usize| f(args[k]);
                        match (m.funcs[*name as usize].name.as_str(), code) {
                            ("dx.op.loadInput.f32", _) => inputs[get(&values, args[1]) as usize],
                            ("dx.op.tertiary.f32", 46) => canon(a(1).mul_add(a(2), a(3))),
                            ("dx.op.binary.f32", 35) => canon(a(1).max(a(2))),
                            ("dx.op.binary.f32", 36) => canon(a(1).min(a(2))),
                            ("dx.op.unary.f32", 6) => canon(a(1).abs()),
                            ("dx.op.unary.f32", 24) => canon(a(1).sqrt()),
                            ("dx.op.unary.f32", 25) => canon(1.0 / a(1).sqrt()),
                            ("dx.op.quadOp.f32" | "dx.op.rawBufferLoad.f32", _) => {
                                // (a read, a neighbour's value: some function of the argument, a
                                // quad's one that is seen as an output too)
                                let x = get(&values, args[1]);
                                if code == 123 {
                                    out.push((u32::MAX, x));
                                }
                                canon(f32::from_bits(x.rotate_left(1)))
                            }
                            ("dx.op.storeOutput.f32", _) => {
                                out.push((get(&values, args[1]), get(&values, args[2])));
                                0
                            }
                            (name, code) => panic!("{name} {code}"),
                        }
                    }
                    op => panic!("{op:?}"),
                };
                values[i as usize] = v;
            }
            from = b;
            b = match block.term.expect("a terminator") {
                Term::Ret => return out,
                Term::Br(t) => t,
                Term::CondBr(c, t, e) => if get(&values, c) & 1 != 0 { t } else { e },
            };
        }
        panic!("no end");
    }

    /// Every read is of a value whose definition every way there has passed.
    fn dominated(m: &Module) {
        // (by running it: a value read before it is computed would be the one of an earlier
        // round or 0, which the comparison of the runs finds; here each phi has each way in)
        for (b, block) in m.blocks.iter().enumerate() {
            for s in super::super::successors(block.term).iter() {
                for &p in &m.blocks[*s].phis {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!() };
                    assert!(incoming.iter().any(|x| x.1 == b), "block {b} into {s}");
                }
            }
        }
    }

    #[test]
    fn programs_compute_the_same_with_their_multiplies_fused_by_blocks() {
        let mut total = Done::default();
        let mut again = 0;
        for seed in 0..1500 {
            let mut plain = program(seed);
            let mut fused = program(seed);
            // (odd ones as the translation has them: one compare for one factor, whatever
            // reads it; the pass runs on programs without dead code)
            let passes = if seed & 1 != 0 { super::super::opt::MODULE } else { super::super::opt::DEAD };
            plain.optimise(passes);
            fused.optimise(passes);
            let done = fused.legacy_by_blocks();
            dominated(&fused);
            if seed & 2 != 0 {
                fused.optimise(super::super::opt::DEAD);
            }
            let bytes = fused.write();
            assert!(bytes.starts_with(b"BC\xC0\xDE"));
            total.fused += done.fused;
            total.left += done.left;
            total.pieces += done.pieces;
            total.asked += done.asked;
            let r = &mut Rng(seed ^ 0xABCD_EF01);
            for _ in 0..40 {
                let inputs = std::array::from_fn(|_| r.float());
                let (want, got) = (run(&plain, &inputs), run(&fused, &inputs));
                assert_eq!(want, got, "seed {seed}, inputs {inputs:08x?}");
                again += 1;
            }
        }
        println!("{total:?}, {again} runs");
        assert!(total.pieces > 500 && total.left > 100);
    }
}
