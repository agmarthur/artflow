//! Multiplicação de matrizes: f32 (RVV) e int8 (IME `smt.vmadot` ou RVV).
use crate::pool::{self, P, MAXT};
use crate::sys::Buf;
use core::cell::UnsafeCell;

pub struct Scratch(UnsafeCell<[Buf; MAXT + 1]>);
unsafe impl Sync for Scratch {}
impl Scratch {
    pub const fn new() -> Self { Scratch(UnsafeCell::new([const { Buf::new() }; MAXT + 1])) }
    /// Cada thread só mexe no próprio slot; o slot MAXT é de quem segura a trava global.
    #[allow(clippy::mut_from_ref)]
    pub fn slot(&self, id: usize) -> &mut Buf { unsafe { &mut (*self.0.get())[id] } }
}
static PA: Scratch = Scratch::new();
static PB: Scratch = Scratch::new();
static QA: Scratch = Scratch::new();
static QB: Scratch = Scratch::new();
static QC: Scratch = Scratch::new();
pub fn release_all() {
    for s in [&PA, &PB, &QA, &QB, &QC] { for i in 0..=MAXT { s.slot(i).release(); } }
}

/// Matriz com passos livres: elemento (i,j) = p[i*rs + j*cs]. Transpor = trocar rs e cs.
pub struct Mat<T> { pub p: P<T>, pub rs: usize, pub cs: usize }
impl<T> Clone for Mat<T> { fn clone(&self) -> Self { *self } }
impl<T> Copy for Mat<T> {}
impl<T> Mat<T> { pub fn new(p: *const T, rs: usize, cs: usize) -> Self { Mat { p: P::c(p), rs, cs } } }

// ------------------------------------------------------------------ f32
const MR: usize = 8;
const NR: usize = 16;
const KC: usize = 256;
const MC: usize = 64;
const NC: usize = 512;

/// c[8][n] += a(8 linhas empacotadas) * b(16 colunas empacotadas)
#[cfg(rvv)]
unsafe fn kern8(k: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, n: usize) {
    core::arch::asm!(
        "vsetvli zero, {n}, e32, m2, ta, ma",
        "vmv.v.i v16, 0", "vmv.v.i v18, 0", "vmv.v.i v20, 0", "vmv.v.i v22, 0",
        "vmv.v.i v24, 0", "vmv.v.i v26, 0", "vmv.v.i v28, 0", "vmv.v.i v30, 0",
        "2:",
        "vle32.v v8, ({b})",
        "flw ft0, 0({a})", "flw ft1, 4({a})", "flw ft2, 8({a})", "flw ft3, 12({a})",
        "vfmacc.vf v16, ft0, v8",
        "flw ft4, 16({a})",
        "vfmacc.vf v18, ft1, v8",
        "flw ft5, 20({a})",
        "vfmacc.vf v20, ft2, v8",
        "flw ft6, 24({a})",
        "vfmacc.vf v22, ft3, v8",
        "flw ft7, 28({a})",
        "vfmacc.vf v24, ft4, v8",
        "addi {a}, {a}, 32",
        "vfmacc.vf v26, ft5, v8",
        "addi {b}, {b}, 64",
        "vfmacc.vf v28, ft6, v8",
        "addi {k}, {k}, -1",
        "vfmacc.vf v30, ft7, v8",
        "bnez {k}, 2b",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v16", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v18", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v20", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v22", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v24", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v26", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v28", "vse32.v v8, ({c})", "add {c}, {c}, {l}",
        "vle32.v v8, ({c})", "vfadd.vv v8, v8, v30", "vse32.v v8, ({c})",
        n = in(reg) n, l = in(reg) ldc * 4,
        a = inout(reg) a => _, b = inout(reg) b => _, c = inout(reg) c => _, k = inout(reg) k => _,
        out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _, out("ft4") _, out("ft5") _, out("ft6") _, out("ft7") _,
        out("v8") _, out("v9") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _, options(nostack)
    );
}
/// Uma linha só (sobras).
#[cfg(rvv)]
unsafe fn kern1(k: usize, a: *const f32, b: *const f32, c: *mut f32, n: usize) {
    core::arch::asm!(
        "vsetvli zero, {n}, e32, m2, ta, ma",
        "vle32.v v16, ({c})",
        "2:",
        "vle32.v v8, ({b})", "flw ft0, 0({a})",
        "addi {b}, {b}, 64", "addi {a}, {a}, 32", "addi {k}, {k}, -1",
        "vfmacc.vf v16, ft0, v8",
        "bnez {k}, 2b",
        "vse32.v v16, ({c})",
        n = in(reg) n, c = in(reg) c,
        a = inout(reg) a => _, b = inout(reg) b => _, k = inout(reg) k => _,
        out("ft0") _, out("v8") _, out("v9") _, out("v16") _, out("v17") _, options(nostack)
    );
}
#[cfg(not(rvv))]
unsafe fn kern8(k: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, n: usize) {
    let mut acc = [[0f32; NR]; MR];
    for p in 0..k {
        let br = &*(b.add(p * NR) as *const [f32; NR]);
        for (r, row) in acc.iter_mut().enumerate() {
            let x = *a.add(p * MR + r);
            for j in 0..NR { row[j] += x * br[j]; }
        }
    }
    for (r, row) in acc.iter().enumerate() { for (j, v) in row.iter().enumerate().take(n) { *c.add(r * ldc + j) += v; } }
}
#[cfg(not(rvv))]
unsafe fn kern1(k: usize, a: *const f32, b: *const f32, c: *mut f32, n: usize) {
    for p in 0..k { let x = *a.add(p * MR); for j in 0..n { *c.add(j) += x * *b.add(p * NR + j); } }
}

/// Transpõe `n` colunas de 8 linhas f32 com escrita segmentada: out[p*W + r] = src[r*rs + p].
#[cfg(rvv)]
unsafe fn seg8_f32(n: usize, src: *const f32, rs: usize, out: *mut f32, w: usize) {
    core::arch::asm!(
        "2:",
        "vsetvli {v}, {n}, e32, m1, ta, ma",
        "vle32.v v8, ({s})", "add {t}, {s}, {rs}", "vle32.v v9, ({t})", "add {t}, {t}, {rs}", "vle32.v v10, ({t})", "add {t}, {t}, {rs}",
        "vle32.v v11, ({t})", "add {t}, {t}, {rs}", "vle32.v v12, ({t})", "add {t}, {t}, {rs}", "vle32.v v13, ({t})", "add {t}, {t}, {rs}",
        "vle32.v v14, ({t})", "add {t}, {t}, {rs}", "vle32.v v15, ({t})",
        "vssseg8e32.v v8, ({o}), {w}",
        "sub {n}, {n}, {v}", "mul {t}, {v}, {w}", "add {o}, {o}, {t}", "slli {v}, {v}, 2", "add {s}, {s}, {v}",
        "bnez {n}, 2b",
        v = out(reg) _, t = out(reg) _, n = inout(reg) n => _, s = inout(reg) src => _, o = inout(reg) out => _,
        rs = in(reg) rs * 4, w = in(reg) w * 4,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, options(nostack)
    );
}
/// 8 linhas (passo `cs`) × W colunas de int8 -> W grupos de 8 bytes.
#[cfg(rvv)]
unsafe fn seg8_i8(w: usize, src: *const i8, cs: usize, out: *mut i8) {
    core::arch::asm!(
        "vsetvli zero, {w}, e8, m1, ta, ma",
        "vle8.v v8, ({s})", "add {s}, {s}, {cs}", "vle8.v v9, ({s})", "add {s}, {s}, {cs}", "vle8.v v10, ({s})", "add {s}, {s}, {cs}",
        "vle8.v v11, ({s})", "add {s}, {s}, {cs}", "vle8.v v12, ({s})", "add {s}, {s}, {cs}", "vle8.v v13, ({s})", "add {s}, {s}, {cs}",
        "vle8.v v14, ({s})", "add {s}, {s}, {cs}", "vle8.v v15, ({s})",
        "vsseg8e8.v v8, ({o})",
        w = in(reg) w, s = inout(reg) src => _, cs = in(reg) cs, o = in(reg) out,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, options(nostack)
    );
}

/// Empacota em painéis de `W` linhas: out[painel][k][linha], completando com zero.
unsafe fn pack<const W: usize>(m: usize, k: usize, a: Mat<f32>, out: *mut f32) {
    let mut o = out;
    let mut i = 0;
    while i < m {
        let r = W.min(m - i);
        let base = a.p.at(i * a.rs);
        #[cfg(rvv)]
        if r == W && a.cs == 1 && W % 8 == 0 {
            for h in 0..W / 8 { seg8_f32(k, base.add(h * 8 * a.rs), a.rs, o.add(h * 8), W); }
            o = o.add(W * k);
            i += W;
            continue;
        }
        for p in 0..k {
            let src = base.add(p * a.cs);
            if r == W && a.rs == 1 { core::ptr::copy_nonoverlapping(src, o, W); }
            else { for q in 0..W { *o.add(q) = if q < r { *src.add(q * a.rs) } else { 0.0 }; } }
            o = o.add(W);
        }
        i += W;
    }
}

/// C(m×n) += A(m×k) · B(k×n). `id` = slot de rascunho quando `par` é falso.
pub fn sgemm(m: usize, n: usize, k: usize, a: Mat<f32>, b: Mat<f32>, c: P<f32>, ldc: usize, par: bool, id: usize) {
    if m == 0 || n == 0 || k == 0 { return; }
    let nt = if par && m * n * k > 40_000 { pool::threads() } else { 1 };
    let mut jc = 0;
    while jc < n {
        let nc = NC.min(n - jc);
        let panels = nc.div_ceil(NR);
        let mut pc = 0;
        while pc < k {
            let kc = KC.min(k - pc);
            let pb = P(PB.slot(if par { MAXT } else { id }).get::<f32>(panels * NR * kc));
            let bt = Mat { p: P(b.p.at(jc * b.cs + pc * b.rs)), rs: b.cs, cs: b.rs };
            let pack_b = |j: usize| unsafe {
                pack::<NR>(NR.min(nc - j * NR), kc, Mat { p: P(bt.p.at(j * NR * bt.rs)), ..bt }, pb.at(j * NR * kc))
            };
            if nt > 1 && panels > 7 { pool::par_tasks(panels.div_ceil(4), nt, |_, t| for j in t * 4..(t * 4 + 4).min(panels) { pack_b(j) }); }
            else { for j in 0..panels { pack_b(j); } }

            let blocks = m.div_ceil(MC);
            let jch = if nt == 1 || blocks >= 2 * nt { 1 } else { panels.min(nt) };
            let per = panels.div_ceil(jch);
            let last = [const { core::sync::atomic::AtomicUsize::new(usize::MAX) }; MAXT + 1];
            pool::par_tasks(blocks * jch, nt, |tid, t| unsafe {
                use core::sync::atomic::Ordering::Relaxed;
                let slot = if par { tid } else { id };
                let (bi, jq) = (t / jch, t % jch);
                let i0 = bi * MC;
                let mb = MC.min(m - i0);
                let pa = PA.slot(slot).get::<f32>(MC * KC);
                if last[slot].load(Relaxed) != bi {
                    pack::<MR>(mb, kc, Mat { p: P(a.p.at(i0 * a.rs + pc * a.cs)), ..a }, pa);
                    last[slot].store(bi, Relaxed);
                }
                for j in jq * per..((jq + 1) * per).min(panels) {
                    let nn = NR.min(nc - j * NR);
                    let bp = pb.at(j * NR * kc);
                    let mut i = 0;
                    while i < mb {
                        let r = MR.min(mb - i);
                        let ap = pa.add(i * kc);
                        let cp = c.at((i0 + i) * ldc + jc + j * NR);
                        if r == MR { kern8(kc, ap, bp, cp, ldc, nn); }
                        else if r < 5 { for q in 0..r { kern1(kc, ap.add(q), bp, cp.add(q * ldc), nn); } }
                        else {
                            let mut tmp = [0f32; MR * NR];
                            kern8(kc, ap, bp, tmp.as_mut_ptr(), NR, NR);
                            for q in 0..r { for z in 0..nn { *cp.add(q * ldc + z) += tmp[q * NR + z]; } }
                        }
                        i += MR;
                    }
                }
            });
            pc += kc;
        }
        jc += nc;
    }
}

// ------------------------------------------------------------------ int8
const QMR: usize = 8;
const QNR: usize = 16;
const QKC: usize = 1024;
const QMC: usize = 64;

/// Bloco 8×16 em int32 com IME: 8 instruções `vmadot` = 1024 multiplicações por volta.
/// Saída em ladrilhos 4×4. Só pode rodar em núcleo com IME.
#[cfg(rvv)]
unsafe fn qkern_ime(kg: usize, a: *const i8, b: *const i8, out: *mut i32) {
    core::arch::asm!(
        ".option push", ".option arch, +xsmtvdot",
        "vsetvli {t}, zero, e32, m8, ta, ma",
        "vmv.v.i v8, 0", "vmv.v.i v16, 0",
        "vsetvli {t}, zero, e8, m1, ta, ma",
        "2:",
        "vle8.v v0, ({a})", "addi {a}, {a}, 32",
        "vle8.v v2, ({b})", "addi {t}, {b}, 32",
        "vle8.v v3, ({t})", "addi {t}, {b}, 64",
        "smt.vmadot v8, v0, v2",
        "vle8.v v4, ({t})", "addi {t}, {b}, 96",
        "smt.vmadot v10, v0, v3",
        "vle8.v v5, ({t})", "addi {b}, {b}, 128",
        "smt.vmadot v12, v0, v4",
        "vle8.v v1, ({a})", "addi {a}, {a}, 32",
        "smt.vmadot v14, v0, v5",
        "addi {k}, {k}, -1",
        "smt.vmadot v16, v1, v2",
        "smt.vmadot v18, v1, v3",
        "smt.vmadot v20, v1, v4",
        "smt.vmadot v22, v1, v5",
        "bnez {k}, 2b",
        "vs8r.v v8, ({o})", "addi {o}, {o}, 256", "vs8r.v v16, ({o})",
        ".option pop",
        t = out(reg) _, a = inout(reg) a => _, b = inout(reg) b => _, k = inout(reg) kg => _, o = inout(reg) out => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        options(nostack)
    );
}
/// Mesmo bloco e mesmo empacotamento, só com RVV: por isso IME e RVV podem dividir a mesma conta.
#[cfg(rvv)]
unsafe fn qkern_rvv(kg: usize, a: *const i8, b: *const i8, out: *mut i32) {
    for r in 0..QMR {
        let mut lanes = [0i32; 128];
        core::arch::asm!(
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v8, 0", "vmv.v.i v16, 0",
            "2:",
            "ld {x}, 0({a})", "addi {a}, {a}, 64",
            "vsetvli {t}, zero, e64, m1, ta, ma", "vmv.v.x v0, {x}",
            "vsetvli {t}, zero, e8, m1, ta, ma",
            "vle8.v v1, ({b})", "addi {b}, {b}, 32", "vwmul.vv v2, v0, v1",
            "vle8.v v1, ({b})", "addi {b}, {b}, 32", "vwmul.vv v4, v0, v1",
            "vle8.v v1, ({b})", "addi {b}, {b}, 32", "vwmul.vv v6, v0, v1",
            "vle8.v v1, ({b})", "addi {b}, {b}, 32", "vwmul.vv v24, v0, v1",
            "vsetvli {t}, zero, e16, m2, ta, ma",
            "vwadd.wv v8, v8, v2", "vwadd.wv v12, v12, v4",
            "addi {k}, {k}, -1",
            "vwadd.wv v16, v16, v6", "vwadd.wv v20, v20, v24",
            "bnez {k}, 2b",
            "vs8r.v v8, ({o})", "addi {o}, {o}, 256", "vs8r.v v16, ({o})",
            t = out(reg) _, x = out(reg) _,
            a = inout(reg) a.add((r / 4) * 32 + (r % 4) * 8) => _, b = inout(reg) b => _, k = inout(reg) kg => _,
            o = inout(reg) lanes.as_mut_ptr() => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, options(nostack)
        );
        for j in 0..QNR {
            let mut s = 0i32;
            for z in 0..8 { s = s.wrapping_add(lanes[j * 8 + z]); }
            *out.add((r / 4) * 64 + (j / 4) * 16 + (r % 4) * 4 + j % 4) = s;
        }
    }
}
#[cfg(not(rvv))]
unsafe fn qkern_rvv(kg: usize, a: *const i8, b: *const i8, out: *mut i32) {
    for r in 0..QMR { for j in 0..QNR {
        let mut s = 0i32;
        for g in 0..kg {
            let ap = a.add(g * 64 + r * 8);
            let bp = b.add(g * 128 + j * 8);
            for z in 0..8 { s = s.wrapping_add(*ap.add(z) as i32 * *bp.add(z) as i32); }
        }
        *out.add((r / 4) * 64 + (j / 4) * 16 + (r % 4) * 4 + j % 4) = s;
    } }
}
#[cfg(not(rvv))]
unsafe fn qkern_ime(kg: usize, a: *const i8, b: *const i8, out: *mut i32) { qkern_rvv(kg, a, b, out) }

/// Painéis de W linhas, com 8 valores de k seguidos por linha; completa com zero.
unsafe fn qpack<const W: usize>(m: usize, k: usize, a: Mat<i8>, out: *mut i8) {
    let kg = k.div_ceil(8);
    let mut o = out;
    let mut i = 0;
    while i < m {
        for g in 0..kg {
            #[cfg(rvv)]
            if a.rs == 1 && i + W <= m && g * 8 + 8 <= k {
                seg8_i8(W, a.p.at(i + g * 8 * a.cs), a.cs, o);
                o = o.add(8 * W);
                continue;
            }
            for r in 0..W {
                if i + r >= m { core::ptr::write_bytes(o, 0, 8); }
                else {
                    let src = a.p.at((i + r) * a.rs + g * 8 * a.cs);
                    let l = 8.min(k - g * 8);
                    if a.cs == 1 && l == 8 { core::ptr::write_unaligned(o as *mut u64, core::ptr::read_unaligned(src as *const u64)); }
                    else { for z in 0..8 { *o.add(z) = if z < l { *src.add(z * a.cs) } else { 0 }; } }
                }
                o = o.add(8);
            }
        }
        i += W;
    }
}

pub const IME: i32 = 0;
pub const RVV: i32 = 1;
pub const HETERO: i32 = 2;

/// C(m×n, int32) = A(int8) · B(int8). Resultado idêntico em qualquer motor.
pub fn igemm(m: usize, n: usize, k: usize, a: Mat<i8>, b: Mat<i8>, c: P<i32>, ldc: usize, engine: i32) {
    if m == 0 || n == 0 { return; }
    if k == 0 { for i in 0..m { unsafe { c.slm(i * ldc, i * ldc + n).fill(0); } } return; }
    let nt = match engine { HETERO => pool::MAXT, IME if pool::ime_cores() > 0 => pool::threads().min(pool::ime_cores()), _ => pool::threads() };
    // Contas pequenas ficam na thread que chamou (RVV), sem custo de acordar as outras.
    let big = m * n * k > 60_000;
    let nt = if big { nt } else { 1 };
    let force = big && engine != RVV && pool::ime_cores() > 0;
    let panels = n.div_ceil(QNR);
    let mut pc = 0;
    while pc < k {
        let kc = QKC.min(k - pc);
        let kg = kc.div_ceil(8);
        let pb = P(PB.slot(MAXT).get::<i8>(panels * QNR * kg * 8));
        let bt = Mat { p: P(b.p.at(pc * b.rs)), rs: b.cs, cs: b.rs };
        let chunk = panels.div_ceil(nt * 2).max(1);
        pool::par_tasks(panels.div_ceil(chunk), nt, |_, t| for j in t * chunk..((t + 1) * chunk).min(panels) {
            unsafe { qpack::<QNR>(QNR.min(n - j * QNR), kc, Mat { p: P(bt.p.at(j * QNR * bt.rs)), ..bt }, pb.at(j * QNR * kg * 8)); }
        });
        let blocks = m.div_ceil(QMC);
        let jch = if nt == 1 || blocks >= 3 * nt { 1 } else { panels.min(nt * 2) };
        let per = panels.div_ceil(jch);
        let last = [const { core::sync::atomic::AtomicUsize::new(usize::MAX) }; MAXT + 1];
        pool::par_tasks_on(blocks * jch, nt, force, |tid, t| unsafe {
            use core::sync::atomic::Ordering::Relaxed;
            let ime = engine != RVV && pool::can_ime(tid);
            let (bi, jq) = (t / jch, t % jch);
            let i0 = bi * QMC;
            let mb = QMC.min(m - i0);
            let pa = PA.slot(tid).get::<i8>(QMC * QKC);
            if last[tid].load(Relaxed) != bi {
                qpack::<QMR>(mb, kc, Mat { p: P(a.p.at(i0 * a.rs + pc * a.cs)), ..a }, pa);
                last[tid].store(bi, Relaxed);
            }
            let mut tile = [0i32; 128];
            for j in jq * per..((jq + 1) * per).min(panels) {
                let nn = QNR.min(n - j * QNR);
                let bp = pb.at(j * QNR * kg * 8);
                let mut i = 0;
                while i < mb {
                    let ap = pa.add(i * kg * 8);
                    if ime { qkern_ime(kg, ap, bp, tile.as_mut_ptr()); } else { qkern_rvv(kg, ap, bp, tile.as_mut_ptr()); }
                    for r in 0..QMR.min(mb - i) {
                        let cp = c.at((i0 + i + r) * ldc + j * QNR);
                        let tp = tile.as_ptr().add((r / 4) * 64 + (r % 4) * 4);
                        for z in 0..nn {
                            let v = *tp.add((z / 4) * 16 + z % 4);
                            let d = cp.add(z);
                            *d = if pc == 0 { v } else { (*d).wrapping_add(v) };
                        }
                    }
                    i += QMR;
                }
            }
        });
        pc += kc;
    }
}

// ------------------------------------------------------------------ f32 calculado em int8
/// Maior |x| lido como bits: valores >= 0x7f800000 indicam inf ou NaN.
pub fn max_abs_bits(n: usize, x: P<f32>) -> u32 {
    use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
    let best = AtomicU32::new(0);
    pool::par_for(n, 32768, |s, e| {
        let mut m = 0u32;
        for v in unsafe { x.sl(s, e) } { m = m.max(v.to_bits() & 0x7fff_ffff); }
        best.fetch_max(m, Relaxed);
    });
    best.load(Relaxed)
}
#[inline(always)]
pub fn hash(i: u32, seed: u32) -> u32 {
    let mut h = i.wrapping_mul(0x9E37_79B1) ^ seed;
    h ^= h >> 15; h = h.wrapping_mul(0x85EB_CA77); h ^= h >> 13; h = h.wrapping_mul(0xC2B2_AE3D); h ^ (h >> 16)
}
/// x ≈ out·escala, out em [-127,127]. seed != 0 liga o arredondamento estocástico.
pub fn quantize(n: usize, x: P<f32>, out: P<i8>, seed: u32) -> f32 {
    let m = f32::from_bits(max_abs_bits(n, x));
    if !m.is_finite() { return f32::NAN; }
    if m < 1e-30 { unsafe { out.slm(0, n).fill(0); } return 0.0; }
    let inv = 127.0 / m;
    pool::par_for(n, 16384, |s, e| unsafe {
        let (src, dst) = (x.sl(s, e), out.slm(s, e));
        if seed == 0 {
            for (d, v) in dst.iter_mut().zip(src) {
                let t = v * inv;
                *d = (t + if t >= 0.0 { 0.5 } else { -0.5 }).clamp(-127.0, 127.0).to_int_unchecked::<i32>() as i8;
            }
        } else {
            for (i, (d, v)) in dst.iter_mut().zip(src).enumerate() {
                let u = (hash((s + i) as u32, seed) >> 8) as f32 * (1.0 / 16_777_216.0);
                // floor(t + u), feito com deslocamento para positivos
                *d = ((v * inv + u + 128.0).clamp(1.0, 255.0).to_int_unchecked::<i32>() - 128) as i8;
            }
        }
    });
    m / 127.0
}

#[derive(Clone, Copy)]
pub struct Mode { pub engine: i32, pub seed_a: u32, pub seed_b: u32 }

/// C += A·B em f32, ou calculado em int8 quando mode.engine >= 0. la/lb = tamanho dos blocos contíguos.
#[allow(clippy::too_many_arguments)]
pub fn matmul(m: usize, n: usize, k: usize, a: Mat<f32>, la: usize, b: Mat<f32>, lb: usize, c: P<f32>, ldc: usize, mode: Mode) {
    if mode.engine < 0 { return sgemm(m, n, k, a, b, c, ldc, true, MAXT); }
    let qa = P(QA.slot(MAXT).get::<i8>(la));
    let qb = P(QB.slot(MAXT).get::<i8>(lb));
    let s = quantize(la, a.p, qa, mode.seed_a) * quantize(lb, b.p, qb, mode.seed_b);
    if s == 0.0 { return; }
    let qc = P(QC.slot(MAXT).get::<i32>(m * n));
    igemm(m, n, k, Mat { p: qa, rs: a.rs, cs: a.cs }, Mat { p: qb, rs: b.rs, cs: b.cs }, qc, n, mode.engine);
    pool::par_for(m, (32768 / n).max(1), |r0, r1| for i in r0..r1 {
        unsafe { for (d, v) in c.slm(i * ldc, i * ldc + n).iter_mut().zip(qc.sl(i * n, i * n + n)) { *d += *v as f32 * s; } }
    });
}
