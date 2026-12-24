//! Núcleo do ArtFlow. Tudo aqui é chamado pelo Python via ctypes (veja artflow/nucleo.py).
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::missing_safety_doc)]
mod conv;
mod gemm;
mod inteiro;
mod math;
mod pool;
mod sys;

use conv::Geo;
use core::sync::atomic::Ordering::Relaxed;
use gemm::{Mat, Mode};
use pool::{lock, MAXT, P};

#[cfg(not(feature = "std"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { sys::die("artflow: erro interno no nucleo Rust\n") }
#[cfg(not(feature = "std"))]
#[no_mangle]
extern "C" fn rust_eh_personality() {}

type F = *const f32;
type FM = *mut f32;

// ---- controle
/// bit 0: compilado com RVV; bits 8..: VLEN em bits
#[no_mangle] pub extern "C" fn af_features() -> u32 {
    #[cfg(rvv)]
    { let v: u32; unsafe { core::arch::asm!("csrr {0}, vlenb", out(reg) v); } 1 | (v * 8) << 8 }
    #[cfg(not(rvv))]
    { 0 }
}
#[no_mangle] pub extern "C" fn af_set_threads(n: usize) { pool::THREADS.store(n.clamp(1, MAXT), Relaxed) }
#[no_mangle] pub extern "C" fn af_get_threads() -> usize { pool::threads() }
#[no_mangle] pub extern "C" fn af_set_ime(mask: u32) { pool::IME_MASK.store(mask, Relaxed) }
#[no_mangle] pub extern "C" fn af_set_duty(pct: u32) { pool::DUTY.store(pct.clamp(5, 100), Relaxed) }
#[no_mangle] pub extern "C" fn af_busy_ns() -> u64 { pool::BUSY_NS.load(Relaxed) }
#[no_mangle] pub extern "C" fn af_release() { let _g = lock(); gemm::release_all(); conv::release_all(); }
/// Executa um vmadot no núcleo indicado e confere o resultado. Devolve 1 + núcleo onde rodou. SIGILL se não existir: chame em outro processo.
#[no_mangle] pub extern "C" fn af_probe_ime(cpu: usize) -> i32 {
    #[cfg(rvv)]
    {
        if !sys::pin(cpu) { return -1; }
        let (a, mut o) = ([3i8; 32], [0i32; 16]);
        unsafe {
            core::arch::asm!(".option push", ".option arch, +xsmtvdot", "vsetvli {t}, zero, e32, m2, ta, ma", "vmv.v.i v8, 0",
                "vsetvli {t}, zero, e8, m1, ta, ma", "vle8.v v0, ({a})", "smt.vmadot v8, v0, v0", "vs2r.v v8, ({o})", ".option pop",
                t = out(reg) _, a = in(reg) a.as_ptr(), o = in(reg) o.as_mut_ptr(), out("v0") _, out("v8") _, out("v9") _);
        }
        if o.iter().all(|v| *v == 72) { 1 + sys::cpu() } else { -2 }
    }
    #[cfg(not(rvv))]
    { let _ = cpu; 0 }
}

// ---- matrizes
/// C += A·B em lote. ta/tb = transpor. engine: -1 f32, 0 IME, 1 RVV int8, 2 IME+RVV juntos.
#[no_mangle] pub unsafe extern "C" fn af_matmul(batch: usize, m: usize, n: usize, k: usize, a: F, sa: usize, ta: i32, b: F, sb: usize, tb: i32, c: FM,
    engine: i32, seed_a: u32, seed_b: u32) {
    let _g = lock();
    let (a, b) = (P::c(a), P::c(b));
    let ma = |i: usize| if ta != 0 { Mat::new(a.at(i * sa), 1, m) } else { Mat::new(a.at(i * sa), k, 1) };
    let mb = |i: usize| if tb != 0 { Mat::new(b.at(i * sb), 1, k) } else { Mat::new(b.at(i * sb), n, 1) };
    let c = P(c);
    if engine < 0 && batch > 1 && m * n * k < 4_000_000 {
        // muitas matrizes pequenas: uma por thread
        let nt = if batch * m * n * k > 40_000 { pool::threads() } else { 1 };
        pool::par_tasks(batch, nt, |id, i| gemm::sgemm(m, n, k, ma(i), mb(i), P(c.at(i * m * n)), n, false, id));
        return;
    }
    for i in 0..batch {
        let s = |v: u32| if v == 0 { 0 } else { v.wrapping_add(i as u32 * 7919) | 1 };
        gemm::matmul(m, n, k, ma(i), m * k, mb(i), n * k, P(c.at(i * m * n)), n, Mode { engine, seed_a: s(seed_a), seed_b: s(seed_b) });
    }
}
#[no_mangle] pub unsafe extern "C" fn af_igemm(m: usize, n: usize, k: usize, a: *const i8, ta: i32, b: *const i8, tb: i32, c: *mut i32, engine: i32) {
    let _g = lock();
    gemm::igemm(m, n, k, if ta != 0 { Mat::new(a, 1, m) } else { Mat::new(a, k, 1) }, if tb != 0 { Mat::new(b, 1, k) } else { Mat::new(b, n, 1) }, P(c), n, engine);
}
#[no_mangle] pub unsafe extern "C" fn af_quantize(n: usize, x: F, out: *mut i8, seed: u32) -> f32 { let _g = lock(); gemm::quantize(n, P::c(x), P(out), seed) }

// ---- elemento a elemento
#[no_mangle] pub unsafe extern "C" fn af_unary(op: i32, n: usize, x: F, o: FM, a: f32) { let _g = lock(); math::unary(op, n, P::c(x), P(o), a) }
#[no_mangle] pub unsafe extern "C" fn af_binary(op: i32, mode: i32, n: usize, inner: usize, a: F, b: F, o: FM) { let _g = lock(); math::binary(op, mode, n, inner, P::c(a), P::c(b), P(o)) }
#[no_mangle] pub unsafe extern "C" fn af_axpy(n: usize, s: f32, x: F, y: FM) { let _g = lock(); math::axpy(n, s, P::c(x), P(y)) }
#[no_mangle] pub unsafe extern "C" fn af_sum(n: usize, x: F, sq: i32) -> f64 { let s = P::c(x).sl(0, n); if sq != 0 { math::sum_sq(s) } else { math::sum(s) } }
#[no_mangle] pub unsafe extern "C" fn af_softmax(r: usize, d: usize, x: F, o: FM, log: i32) { let _g = lock(); math::softmax(r, d, P::c(x), P(o), log != 0) }
#[no_mangle] pub unsafe extern "C" fn af_softmax_back(r: usize, d: usize, p: F, g: F, o: FM) { let _g = lock(); math::softmax_back(r, d, P::c(p), P::c(g), P(o)) }
#[no_mangle] pub unsafe extern "C" fn af_norm(r: usize, d: usize, x: F, o: FM, inv: FM, eps: f32) { let _g = lock(); math::norm(r, d, P::c(x), P(o), P(inv), eps) }
#[no_mangle] pub unsafe extern "C" fn af_norm_back(r: usize, d: usize, y: F, inv: F, g: F, o: FM) { let _g = lock(); math::norm_back(r, d, P::c(y), P::c(inv), P::c(g), P(o)) }
/// linhas[idx[i]] += g[i] (derivada do embedding)
#[no_mangle] pub unsafe extern "C" fn af_scatter_add(n: usize, d: usize, idx: *const i64, g: F, out: FM) {
    for i in 0..n { let (s, o) = (g.add(i * d), out.add(*idx.add(i) as usize * d)); for j in 0..d { *o.add(j) += *s.add(j); } }
}

// ---- convolução
#[no_mangle] pub unsafe extern "C" fn af_conv(g: *const Geo, x: F, w: F, y: FM, engine: i32) {
    let _g = lock(); conv::forward(&*g, P::c(x), P::c(w), P(y), Mode { engine, seed_a: 0, seed_b: 0 })
}
#[no_mangle] pub unsafe extern "C" fn af_conv_back(g: *const Geo, x: F, w: F, gy: F, gx: FM, gw: FM, engine: i32, seed: u32) {
    let _g = lock(); conv::backward(&*g, P::c(x), P::c(w), P::c(gy), P(gx), P(gw), Mode { engine, seed_a: seed, seed_b: 0 })
}
#[no_mangle] pub unsafe extern "C" fn af_maxpool(planes: usize, g: *const Geo, x: F, y: FM, idx: *mut i32) { let _g = lock(); conv::maxpool(planes, &*g, P::c(x), P(y), P(idx)) }
#[no_mangle] pub unsafe extern "C" fn af_maxpool_back(planes: usize, hw: usize, l: usize, idx: *const i32, gy: F, gx: FM) { conv::maxpool_back(planes, hw, l, P::c(idx), P::c(gy), P(gx)) }
#[no_mangle] pub unsafe extern "C" fn af_im2col_i8(g: *const Geo, x: *const i8, col: *mut i8) { let _g = lock(); let g = &*g; conv::im2col(g, g.c, g.n, P::c(x), g.c * g.h * g.w, P(col)) }
#[no_mangle] pub unsafe extern "C" fn af_col2im_i32(g: *const Geo, col: *const i32, x: *mut i32) { let _g = lock(); let g = &*g; conv::col2im(g, g.c, g.n, P::c(col), P(x), g.c * g.h * g.w) }

#[no_mangle] pub unsafe extern "C" fn af_gather(nd: usize, dims: *const usize, st: *const isize, src: F, dst: FM) {
    let _g = lock(); conv::gather(core::slice::from_raw_parts(dims, nd), core::slice::from_raw_parts(st, nd), P::c(src), P(dst))
}

// ---- otimizadores
#[no_mangle] pub unsafe extern "C" fn af_sgd(n: usize, p: FM, g: F, v: FM, lr: f32, mom: f32, wd: f32, nesterov: i32) { let _g = lock(); math::sgd(n, P(p), P::c(g), P(v), lr, mom, wd, nesterov != 0) }
#[no_mangle] pub unsafe extern "C" fn af_adam(n: usize, p: FM, g: F, m: FM, v: FM, lr: f32, b1: f32, b2: f32, eps: f32, l2: f32, decay: f32, c1: f32, c2: f32) {
    let _g = lock(); math::adam(n, P(p), P::c(g), P(m), P(v), lr, b1, b2, eps, l2, decay, c1, c2)
}

// ---- treino inteiro
#[no_mangle] pub unsafe extern "C" fn af_int_requant(n: usize, x: *const i32, o: *mut i8, seed: u32) -> i32 { let _g = lock(); inteiro::requant(n, P::c(x), P(o), seed) }
#[no_mangle] pub unsafe extern "C" fn af_int_update(n: usize, w: *mut i32, v: *mut i32, g: *const i32, mul: i32, sh: i32, mom: i32, limit: i32) { let _g = lock(); inteiro::update(n, P(w), P(v), P::c(g), mul, sh, mom, limit) }
#[no_mangle] pub unsafe extern "C" fn af_int_softmax_ce(r: usize, d: usize, x: *const i8, e: i32, y: *const i32, g: *mut i32) -> i64 { inteiro::softmax_ce(r, d, P::c(x), e, P::c(y), P(g)) }
