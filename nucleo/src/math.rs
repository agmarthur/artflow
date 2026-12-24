//! Funções elemento a elemento. Escritas sem desvios para o compilador vetorizar em RVV.
use crate::pool::{par_for, P};

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let c = x.max(-87.3).min(88.72);
    let n = c * core::f32::consts::LOG2_E;
    let i = unsafe { (n + if n >= 0.0 { 0.5 } else { -0.5 }).to_int_unchecked::<i32>() };
    let f = i as f32;
    let r = c - f * 0.693_359_4 + f * 2.121_944_4e-4;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r + 1.666_666_5e-1) * r + 0.5;
    let y = p * r * r + r + 1.0;
    let h = i >> 1;
    let y = y * f32::from_bits(((h + 127) << 23) as u32) * f32::from_bits(((i - h + 127) << 23) as u32);
    let y = if x > 88.72 { f32::INFINITY } else { y };
    let y = if x < -87.3 { 0.0 } else { y };
    if x != x { x } else { y }
}
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    let b = x.to_bits() as i32;
    let e0 = ((b >> 23) & 255) - 126;
    let m0 = f32::from_bits(((b & 0x007f_ffff) | 0x3f00_0000) as u32);
    let low = m0 < core::f32::consts::FRAC_1_SQRT_2;
    let m = if low { m0 + m0 - 1.0 } else { m0 - 1.0 };
    let e = (e0 - low as i32) as f32;
    let z = m * m;
    let p = (((((((7.037_683_6e-2 * m - 1.151_461e-1) * m + 1.167_699_9e-1) * m - 1.242_014_1e-1) * m + 1.424_932_3e-1) * m
        - 1.666_805_8e-1) * m + 2.000_071_5e-1) * m - 2.499_999_4e-1) * m + 3.333_333e-1;
    let y = p * m * z + e * -2.121_944_4e-4 - 0.5 * z + m + e * 0.693_359_4;
    let y = if x < 1.175_494_4e-38 { f32::NEG_INFINITY } else { y };
    let y = if x == f32::INFINITY { x } else { y };
    if x < 0.0 || x != x { f32::NAN } else { y }
}
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let z = x * x;
    let small = ((((-5.704_988_7e-3 * z + 2.063_908_9e-2) * z - 5.373_971_6e-2) * z + 1.333_144_2e-1) * z - 3.333_328e-1) * z * x + x;
    let big = 1.0 - 2.0 / (exp(2.0 * x) + 1.0);
    if x.abs() < 0.625 { small } else { big }
}
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + exp(-x)) }
/// Φ(x), a normal acumulada (Abramowitz-Stegun 7.1.26, erro < 1e-7).
#[inline(always)]
fn phi(x: f32) -> f32 {
    let a = x.abs() * core::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_7) * t + 0.254_829_6) * t;
    let q = 0.5 * p * exp(-a * a);
    if x >= 0.0 { 1.0 - q } else { q }
}
#[inline(always)]
fn pdf(x: f32) -> f32 { 0.398_942_3 * exp(-0.5 * x * x) }

/// out = sqrt(x), tamanho até o de um bloco.
pub fn sqrt_slice(x: &[f32], out: &mut [f32]) {
    #[cfg(rvv)]
    unsafe {
        core::arch::asm!(
            "2:", "vsetvli {v}, {n}, e32, m4, ta, ma", "vle32.v v8, ({x})", "vfsqrt.v v8, v8", "vse32.v v8, ({o})",
            "sub {n}, {n}, {v}", "slli {v}, {v}, 2", "add {x}, {x}, {v}", "add {o}, {o}, {v}", "bnez {n}, 2b",
            v = out(reg) _, n = inout(reg) x.len() => _, x = inout(reg) x.as_ptr() => _, o = inout(reg) out.as_mut_ptr() => _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, options(nostack)
        );
    }
    #[cfg(not(rvv))]
    for (o, v) in out.iter_mut().zip(x) {
        #[cfg(feature = "std")]
        { *o = v.sqrt(); }
        #[cfg(not(feature = "std"))]
        unsafe { core::arch::asm!("fsqrt.s {0}, {1}", out(freg) *o, in(freg) *v); }
    }
}

#[inline(always)]
fn map1(n: usize, grain: usize, x: P<f32>, o: P<f32>, f: impl Fn(f32) -> f32 + Sync) {
    par_for(n, grain, |s, e| unsafe {
        let (xs, os) = (x.at(s) as *const f32, o.at(s));
        for i in 0..e - s { *os.add(i) = f(*xs.add(i)); }
    });
}
pub fn unary(op: i32, n: usize, x: P<f32>, o: P<f32>, a: f32) {
    const C: usize = 32768; // barato
    const H: usize = 4096; // caro
    match op {
        0 => map1(n, H, x, o, exp),
        1 => map1(n, H, x, o, ln),
        2 => map1(n, H, x, o, tanh),
        3 => map1(n, H, x, o, sigmoid),
        4 => map1(n, C, x, o, |v| if v > 0.0 || v != v { v } else { 0.0 }),
        5 => map1(n, H, x, o, |v| v * phi(v)),
        6 => map1(n, H, x, o, |v| phi(v) + v * pdf(v)), // derivada da gelu
        7 => map1(n, H, x, o, |v| v * sigmoid(v)),
        8 => map1(n, H, x, o, |v| { let s = sigmoid(v); s + v * s * (1.0 - s) }), // derivada da silu
        9 => par_for(n, H, |s, e| unsafe { sqrt_slice(x.sl(s, e), o.slm(s, e)) }),
        10 => map1(n, C, x, o, |v| v.abs()),
        11 => map1(n, C, x, o, move |v| if v > 0.0 { v } else { a * v }),
        12 => map1(n, C, x, o, |v| v * v),
        13 => map1(n, C, x, o, |v| 1.0 / v),
        _ => {}
    }
}
#[inline(always)]
fn map2(n: usize, mode: i32, inner: usize, a: P<f32>, b: P<f32>, o: P<f32>, f: impl Fn(f32, f32) -> f32 + Sync) {
    match mode {
        0 => par_for(n, 32768, |s, e| unsafe {
            let (x, y, z) = (a.at(s) as *const f32, b.at(s) as *const f32, o.at(s));
            for i in 0..e - s { *z.add(i) = f(*x.add(i), *y.add(i)); }
        }),
        1 => { let y = unsafe { *b.0 }; map1(n, 32768, a, o, |x| f(x, y)) }
        // b tem `inner` valores e se repete em cada linha de a
        _ => {
            let rows = n / inner;
            par_for(rows, (32768 / inner).max(1), |s, e| unsafe {
                for r in s..e {
                    let (x, y, z) = (a.at(r * inner) as *const f32, b.at(0) as *const f32, o.at(r * inner));
                    for i in 0..inner { *z.add(i) = f(*x.add(i), *y.add(i)); }
                }
            });
        }
    }
}
pub fn binary(op: i32, mode: i32, n: usize, inner: usize, a: P<f32>, b: P<f32>, o: P<f32>) {
    match op {
        0 => map2(n, mode, inner, a, b, o, |x, y| x + y),
        1 => map2(n, mode, inner, a, b, o, |x, y| x - y),
        2 => map2(n, mode, inner, a, b, o, |x, y| x * y),
        3 => map2(n, mode, inner, a, b, o, |x, y| x / y),
        4 => map2(n, mode, inner, a, b, o, |x, y| y - x),
        5 => map2(n, mode, inner, a, b, o, |x, y| y / x),
        6 => map2(n, mode, inner, a, b, o, |g, x| if x > 0.0 { g } else { 0.0 }), // derivada da relu
        _ => {}
    }
}
/// y += s·x
pub fn axpy(n: usize, s: f32, x: P<f32>, y: P<f32>) {
    par_for(n, 32768, |b, e| unsafe {
        let (xs, ys) = (x.at(b) as *const f32, y.at(b));
        for i in 0..e - b { *ys.add(i) += s * *xs.add(i); }
    });
}
#[inline(always)]
fn lanes_sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut a = [0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it { for i in 0..16 { a[i] += f(c[i]); } }
    let mut s = 0.0;
    for v in a { s += v; }
    for v in it.remainder() { s += f(*v); }
    s
}
pub fn sum(x: &[f32]) -> f64 {
    let mut t = 0f64;
    for c in x.chunks(4096) { t += lanes_sum(c, |v| v) as f64; }
    t
}
pub fn sum_sq(x: &[f32]) -> f64 {
    let mut t = 0f64;
    for c in x.chunks(4096) { t += lanes_sum(c, |v| v * v) as f64; }
    t
}
/// Softmax por linha; com log = true devolve log-softmax.
pub fn softmax(rows: usize, d: usize, x: P<f32>, o: P<f32>, log: bool) {
    par_for(rows, (4096 / d).max(1), |s, e| for r in s..e {
        let (src, dst) = unsafe { (x.sl(r * d, r * d + d), o.slm(r * d, r * d + d)) };
        let mut m = f32::NEG_INFINITY;
        let mut bad = false;
        for v in src { m = m.max(*v); bad |= *v != *v; }
        if bad { dst.fill(f32::NAN); continue; }
        if log {
            let mut t = 0f32;
            for c in src.chunks(1024) { t += lanes_sum(c, |v| exp(v - m)); }
            let l = ln(t) + m;
            for (o, v) in dst.iter_mut().zip(src) { *o = v - l; }
        } else {
            for (o, v) in dst.iter_mut().zip(src) { *o = exp(v - m); }
            let inv = 1.0 / lanes_sum(dst, |v| v);
            for o in dst.iter_mut() { *o *= inv; }
        }
    });
}
/// dx = p·(g − Σ g·p) : derivada da softmax, p = saída.
pub fn softmax_back(rows: usize, d: usize, p: P<f32>, g: P<f32>, o: P<f32>) {
    par_for(rows, (8192 / d).max(1), |s, e| for r in s..e {
        let (p, g, o) = unsafe { (p.sl(r * d, r * d + d), g.sl(r * d, r * d + d), o.slm(r * d, r * d + d)) };
        let mut t = 0f32;
        for i in 0..d { t += p[i] * g[i]; }
        for i in 0..d { o[i] = p[i] * (g[i] - t); }
    });
}
/// Normaliza cada linha: o = (x−média)/√(var+eps); guarda 1/√(var+eps) em `inv`.
pub fn norm(rows: usize, d: usize, x: P<f32>, o: P<f32>, inv: P<f32>, eps: f32) {
    par_for(rows, (8192 / d).max(1), |s, e| for r in s..e {
        let (x, o) = unsafe { (x.sl(r * d, r * d + d), o.slm(r * d, r * d + d)) };
        let m = lanes_sum(x, |v| v) / d as f32;
        let var = lanes_sum(x, |v| (v - m) * (v - m)) / d as f32;
        let mut q = [0f32];
        sqrt_slice(&[var + eps], &mut q);
        let k = 1.0 / q[0];
        unsafe { *inv.at(r) = k; }
        for (o, v) in o.iter_mut().zip(x) { *o = (v - m) * k; }
    });
}
/// Derivada de `norm`: dx = inv·(g − média(g) − y·média(g·y)).
pub fn norm_back(rows: usize, d: usize, y: P<f32>, inv: P<f32>, g: P<f32>, o: P<f32>) {
    par_for(rows, (8192 / d).max(1), |s, e| for r in s..e {
        let (y, g, o) = unsafe { (y.sl(r * d, r * d + d), g.sl(r * d, r * d + d), o.slm(r * d, r * d + d)) };
        let k = unsafe { *inv.at(r) };
        let mg = lanes_sum(g, |v| v) / d as f32;
        let mut t = 0f32;
        for i in 0..d { t += g[i] * y[i]; }
        let t = t / d as f32;
        for i in 0..d { o[i] = k * (g[i] - mg - y[i] * t); }
    });
}

// ------------------------------------------------------------------ otimizadores
#[allow(clippy::too_many_arguments)]
pub fn sgd(n: usize, p: P<f32>, g: P<f32>, v: P<f32>, lr: f32, mom: f32, wd: f32, nesterov: bool) {
    par_for(n, 16384, |s, e| unsafe {
        let (p, g) = (p.slm(s, e), g.sl(s, e));
        if mom == 0.0 { for i in 0..p.len() { p[i] -= lr * (g[i] + wd * p[i]); } return; }
        let v = v.slm(s, e);
        for i in 0..p.len() {
            let d = g[i] + wd * p[i];
            v[i] = mom * v[i] + d;
            p[i] -= lr * if nesterov { d + mom * v[i] } else { v[i] };
        }
    });
}
#[allow(clippy::too_many_arguments)]
pub fn adam(n: usize, p: P<f32>, g: P<f32>, m: P<f32>, v: P<f32>, lr: f32, b1: f32, b2: f32, eps: f32, l2: f32, decay: f32, c1: f32, c2: f32) {
    par_for(n, 8192, |s, e| {
        let mut b = s;
        let (mut t, mut q) = ([0f32; 256], [0f32; 256]);
        while b < e {
            let l = 256.min(e - b);
            let (p, g, m, v) = unsafe { (p.slm(b, b + l), g.sl(b, b + l), m.slm(b, b + l), v.slm(b, b + l)) };
            for i in 0..l {
                let d = g[i] + l2 * p[i];
                m[i] = b1 * m[i] + (1.0 - b1) * d;
                v[i] = b2 * v[i] + (1.0 - b2) * d * d;
                t[i] = v[i] * c2;
            }
            sqrt_slice(&t[..l], &mut q[..l]);
            let (a, k) = (lr * c1, 1.0 - lr * decay);
            for i in 0..l { p[i] = p[i] * k - a * m[i] / (q[i] + eps); }
            b += l;
        }
    });
}
