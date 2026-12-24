//! Peças do treino 100% inteiro: nenhuma conta em ponto flutuante neste arquivo.
use crate::gemm::hash;
use crate::pool::{par_for, P};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// int32 -> int8 dividindo por 2^s, com o menor s que faz caber em ±127. Devolve s.
pub fn requant(n: usize, x: P<i32>, out: P<i8>, seed: u32) -> i32 {
    let best = AtomicU32::new(0);
    par_for(n, 32768, |s, e| {
        let mut m = 0u32;
        for v in unsafe { x.sl(s, e) } { m = m.max(v.unsigned_abs()); }
        best.fetch_max(m, Relaxed);
    });
    let m = best.load(Relaxed);
    let mut sh = 0u32;
    while (m >> sh) > 127 { sh += 1; }
    par_for(n, 32768, |s, e| {
        let (src, dst) = unsafe { (x.sl(s, e), out.slm(s, e)) };
        if sh == 0 { for (d, v) in dst.iter_mut().zip(src) { *d = *v as i8; } return; }
        let half = 1i32 << (sh - 1);
        let mask = (1u32 << sh) - 1;
        for (i, (d, v)) in dst.iter_mut().zip(src).enumerate() {
            let r = if seed == 0 { half } else { (hash((s + i) as u32, seed) & mask) as i32 };
            // satura antes de somar para não estourar o int32
            *d = (v.saturating_add(r) >> sh).clamp(-127, 127) as i8;
        }
    });
    sh as i32
}
/// Peso mestre int32 com momento: v += (g·mul)>>sh − v>>mom ; w −= v.
#[allow(clippy::too_many_arguments)]
pub fn update(n: usize, w: P<i32>, v: P<i32>, g: P<i32>, mul: i32, sh: i32, mom: i32, limit: i32) {
    par_for(n, 16384, |s, e| {
        let (w, v, g) = unsafe { (w.slm(s, e), v.slm(s, e), g.sl(s, e)) };
        for i in 0..w.len() {
            let t = g[i] as i64 * mul as i64;
            let d = if sh > 0 { (t + (1i64 << (sh.min(62) - 1))) >> sh.min(62) } else { t << (-sh).min(24) };
            let d = d.clamp(-(1 << 28), 1 << 28) as i32;
            let nv = if mom > 0 { v[i] - (v[i] >> mom) + d } else { d };
            v[i] = nv.clamp(-(1 << 29), 1 << 29);
            w[i] = (w[i] - v[i]).clamp(-limit, limit);
        }
    });
}
/// Softmax + entropia cruzada só com inteiros. logits = m·2^e. Gradiente (p − alvo) em Q15.
/// Devolve a soma da perda em Q10 (para acompanhar o treino).
pub fn softmax_ce(rows: usize, d: usize, x: P<i8>, e: i32, y: P<i32>, g: P<i32>) -> i64 {
    let mut loss = 0i64;
    for r in 0..rows {
        let (x, g) = unsafe { (x.sl(r * d, r * d + d), g.slm(r * d, r * d + d)) };
        let m = x.iter().copied().max().unwrap_or(0) as i64;
        let mut sum = 0i64;
        for i in 0..d {
            // t = (x−max)·log2(e) em Q10
            let q = (x[i] as i64 - m) * 1477;
            let t = if e >= 0 { q << e.min(20) } else { q >> (-e).min(40) };
            let k = ((-t) >> 10) + if t & 1023 != 0 { 1 } else { 0 }; // 2^t = 2^f / 2^k, f em [0,1)
            let f = t + (k << 10);
            let p = 65536 + f * 45 + ((f * f * 22) >> 10) - f * 3; // 2^f ≈ 1 + 0,656f + 0,344f²
            g[i] = if k > 30 { 0 } else { (p >> k) as i32 };
            sum += g[i] as i64;
        }
        let t = unsafe { *y.at(r) } as usize;
        for (i, v) in g.iter_mut().enumerate() {
            let p = ((*v as i64) << 15) / sum.max(1);
            *v = p as i32 - if i == t { 32768 } else { 0 };
            if i == t { loss += neg_ln_q15(p.max(1) as u32); }
        }
    }
    loss
}
/// −ln(p/32768) em Q10, com inteiros (log2 por quadrados sucessivos).
fn neg_ln_q15(p: u32) -> i64 {
    let msb = 31 - p.leading_zeros();
    let mut x = (p as u64) << (31 - msb); // [1,2) em Q31
    let mut l = (msb as i64) << 10;
    for b in (0..10).rev() {
        x = (x * x) >> 31;
        if x >= 1 << 32 { x >>= 1; l += 1 << b; }
    }
    (((15 << 10) - l) * 710) >> 10
}
