//! Convolução 2D por im2col + multiplicação de matrizes, e max-pool.
use crate::gemm::{igemm, matmul, quantize, Mat, Mode, Scratch};
use crate::pool::{par_for, MAXT, P};

static COL: Scratch = Scratch::new();
static TMP: Scratch = Scratch::new();
static GCOL: Scratch = Scratch::new();
static QX: Scratch = Scratch::new();
static QW: Scratch = Scratch::new();
static IMG: Scratch = Scratch::new();
pub fn release_all() { for s in [&COL, &TMP, &GCOL, &QX, &QW, &IMG] { s.slot(MAXT).release(); } }

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Geo {
    pub n: usize, pub c: usize, pub h: usize, pub w: usize, pub oc: usize, pub oh: usize, pub ow: usize,
    pub kh: usize, pub kw: usize, pub stride: usize, pub pad: usize, pub dil: usize, pub groups: usize,
}
impl Geo {
    /// Faixa de colunas de saída que caem dentro da imagem para o deslocamento `off` do filtro.
    #[inline] fn range(&self, off: usize, size: usize, out: usize) -> (usize, usize) {
        let lo = self.pad.saturating_sub(off).div_ceil(self.stride);
        let hi = if size + self.pad > off { (size + self.pad - off - 1) / self.stride + 1 } else { 0 };
        (lo.min(out), hi.min(out).max(lo.min(out)))
    }
}
/// Percorre (linha do filtro, imagem, linha de saída) chamando f(índice em x, índice em col, quantidade).
#[inline(always)]
unsafe fn walk<T: Copy>(g: &Geo, row: usize, nb: usize, xs: usize, f: &mut impl FnMut(usize, usize, usize), mut zero: impl FnMut(usize, usize), _t: core::marker::PhantomData<T>) {
    let l = g.oh * g.ow;
    let (c, ky, kx) = (row / (g.kh * g.kw), row / g.kw % g.kh * g.dil, row % g.kw * g.dil);
    let (ylo, yhi) = g.range(ky, g.h, g.oh);
    let (xlo, xhi) = g.range(kx, g.w, g.ow);
    for im in 0..nb {
        let base = im * l;
        zero(base, base + ylo * g.ow);
        for oy in ylo..yhi {
            let o = base + oy * g.ow;
            zero(o, o + xlo);
            if xhi > xlo {
                f(im * xs + c * g.h * g.w + (oy * g.stride + ky - g.pad) * g.w + xlo * g.stride + kx - g.pad, o + xlo, xhi - xlo);
            }
            zero(o + xhi, o + g.ow);
        }
        zero(base + yhi * g.ow, base + l);
    }
}
/// col[K][nb·L] a partir de nb imagens; `cin` canais por grupo, `xs` = passo entre imagens.
pub fn im2col<T: Copy + Default>(g: &Geo, cin: usize, nb: usize, x: P<T>, xs: usize, col: P<T>) {
    let l = nb * g.oh * g.ow;
    par_for(cin * g.kh * g.kw, (32768 / l).max(1), |s, e| for row in s..e {
        let d = P(col.at(row * l));
        unsafe {
            walk::<T>(g, row, nb, xs, &mut |xi, o, n| {
                if g.stride == 1 { core::ptr::copy_nonoverlapping(x.at(xi), d.at(o), n); }
                else { for i in 0..n { *d.at(o + i) = *x.at(xi + i * g.stride); } }
            }, |a, b| if b > a { d.slm(a, b).fill(T::default()) }, core::marker::PhantomData);
        }
    });
}
/// Caminho inverso: soma cada coluna de volta na imagem.
pub fn col2im<T: Copy + core::ops::AddAssign>(g: &Geo, cin: usize, nb: usize, col: P<T>, x: P<T>, xs: usize) {
    let l = nb * g.oh * g.ow;
    let kk = g.kh * g.kw;
    // cada canal só é escrito por uma thread (par_for alinha em 16: aqui a divisão é manual)
    crate::pool::par_tasks(cin, if cin * kk * l > 65536 { crate::pool::threads() } else { 1 }, |_, c| for row in c * kk..(c + 1) * kk {
        let s = P(col.at(row * l));
        unsafe {
            walk::<T>(g, row, nb, xs, &mut |xi, o, n| {
                if g.stride == 1 { let (d, s) = (x.at(xi), s.at(o)); for i in 0..n { *d.add(i) += *s.add(i); } }
                else { for i in 0..n { *x.at(xi + i * g.stride) += *s.at(o + i); } }
            }, |_, _| {}, core::marker::PhantomData);
        }
    });
}
/// Quantas imagens por vez: o bloco desdobrado tem que caber mais ou menos no cache L2.
fn chunk(g: &Geo, bytes: usize) -> usize {
    let k = g.c / g.groups * g.kh * g.kw * g.oh * g.ow * bytes;
    (700_000 / k.max(1)).clamp(1, g.n.max(1))
}
/// Troca [oc][nb·L] <-> [nb][OC][L] (só o grupo atual).
fn swap(g: &Geo, oc: usize, nb: usize, flat: P<f32>, y: P<f32>, to_y: bool) {
    let l = g.oh * g.ow;
    par_for(oc * nb, (32768 / l).max(1), |s, e| for t in s..e {
        let (c, im) = (t / nb, t % nb);
        let (a, b) = (flat.at((c * nb + im) * l), y.at((im * g.oc + c) * l));
        unsafe { if to_y { core::ptr::copy_nonoverlapping(a, b, l) } else { core::ptr::copy_nonoverlapping(b, a, l) } }
    });
}
pub fn forward(g: &Geo, x: P<f32>, w: P<f32>, y: P<f32>, mode: Mode) {
    if mode.engine >= 0 { return forward_q(g, x, w, y, mode.engine); }
    let (ci, co, l) = (g.c / g.groups, g.oc / g.groups, g.oh * g.ow);
    let kd = ci * g.kh * g.kw;
    let step = chunk(g, 4);
    let mut i = 0;
    while i < g.n {
        let nb = step.min(g.n - i);
        let col = P(COL.slot(MAXT).get::<f32>(kd * nb * l));
        let tmp = P(TMP.slot(MAXT).get::<f32>(co * nb * l));
        for q in 0..g.groups {
            im2col(g, ci, nb, P(x.at((i * g.c + q * ci) * g.h * g.w)), g.c * g.h * g.w, col);
            unsafe { tmp.slm(0, co * nb * l).fill(0.0); }
            matmul(co, nb * l, kd, Mat { p: P(w.at(q * co * kd)), rs: kd, cs: 1 }, co * kd, Mat { p: col, rs: nb * l, cs: 1 }, kd * nb * l, tmp, nb * l, mode);
            swap(g, co, nb, tmp, P(y.at((i * g.oc + q * co) * l)), true);
        }
        i += nb;
    }
}
/// Soma em gx (se não nulo) e gw as derivadas.
#[allow(clippy::too_many_arguments)]
pub fn backward(g: &Geo, x: P<f32>, w: P<f32>, gy: P<f32>, gx: P<f32>, gw: P<f32>, mode: Mode) {
    if mode.engine >= 0 { return backward_q(g, x, w, gy, gx, gw, mode); }
    let (ci, co, l) = (g.c / g.groups, g.oc / g.groups, g.oh * g.ow);
    let kd = ci * g.kh * g.kw;
    let step = chunk(g, 4);
    let xs = g.c * g.h * g.w;
    let mut i = 0;
    while i < g.n {
        let nb = step.min(g.n - i);
        let nl = nb * l;
        let col = P(COL.slot(MAXT).get::<f32>(kd * nl));
        let tmp = P(TMP.slot(MAXT).get::<f32>(co * nl));
        for q in 0..g.groups {
            let seed = |s: u32| if s == 0 { 0 } else { s.wrapping_add((i * g.groups + q) as u32 * 7919) | 1 };
            swap(g, co, nb, tmp, P(gy.at((i * g.oc + q * co) * l)), false);
            let ww = P(w.at(q * co * kd));
            if !gw.0.is_null() {
                im2col(g, ci, nb, P(x.at((i * g.c + q * ci) * g.h * g.w)), xs, col);
                matmul(co, kd, nl, Mat { p: tmp, rs: nl, cs: 1 }, co * nl, Mat { p: col, rs: 1, cs: nl }, kd * nl, P(gw.at(q * co * kd)), kd,
                    Mode { engine: mode.engine, seed_a: seed(mode.seed_a), seed_b: 0 });
            }
            if !gx.0.is_null() {
                let gc = P(GCOL.slot(MAXT).get::<f32>(kd * nl));
                unsafe { gc.slm(0, kd * nl).fill(0.0); }
                matmul(kd, nl, co, Mat { p: ww, rs: 1, cs: kd }, co * kd, Mat { p: tmp, rs: nl, cs: 1 }, co * nl, gc, nl,
                    Mode { engine: mode.engine, seed_a: 0, seed_b: seed(mode.seed_a) });
                col2im(g, ci, nb, gc, P(gx.at((i * g.c + q * ci) * g.h * g.w)), xs);
            }
        }
        i += nb;
    }
}
/// Ida em int8: quantiza a imagem uma vez e desdobra já em int8 (4x menos memória que f32).
fn forward_q(g: &Geo, x: P<f32>, w: P<f32>, y: P<f32>, engine: i32) {
    let (ci, co, l, xs) = (g.c / g.groups, g.oc / g.groups, g.oh * g.ow, g.c * g.h * g.w);
    let kd = ci * g.kh * g.kw;
    let qw = P(QW.slot(MAXT).get::<i8>(g.oc * kd));
    let sw = quantize(g.oc * kd, w, qw, 0);
    let step = chunk(g, 1);
    let mut i = 0;
    while i < g.n {
        let nb = step.min(g.n - i);
        let nl = nb * l;
        let qx = P(QX.slot(MAXT).get::<i8>(nb * xs));
        let s = quantize(nb * xs, P(x.at(i * xs)), qx, 0) * sw;
        let col = P(COL.slot(MAXT).get::<i8>(kd * nl));
        let tmp = P(TMP.slot(MAXT).get::<i32>(co * nl));
        for q in 0..g.groups {
            im2col(g, ci, nb, P(qx.at(q * ci * g.h * g.w)), xs, col);
            igemm(co, nl, kd, Mat { p: P(qw.at(q * co * kd)), rs: kd, cs: 1 }, Mat { p: col, rs: nl, cs: 1 }, tmp, nl, engine);
            par_for(co * nb, (16384 / l).max(1), |a, b| for t in a..b {
                let (c, im) = (t / nb, t % nb);
                let o = ((i + im) * g.oc + q * co + c) * l;
                unsafe { for (d, v) in y.slm(o, o + l).iter_mut().zip(tmp.sl((c * nb + im) * l, (c * nb + im + 1) * l)) { *d = *v as f32 * s; } }
            });
        }
        i += nb;
    }
}
fn backward_q(g: &Geo, x: P<f32>, w: P<f32>, gy: P<f32>, gx: P<f32>, gw: P<f32>, mode: Mode) {
    let (ci, co, l, xs) = (g.c / g.groups, g.oc / g.groups, g.oh * g.ow, g.c * g.h * g.w);
    let kd = ci * g.kh * g.kw;
    let qw = P(QW.slot(MAXT).get::<i8>(g.oc * kd));
    let sw = quantize(g.oc * kd, w, qw, 0);
    let step = chunk(g, 1);
    let mut i = 0;
    while i < g.n {
        let nb = step.min(g.n - i);
        let nl = nb * l;
        let (ny, seed) = (nb * g.oc * l, if mode.seed_a == 0 { 0 } else { mode.seed_a.wrapping_add(i as u32 * 7919) | 1 });
        // gradiente em int8, um canal por linha: [oc][nb][l]
        let buf = P(QX.slot(MAXT).get::<i8>(nb * xs + 2 * ny));
        let (qx, qg0, qg) = (buf, P(buf.at(nb * xs)), P(buf.at(nb * xs + ny)));
        let sg = quantize(ny, P(gy.at(i * g.oc * l)), qg0, seed);
        par_for(g.oc * nb, (65536 / l).max(1), |a, b| for t in a..b {
            let (c, im) = (t / nb, t % nb);
            unsafe { core::ptr::copy_nonoverlapping(qg0.at((im * g.oc + c) * l), qg.at(t * l), l); }
        });
        let col = P(COL.slot(MAXT).get::<i8>(kd * nl));
        let sx = if gw.0.is_null() { 0.0 } else { quantize(nb * xs, P(x.at(i * xs)), qx, 0) };
        let img = P(IMG.slot(MAXT).get::<i32>(if gx.0.is_null() { 0 } else { nb * xs }));
        if !gx.0.is_null() { par_for(nb * xs, 65536, |a, b| unsafe { img.slm(a, b).fill(0) }); }
        for q in 0..g.groups {
            let mg = Mat { p: P(qg.at(q * co * nl)), rs: nl, cs: 1 };
            if !gw.0.is_null() {
                im2col(g, ci, nb, P(qx.at(q * ci * g.h * g.w)), xs, col);
                let t = P(TMP.slot(MAXT).get::<i32>(co * kd));
                igemm(co, kd, nl, mg, Mat { p: col, rs: 1, cs: nl }, t, kd, mode.engine);
                let s = sg * sx;
                unsafe { for (d, v) in gw.slm(q * co * kd, (q + 1) * co * kd).iter_mut().zip(t.sl(0, co * kd)) { *d += *v as f32 * s; } }
            }
            if !gx.0.is_null() {
                let gc = P(GCOL.slot(MAXT).get::<i32>(kd * nl));
                igemm(kd, nl, co, Mat { p: P(qw.at(q * co * kd)), rs: 1, cs: kd }, mg, gc, nl, mode.engine);
                col2im(g, ci, nb, gc, P(img.at(q * ci * g.h * g.w)), xs);
            }
        }
        if !gx.0.is_null() {
            let s = sg * sw;
            par_for(nb * xs, 32768, |a, b| unsafe { for (d, v) in gx.slm(i * xs + a, i * xs + b).iter_mut().zip(img.sl(a, b)) { *d += *v as f32 * s; } });
        }
        i += nb;
    }
}
/// Copia uma matriz com passos quaisquer (em elementos) para memória contígua. Usada em trocas de eixos.
pub fn gather(dims: &[usize], strides: &[isize], src: P<f32>, dst: P<f32>) {
    let nd = dims.len();
    let (inner, st) = (dims[nd - 1], strides[nd - 1]);
    let outer: usize = dims[..nd - 1].iter().product();
    par_for(outer, (8192 / inner.max(1)).max(1), |s, e| for o in s..e {
        let (mut r, mut off) = (o, 0isize);
        for k in (0..nd - 1).rev() { off += (r % dims[k]) as isize * strides[k]; r /= dims[k]; }
        unsafe {
            let (a, d) = (src.at(0).wrapping_offset(off) as *const f32, dst.at(o * inner));
            if st == 1 { core::ptr::copy_nonoverlapping(a, d, inner); } else { for i in 0..inner { *d.add(i) = *a.offset(i as isize * st); } }
        }
    });
}
/// Max-pool sem dilatação; idx guarda a posição do máximo dentro do plano h·w.
pub fn maxpool(planes: usize, g: &Geo, x: P<f32>, y: P<f32>, idx: P<i32>) {
    let l = g.oh * g.ow;
    par_for(planes, (8192 / (l * g.kh * g.kw)).max(1), |s, e| for p in s..e {
        let src = unsafe { x.sl(p * g.h * g.w, (p + 1) * g.h * g.w) };
        for oy in 0..g.oh { for ox in 0..g.ow {
            let (mut m, mut at) = (f32::NEG_INFINITY, -1i32);
            for ky in 0..g.kh { for kx in 0..g.kw {
                let (yy, xx) = (oy * g.stride + ky, ox * g.stride + kx);
                if yy < g.pad || xx < g.pad || yy - g.pad >= g.h || xx - g.pad >= g.w { continue; }
                let i = (yy - g.pad) * g.w + xx - g.pad;
                if at < 0 || src[i] > m || src[i] != src[i] { m = src[i]; at = i as i32; }
            } }
            unsafe { *y.at(p * l + oy * g.ow + ox) = m; *idx.at(p * l + oy * g.ow + ox) = at; }
        } }
    });
}
pub fn maxpool_back(planes: usize, hw: usize, l: usize, idx: P<i32>, gy: P<f32>, gx: P<f32>) {
    for p in 0..planes { for i in 0..l { unsafe {
        let at = *idx.at(p * l + i);
        if at >= 0 { *gx.at(p * hw + at as usize) += *gy.at(p * l + i); }
    } } }
}
