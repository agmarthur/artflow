//! Threads fixas, uma por núcleo. Quais núcleos têm IME é medido na placa (af_probe_ime), não suposto.
use crate::sys;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

pub const MAXT: usize = 8;

type Job = *const (dyn Fn(usize) + Sync);
static mut JOB: Option<Job> = None;
static WAKE: [AtomicU32; MAXT] = [const { AtomicU32::new(0) }; MAXT];
static PINNED: [AtomicBool; MAXT] = [const { AtomicBool::new(false) }; MAXT];
static ASLEEP: [AtomicU32; MAXT] = [const { AtomicU32::new(0) }; MAXT];
const SPIN_NS: u64 = 60_000;
static REMAIN: AtomicU32 = AtomicU32::new(0);
static OWNER: AtomicU32 = AtomicU32::new(0);
static SPAWNED: AtomicUsize = AtomicUsize::new(0);
static LOCK: AtomicU32 = AtomicU32::new(0);
pub static THREADS: AtomicUsize = AtomicUsize::new(4);
/// Bit i ligado = núcleo i executa `vmadot`.
pub static IME_MASK: AtomicU32 = AtomicU32::new(0);
/// Porcentagem de tempo que o núcleo pode trabalhar (100 = sem pausas).
pub static DUTY: AtomicU32 = AtomicU32::new(100);
static DEBT: AtomicU64 = AtomicU64::new(0);
pub static BUSY_NS: AtomicU64 = AtomicU64::new(0);

extern "C" fn worker(arg: *mut c_void) -> *mut c_void {
    // arg = id | (valor de WAKE já visto << 8)
    let id = arg as usize & 0xff;
    let mut seen = (arg as usize >> 8) as u32;
    let ok = id < sys::ncpu() && sys::pin(id);
    PINNED[id].store(ok, Release);
    loop {
        // Espera acordada um instante (as etapas de uma conta vêm coladas) e depois dorme de verdade.
        let t0 = sys::now_ns();
        let limite = if DUTY.load(Relaxed) < 100 { 0 } else { SPIN_NS };
        while WAKE[id].load(Acquire) == seen {
            for _ in 0..32 { core::hint::spin_loop(); }
            if WAKE[id].load(Acquire) == seen && sys::now_ns() - t0 > limite {
                ASLEEP[id].store(1, SeqCst);
                if WAKE[id].load(SeqCst) == seen { sys::futex_wait(&WAKE[id], seen); }
                ASLEEP[id].store(0, SeqCst);
            }
        }
        seen = WAKE[id].load(Acquire);
        unsafe { if let Some(j) = JOB { (*j)(id); } }
        if REMAIN.fetch_sub(1, AcqRel) == 1 { sys::futex_wake(&REMAIN, 1); }
    }
}

/// Trava global: uma operação de cada vez usa as threads e a memória de rascunho.
pub struct Guard;
pub fn lock() -> Guard {
    let me = sys::pid();
    if OWNER.load(Acquire) != me {
        // primeiro uso, ou processo filho de um fork: as threads antigas não existem aqui
        if OWNER.swap(me, AcqRel) != 0 { SPAWNED.store(0, Release); LOCK.store(0, Release); REMAIN.store(0, Release); }
    }
    if LOCK.compare_exchange(0, 1, Acquire, Relaxed).is_err() {
        while LOCK.swap(2, Acquire) != 0 { sys::futex_wait(&LOCK, 2); }
    }
    Guard
}
impl Drop for Guard {
    fn drop(&mut self) {
        if LOCK.swap(0, Release) == 2 { sys::futex_wake(&LOCK, 1); }
        let owed = DEBT.load(Relaxed);
        if owed > 2_000_000 { DEBT.store(0, Relaxed); sys::sleep_ns(owed.min(2_000_000_000)); }
    }
}

pub fn threads() -> usize { THREADS.load(Relaxed).clamp(1, MAXT) }
/// A thread `id` pode executar IME? (só se estiver presa num núcleo que tem)
pub fn can_ime(id: usize) -> bool { id < MAXT && IME_MASK.load(Relaxed) >> id & 1 == 1 && PINNED[id].load(Acquire) }
/// Quantos núcleos seguidos, a partir do 0, têm IME.
pub fn ime_cores() -> usize { IME_MASK.load(Relaxed).trailing_ones() as usize }

/// Roda `f(id)` nas threads 0..n e espera todas. Precisa da trava global.
pub fn run(n: usize, f: &(dyn Fn(usize) + Sync)) {
    let n = n.clamp(1, MAXT);
    let t0 = sys::now_ns();
    while SPAWNED.load(Acquire) < n {
        let id = SPAWNED.load(Acquire);
        let seen = WAKE[id].load(Acquire) as usize;
        if !sys::spawn(worker, id | seen << 8) { sys::die("artflow: nao consegui criar threads\n"); }
        SPAWNED.store(id + 1, Release);
    }
    unsafe { JOB = Some(core::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f)); }
    REMAIN.store(n as u32, Release);
    for w in WAKE.iter().take(n) .enumerate() {
        let (i, w) = w;
        w.fetch_add(1, SeqCst);
        if ASLEEP[i].load(SeqCst) != 0 { sys::futex_wake(w, 1); }
    }
    let mut voltas = 0;
    loop {
        let r = REMAIN.load(Acquire);
        if r == 0 { break; }
        // cede o núcleo em vez de travá-lo: a thread de trabalho pode estar neste mesmo
        if voltas < 100 && DUTY.load(Relaxed) == 100 { voltas += 1; sys::cede(); continue; }
        sys::futex_wait(&REMAIN, r);
    }
    unsafe { JOB = None; }
    let dt = sys::now_ns() - t0;
    BUSY_NS.fetch_add(dt, Relaxed);
    let d = DUTY.load(Relaxed).clamp(5, 100) as u64;
    if d < 100 { DEBT.fetch_add(dt * (100 - d) / d, Relaxed); }
}

/// Divide 0..len entre as threads. `grain` = tamanho mínimo que compensa uma thread.
pub fn par_for(len: usize, grain: usize, f: impl Fn(usize, usize) + Sync) {
    let nt = threads().min(len / grain.max(1)).max(1);
    if nt == 1 { f(0, len); return; }
    let step = (len.div_ceil(nt) + 15) & !15;
    run(nt, &|id| {
        let (s, e) = ((id * step).min(len), ((id + 1) * step).min(len));
        if s < e { f(s, e); }
    });
}
/// Tarefas numeradas 0..n pegas por quem estiver livre.
pub fn par_tasks(n: usize, nt: usize, f: impl Fn(usize, usize) + Sync) { par_tasks_on(n, nt, false, f) }
/// `force`: usa as threads fixas mesmo com uma tarefa só (a IME exige núcleo certo).
pub fn par_tasks_on(n: usize, nt: usize, force: bool, f: impl Fn(usize, usize) + Sync) {
    if n == 0 { return; }
    let nt = nt.min(n).max(1);
    if nt == 1 && !force { for t in 0..n { f(MAXT, t); } return; }
    let next = AtomicUsize::new(0);
    run(nt, &|id| loop {
        let t = next.fetch_add(1, Relaxed);
        if t >= n { break; }
        f(id, t);
    });
}

/// Ponteiro que pode atravessar threads (cada thread escreve em uma parte diferente).
pub struct P<T>(pub *mut T);
impl<T> Clone for P<T> { fn clone(&self) -> Self { *self } }
impl<T> Copy for P<T> {}
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T> P<T> {
    pub fn c(p: *const T) -> Self { P(p as *mut T) }
    #[inline(always)] pub fn at(self, i: usize) -> *mut T { self.0.wrapping_add(i) }
    #[inline(always)] pub unsafe fn sl<'a>(self, s: usize, e: usize) -> &'a [T] { core::slice::from_raw_parts(self.0.add(s), e - s) }
    #[inline(always)] pub unsafe fn slm<'a>(self, s: usize, e: usize) -> &'a mut [T] { core::slice::from_raw_parts_mut(self.0.add(s), e - s) }
}
