//! Chamadas mínimas ao sistema (glibc), sem depender da std do Rust.
use core::ffi::c_void;

#[repr(C)]
pub struct Timespec { pub sec: i64, pub nsec: i64 }

extern "C" {
    fn syscall(num: i64, ...) -> i64;
    fn pthread_create(t: *mut usize, attr: *const c_void, f: extern "C" fn(*mut c_void) -> *mut c_void, arg: *mut c_void) -> i32;
    fn pthread_detach(t: usize) -> i32;
    fn posix_memalign(p: *mut *mut c_void, align: usize, size: usize) -> i32;
    fn free(p: *mut c_void);
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    fn clock_gettime(id: i32, t: *mut Timespec) -> i32;
    fn nanosleep(a: *const Timespec, b: *mut Timespec) -> i32;
    fn sysconf(n: i32) -> i64;
    fn getpid() -> i32;
    fn sched_yield() -> i32;
    fn sched_getcpu() -> i32;
    #[cfg(not(feature = "std"))]
    fn write(fd: i32, p: *const u8, n: usize) -> isize;
    fn abort() -> !;
}

#[cfg(target_arch = "x86_64")]
const SYS_FUTEX: i64 = 202;
#[cfg(not(target_arch = "x86_64"))]
const SYS_FUTEX: i64 = 98;

pub fn futex_wait(a: &core::sync::atomic::AtomicU32, val: u32) {
    unsafe { syscall(SYS_FUTEX, a.as_ptr(), 128i64, val as i64, 0i64, 0i64, 0i64); }
}
pub fn futex_wake(a: &core::sync::atomic::AtomicU32, n: i32) {
    unsafe { syscall(SYS_FUTEX, a.as_ptr(), 129i64, n as i64, 0i64, 0i64, 0i64); }
}
pub fn now_ns() -> u64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(1, &mut t); }
    t.sec as u64 * 1_000_000_000 + t.nsec as u64
}
pub fn sleep_ns(ns: u64) {
    let t = Timespec { sec: (ns / 1_000_000_000) as i64, nsec: (ns % 1_000_000_000) as i64 };
    unsafe { nanosleep(&t, core::ptr::null_mut()); }
}
pub fn ncpu() -> usize { unsafe { sysconf(84).max(1) as usize } }
#[cfg_attr(not(rvv), allow(dead_code))]
pub fn cpu() -> i32 { unsafe { sched_getcpu() } }
pub fn cede() { unsafe { sched_yield(); } }
pub fn pid() -> u32 { unsafe { getpid() as u32 } }
pub fn die(_msg: &str) -> ! {
    #[cfg(not(feature = "std"))]
    unsafe { write(2, _msg.as_ptr(), _msg.len()); }
    #[cfg(feature = "std")]
    std::eprintln!("{}", _msg);
    unsafe { abort() }
}
pub fn spawn(f: extern "C" fn(*mut c_void) -> *mut c_void, arg: usize) -> bool {
    let mut t = 0usize;
    unsafe {
        if pthread_create(&mut t, core::ptr::null(), f, arg as *mut c_void) != 0 { return false; }
        pthread_detach(t);
    }
    true
}
/// Prende a thread atual em um núcleo. Devolve false se o sistema não deixou.
pub fn pin(cpu: usize) -> bool {
    let mut mask = [0u64; 16];
    mask[cpu / 64] = 1 << (cpu % 64);
    unsafe { sched_setaffinity(0, 128, mask.as_ptr()) == 0 }
}

/// Memória alinhada em 64 bytes que só cresce (reaproveitada entre chamadas).
pub struct Buf { p: *mut c_void, cap: usize }
impl Buf {
    pub const fn new() -> Self { Buf { p: core::ptr::null_mut(), cap: 0 } }
    pub fn get<T>(&mut self, n: usize) -> *mut T {
        let bytes = (n * core::mem::size_of::<T>() + 63) & !63;
        if bytes > self.cap {
            unsafe {
                if !self.p.is_null() { free(self.p); }
                self.p = core::ptr::null_mut();
                self.cap = 0;
                if posix_memalign(&mut self.p, 64, bytes) != 0 { die("artflow: sem memoria RAM\n"); }
            }
            self.cap = bytes;
        }
        self.p as *mut T
    }
    pub fn release(&mut self) {
        unsafe { if !self.p.is_null() { free(self.p); } }
        self.p = core::ptr::null_mut();
        self.cap = 0;
    }
}
