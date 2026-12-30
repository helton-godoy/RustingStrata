//! Batched `O_DIRECT` random-row reader (`io_uring` raw Linux syscall with parallel `pread` pool fallback),
//! 64-shard compressed-row [`PleRowCache`], optional NVMe APST keepalive, and async [`PlePrefetcher`].

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const ALIGN: usize = 4096;
const POOL_THREADS: usize = 8;
const CACHE_SHARDS: usize = 64;

#[cfg(target_os = "linux")]
mod linux_uring {
    use std::ffi::c_void;
    use std::io;

    const SYS_IO_URING_SETUP: i64 = 425;
    const SYS_IO_URING_ENTER: i64 = 426;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x8000_000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
    const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    const IORING_OP_READ: u8 = 22;

    unsafe extern "C" {
        fn syscall(num: i64, ...) -> i64;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        op_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        pad2: [u64; 2],
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    pub struct Uring {
        fd: i32,
        sq_ptr: *mut u8,
        sq_len: usize,
        cq_ptr: *mut u8,
        cq_len: usize,
        sqes: *mut IoUringSqe,
        sqes_len: usize,
        sq_tail_off: usize,
        sq_mask: u32,
        sq_array_off: usize,
        cq_head_off: usize,
        cq_tail_off: usize,
        cq_mask: u32,
        cqes_off: usize,
        entries: usize,
    }

    unsafe impl Send for Uring {}

    impl Drop for Uring {
        fn drop(&mut self) {
            unsafe {
                if !self.sqes.is_null() { munmap(self.sqes as *mut c_void, self.sqes_len); }
                if !self.cq_ptr.is_null() && self.cq_ptr != self.sq_ptr { munmap(self.cq_ptr as *mut c_void, self.cq_len); }
                if !self.sq_ptr.is_null() { munmap(self.sq_ptr as *mut c_void, self.sq_len); }
                if self.fd >= 0 { close(self.fd); }
            }
        }
    }

    impl Uring {
        pub fn new(entries: u32) -> io::Result<Self> {
            let mut p = IoUringParams::default();
            let fd = unsafe { syscall(SYS_IO_URING_SETUP, entries, &mut p as *mut IoUringParams) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let fd = fd as i32;
            let sq_len = p.sq_off.array as usize + (p.sq_entries as usize) * std::mem::size_of::<u32>();
            let cq_len = p.cq_off.cqes as usize + (p.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
            let sq_map_len = if (p.features & IORING_FEAT_SINGLE_MMAP) != 0 { sq_len.max(cq_len) } else { sq_len };
            let prot = 1 | 2; // PROT_READ | PROT_WRITE
            let flags = 1 | 0x8000; // MAP_SHARED | MAP_POPULATE
            let sq_ptr = unsafe { mmap(std::ptr::null_mut(), sq_map_len, prot, flags, fd, IORING_OFF_SQ_RING) };
            if sq_ptr as isize == -1 {
                unsafe { close(fd); }
                return Err(io::Error::last_os_error());
            }
            let cq_ptr = if (p.features & IORING_FEAT_SINGLE_MMAP) != 0 {
                sq_ptr as *mut u8
            } else {
                let c = unsafe { mmap(std::ptr::null_mut(), cq_len, prot, flags, fd, IORING_OFF_CQ_RING) };
                if c as isize == -1 {
                    let err = io::Error::last_os_error();
                    unsafe { munmap(sq_ptr, sq_map_len); close(fd); }
                    return Err(err);
                }
                c as *mut u8
            };
            let sqes_len = (p.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
            let sqes = unsafe { mmap(std::ptr::null_mut(), sqes_len, prot, flags, fd, IORING_OFF_SQES) };
            if sqes as isize == -1 {
                let err = io::Error::last_os_error();
                unsafe {
                    if cq_ptr != sq_ptr as *mut u8 { munmap(cq_ptr as *mut c_void, cq_len); }
                    munmap(sq_ptr, sq_map_len);
                    close(fd);
                }
                return Err(err);
            }
            let sq_mask = unsafe { *(sq_ptr as *const u8).add(p.sq_off.ring_mask as usize).cast::<u32>() };
            let cq_mask = unsafe { *cq_ptr.add(p.cq_off.ring_mask as usize).cast::<u32>() };
            Ok(Self {
                fd,
                sq_ptr: sq_ptr as *mut u8,
                sq_len: sq_map_len,
                cq_ptr,
                cq_len,
                sqes: sqes as *mut IoUringSqe,
                sqes_len,
                sq_tail_off: p.sq_off.tail as usize,
                sq_mask,
                sq_array_off: p.sq_off.array as usize,
                cq_head_off: p.cq_off.head as usize,
                cq_tail_off: p.cq_off.tail as usize,
                cq_mask,
                cqes_off: p.cq_off.cqes as usize,
                entries: p.sq_entries as usize,
            })
        }

        pub fn submit_reads(&mut self, raw_fd: i32, ops: &[(u64, *mut u8, u32)]) -> io::Result<()> {
            use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Release}};
            let mut pos = 0usize;
            while pos < ops.len() {
                let chunk = (ops.len() - pos).min(self.entries);
                let tail_ptr = unsafe { &*(self.sq_ptr.add(self.sq_tail_off) as *const AtomicU32) };
                let mut tail = tail_ptr.load(Acquire);
                let arr_ptr = unsafe { self.sq_ptr.add(self.sq_array_off) as *mut u32 };
                for (i, &(off, ptr, len)) in ops[pos..pos + chunk].iter().enumerate() {
                    let idx = (tail & self.sq_mask) as usize;
                    unsafe {
                        let sqe = &mut *self.sqes.add(idx);
                        *sqe = IoUringSqe {
                            opcode: IORING_OP_READ,
                            flags: 0,
                            ioprio: 0,
                            fd: raw_fd,
                            off,
                            addr: ptr as u64,
                            len,
                            op_flags: 0,
                            user_data: i as u64,
                            buf_index: 0,
                            personality: 0,
                            splice_fd_in: 0,
                            pad2: [0; 2],
                        };
                        *arr_ptr.add(idx) = idx as u32;
                    }
                    tail = tail.wrapping_add(1);
                }
                tail_ptr.store(tail, Release);
                let rc = unsafe { syscall(SYS_IO_URING_ENTER, self.fd, chunk as u32, chunk as u32, IORING_ENTER_GETEVENTS, std::ptr::null::<c_void>(), 0usize) };
                if rc < 0 {
                    return Err(io::Error::last_os_error());
                }
                let cq_head_ptr = unsafe { &*(self.cq_ptr.add(self.cq_head_off) as *const AtomicU32) };
                let cq_tail_ptr = unsafe { &*(self.cq_ptr.add(self.cq_tail_off) as *const AtomicU32) };
                let mut cq_head = cq_head_ptr.load(Acquire);
                let cq_tail = cq_tail_ptr.load(Acquire);
                let cqes = unsafe { self.cq_ptr.add(self.cqes_off) as *const IoUringCqe };
                let mut done = 0usize;
                while cq_head != cq_tail && done < chunk {
                    let cqe = unsafe { *cqes.add((cq_head & self.cq_mask) as usize) };
                    cq_head = cq_head.wrapping_add(1);
                    done += 1;
                    if cqe.res < 0 {
                        cq_head_ptr.store(cq_head, Release);
                        return Err(io::Error::from_raw_os_error(-cqe.res));
                    }
                    let want = ops[pos + cqe.user_data as usize].2 as i32;
                    if cqe.res < want {
                        cq_head_ptr.store(cq_head, Release);
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short io_uring read"));
                    }
                }
                cq_head_ptr.store(cq_head, Release);
                if done < chunk {
                    return Err(io::Error::other("incomplete io_uring completion batch"));
                }
                pos += chunk;
            }
            Ok(())
        }
    }
}

/// Returns true if `path` resides on a local block filesystem where `O_DIRECT` avoids page-cache pollution.
pub fn is_local_direct_fs(path: &Path) -> bool {
    let Ok(canon) = path.canonicalize() else { return false };
    let Ok(mounts) = std::fs::read_to_string("/proc/self/mountinfo") else { return false };
    let best = mounts.lines()
        .filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l.split_once(" - ")?.1)))
        .filter(|(mp, _)| canon.starts_with(mp))
        .max_by_key(|(mp, _)| mp.len())
        .map(|(_, rest)| rest);
    let Some(rest) = best else { return false };
    let mut parts = rest.split(' ');
    let fstype = parts.next().unwrap_or("");
    let opts = parts.nth(1).unwrap_or("");
    match fstype {
        "ext4" | "xfs" | "f2fs" | "exfat" => true,
        "btrfs" => !opts.split(',').any(|o| o.starts_with("compress")),
        _ => false,
    }
}

/// Aligned 4 KiB bounce buffer for `O_DIRECT` transfers.
struct AlignedBounce {
    raw: Vec<u8>,
    start: usize,
    cap: usize,
}

impl AlignedBounce {
    fn new(min_cap: usize) -> Self {
        let cap = min_cap.max(ALIGN).next_multiple_of(ALIGN);
        let mut raw = vec![0u8; cap + ALIGN];
        let base = raw.as_mut_ptr() as usize;
        let aligned = (base + ALIGN - 1) & !(ALIGN - 1);
        Self { raw, start: aligned - base, cap }
    }

    fn slice_mut(&mut self, len: usize) -> &mut [u8] {
        if len > self.cap {
            *self = Self::new(len);
        }
        &mut self.raw[self.start..self.start + len]
    }
}

struct ReadJob {
    file_off: u64,
    row_bytes: usize,
    dst_ptr: usize,
}

enum PoolMsg {
    Read {
        file: Arc<File>,
        fallback: Arc<File>,
        direct: bool,
        off: u64,
        row_bytes: usize,
        dst_ptr: usize,
        done: mpsc::Sender<io::Result<()>>,
    },
    Stop,
}

/// Persistent parallel `O_DIRECT` `pread` pool (used when `io_uring_setup` returns `ENOSYS`/`EPERM` or per fallback).
struct DirectPreadPool {
    txs: Vec<mpsc::Sender<PoolMsg>>,
    handles: Vec<JoinHandle<()>>,
}

impl DirectPreadPool {
    fn new(n_threads: usize) -> Self {
        let mut txs = Vec::with_capacity(n_threads);
        let mut handles = Vec::with_capacity(n_threads);
        for i in 0..n_threads {
            let (tx, rx) = mpsc::channel::<PoolMsg>();
            let h = thread::Builder::new().name(format!("strata-odirect-{i}")).spawn(move || {
                let mut bounce = AlignedBounce::new(4 * ALIGN);
                while let Ok(msg) = rx.recv() {
                    let PoolMsg::Read { file, fallback, direct, off, row_bytes, dst_ptr, done } = msg else { break };
                    let res = read_one_row(&file, &fallback, direct, off, row_bytes, &mut bounce, unsafe {
                        std::slice::from_raw_parts_mut(dst_ptr as *mut u8, row_bytes)
                    });
                    let _ = done.send(res);
                }
            }).expect("spawn strata-odirect worker");
            txs.push(tx);
            handles.push(h);
        }
        Self { txs, handles }
    }

    fn read_batch(&self, file: &Arc<File>, fallback: &Arc<File>, direct: bool, jobs: &[ReadJob]) -> io::Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let (done_tx, done_rx) = mpsc::channel();
        for (idx, job) in jobs.iter().enumerate() {
            let worker = &self.txs[idx % self.txs.len()];
            let _ = worker.send(PoolMsg::Read {
                file: Arc::clone(file),
                fallback: Arc::clone(fallback),
                direct,
                off: job.file_off,
                row_bytes: job.row_bytes,
                dst_ptr: job.dst_ptr,
                done: done_tx.clone(),
            });
        }
        drop(done_tx);
        for res in done_rx {
            res?;
        }
        Ok(())
    }
}

impl Drop for DirectPreadPool {
    fn drop(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(PoolMsg::Stop);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn read_one_row(
    file: &File,
    fallback: &File,
    direct: bool,
    file_off: u64,
    row_bytes: usize,
    bounce: &mut AlignedBounce,
    out: &mut [u8],
) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let a_off = file_off & !((ALIGN - 1) as u64);
        let skip = (file_off - a_off) as usize;
        let a_len = (skip + row_bytes).next_multiple_of(ALIGN);
        if direct {
            let buf = bounce.slice_mut(a_len);
            if file.read_exact_at(buf, a_off).is_ok() {
                out.copy_from_slice(&buf[skip..skip + row_bytes]);
                return Ok(());
            }
        }
        fallback.read_exact_at(out, file_off)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, fallback, direct, file_off, row_bytes, bounce, out);
        Err(io::Error::new(io::ErrorKind::Unsupported, "O_DIRECT requires unix"))
    }
}

enum BatchBackend {
    #[cfg(target_os = "linux")]
    Uring { uring: Mutex<linux_uring::Uring>, bounce: Mutex<AlignedBounce> },
    PreadPool(DirectPreadPool),
}

/// Optional fail-soft NVMe APST keepalive issuing a periodic 4 KiB read every 100 ms.
struct SsdKeepalive {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SsdKeepalive {
    fn start(file: Arc<File>) -> Option<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::Builder::new().name("strata-ssd-keepalive".into()).spawn(move || {
            let mut bounce = AlignedBounce::new(ALIGN);
            #[cfg(unix)]
            use std::os::unix::fs::FileExt;
            while !stop_bg.load(Relaxed) {
                thread::sleep(Duration::from_millis(100));
                if stop_bg.load(Relaxed) { break; }
                #[cfg(unix)]
                {
                    let buf = bounce.slice_mut(ALIGN);
                    let _ = file.read_exact_at(buf, 0);
                }
            }
        }).ok()?;
        Some(Self { stop, handle: Some(handle) })
    }
}

impl Drop for SsdKeepalive {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// High-throughput random compressed-row reader (`O_DIRECT` + `io_uring` or persistent 8-thread `pread` pool).
pub struct DirectBatchReader {
    direct_file: Arc<File>,
    buffered_file: Arc<File>,
    is_direct: bool,
    table_off: u64,
    row_bytes: usize,
    backend: BatchBackend,
    _keepalive: Option<SsdKeepalive>,
}

impl DirectBatchReader {
    pub fn open(path: &Path, table_off: u64, row_bytes: usize, allow_auto_direct: bool) -> Option<Self> {
        Self::open_with_mode(path, table_off, row_bytes, false, allow_auto_direct)
    }

    pub fn open_with_mode(path: &Path, table_off: u64, row_bytes: usize, force_direct: bool, allow_auto_direct: bool) -> Option<Self> {
        if row_bytes == 0 {
            return None;
        }
        let env_direct = std::env::var("STRATA_DIRECT_ROWS").ok();
        let want_direct = force_direct || match env_direct.as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => allow_auto_direct && is_local_direct_fs(path),
        };
        if !want_direct && std::env::var("STRATA_PLE_POOL").as_deref() != Ok("1") && !allow_auto_direct {
            return None;
        }

        let buffered_file = Arc::new(File::open(path).ok()?);
        let (direct_file, is_direct) = if want_direct {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                match std::fs::OpenOptions::new().read(true).custom_flags(0o40000 /* O_DIRECT */).open(path) {
                    Ok(f) => (Arc::new(f), true),
                    Err(_) => (Arc::clone(&buffered_file), false),
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                (Arc::clone(&buffered_file), false)
            }
        } else {
            (Arc::clone(&buffered_file), false)
        };

        let backend = Self::init_backend();
        let want_keepalive = std::env::var("STRATA_SSD_KEEPALIVE").ok().is_some_and(|v| v != "0");
        let keepalive = if want_keepalive { SsdKeepalive::start(Arc::clone(&buffered_file)) } else { None };

        Some(Self {
            direct_file,
            buffered_file,
            is_direct,
            table_off,
            row_bytes,
            backend,
            _keepalive: keepalive,
        })
    }

    fn init_backend() -> BatchBackend {
        #[cfg(target_os = "linux")]
        if std::env::var("STRATA_IO_URING").as_deref() != Ok("0") {
            if let Ok(ring) = linux_uring::Uring::new(64) {
                return BatchBackend::Uring {
                    uring: Mutex::new(ring),
                    bounce: Mutex::new(AlignedBounce::new(64 * 2 * ALIGN)),
                };
            }
        }
        BatchBackend::PreadPool(DirectPreadPool::new(POOL_THREADS))
    }

    pub fn uses_io_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        { matches!(self.backend, BatchBackend::Uring { .. }) }
        #[cfg(not(target_os = "linux"))]
        { false }
    }

    pub fn is_direct(&self) -> bool { self.is_direct }

    pub fn row_bytes(&self) -> usize { self.row_bytes }

    /// Read compressed rows for `row_ids` into `out` (`row_ids.len() * self.row_bytes`).
    pub fn read_rows_raw(&self, row_ids: &[u64], out: &mut [u8]) -> io::Result<()> {
        if row_ids.is_empty() {
            return Ok(());
        }
        debug_assert_eq!(out.len(), row_ids.len() * self.row_bytes);

        #[cfg(target_os = "linux")]
        if let BatchBackend::Uring { uring, bounce } = &self.backend {
            if self.try_uring_batch(uring, bounce, row_ids, out).is_ok() {
                return Ok(());
            }
        }

        if let BatchBackend::PreadPool(pool) = &self.backend {
            let jobs: Vec<ReadJob> = row_ids.iter().enumerate().map(|(i, &r)| ReadJob {
                file_off: self.table_off + r * (self.row_bytes as u64),
                row_bytes: self.row_bytes,
                dst_ptr: unsafe { out.as_mut_ptr().add(i * self.row_bytes) } as usize,
            }).collect();
            return pool.read_batch(&self.direct_file, &self.buffered_file, self.is_direct, &jobs);
        }

        // Fallback if io_uring failed dynamically on an unsupported filesystem/offset (e.g. tmpfs): sequential/pooled pread.
        let mut local_bounce = AlignedBounce::new(4 * ALIGN);
        for (i, &r) in row_ids.iter().enumerate() {
            let dst = &mut out[i * self.row_bytes..(i + 1) * self.row_bytes];
            read_one_row(&self.direct_file, &self.buffered_file, self.is_direct,
                self.table_off + r * (self.row_bytes as u64), self.row_bytes, &mut local_bounce, dst)?;
        }
        Ok(())
    }

    /// Read `row_ids` using `cache` first, deduplicating unique misses into one batched direct read.
    pub fn read_rows_cached(&self, cache: Option<&PleRowCache>, row_ids: &[u64], out: &mut [u8]) -> io::Result<()> {
        if row_ids.is_empty() {
            return Ok(());
        }
        let rb = self.row_bytes;
        debug_assert_eq!(out.len(), row_ids.len() * rb);
        let Some(cache) = cache else {
            return self.read_rows_raw(row_ids, out);
        };
        let mut miss_positions: Vec<(u64, usize)> = Vec::new();
        for (i, &r) in row_ids.iter().enumerate() {
            let dst = &mut out[i * rb..(i + 1) * rb];
            if !cache.get_into(r, dst) {
                miss_positions.push((r, i));
            }
        }
        if miss_positions.is_empty() {
            return Ok(());
        }
        let mut uniq: Vec<u64> = miss_positions.iter().map(|&(r, _)| r).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut fetched = vec![0u8; uniq.len() * rb];
        self.read_rows_raw(&uniq, &mut fetched)?;
        for (u_idx, &r) in uniq.iter().enumerate() {
            cache.insert(r, &fetched[u_idx * rb..(u_idx + 1) * rb]);
        }
        for (r, out_idx) in miss_positions {
            let u_idx = uniq.binary_search(&r).expect("missed row in uniq");
            out[out_idx * rb..(out_idx + 1) * rb].copy_from_slice(&fetched[u_idx * rb..(u_idx + 1) * rb]);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn try_uring_batch(
        &self,
        uring: &Mutex<linux_uring::Uring>,
        bounce: &Mutex<AlignedBounce>,
        row_ids: &[u64],
        out: &mut [u8],
    ) -> io::Result<()> {
        use std::os::fd::AsRawFd;
        let per_slot = (self.row_bytes + ALIGN).next_multiple_of(ALIGN);
        let max_batch = 32usize;
        let mut ring = uring.lock().unwrap_or_else(|e| e.into_inner());
        let mut b = bounce.lock().unwrap_or_else(|e| e.into_inner());
        let fd = if self.is_direct { self.direct_file.as_raw_fd() } else { self.buffered_file.as_raw_fd() };

        for (chunk_idx, chunk_rows) in row_ids.chunks(max_batch).enumerate() {
            let total_buf = chunk_rows.len() * per_slot;
            let scratch = b.slice_mut(total_buf);
            let mut ops = Vec::with_capacity(chunk_rows.len());
            let mut skips = Vec::with_capacity(chunk_rows.len());
            for (i, &r) in chunk_rows.iter().enumerate() {
                let file_off = self.table_off + r * (self.row_bytes as u64);
                let a_off = file_off & !((ALIGN - 1) as u64);
                let skip = (file_off - a_off) as usize;
                let a_len = (skip + self.row_bytes).next_multiple_of(ALIGN);
                let slot_ptr = unsafe { scratch.as_mut_ptr().add(i * per_slot) };
                ops.push((a_off, slot_ptr, a_len as u32));
                skips.push((skip, i));
            }
            ring.submit_reads(fd, &ops)?;
            let row_base = chunk_idx * max_batch;
            for (skip, i) in skips {
                let dst = &mut out[(row_base + i) * self.row_bytes..(row_base + i + 1) * self.row_bytes];
                let src_start = i * per_slot + skip;
                dst.copy_from_slice(&scratch[src_start..src_start + self.row_bytes]);
            }
        }
        Ok(())
    }
}

struct Shard {
    cap: usize,
    row_bytes: usize,
    len: usize,
    hand: usize,
    tags: Vec<u64>,
    used: Vec<u8>,
    slab: Vec<u8>,
    index: HashMap<u64, usize>,
}

impl Shard {
    fn new(cap: usize, row_bytes: usize) -> Self {
        Self {
            cap,
            row_bytes,
            len: 0,
            hand: 0,
            tags: vec![u64::MAX; cap],
            used: vec![0; cap],
            slab: vec![0; cap * row_bytes],
            index: HashMap::with_capacity(cap),
        }
    }

    fn get_into(&mut self, row: u64, dst: &mut [u8]) -> bool {
        let Some(&slot) = self.index.get(&row) else { return false };
        self.used[slot] = 1;
        let off = slot * self.row_bytes;
        dst.copy_from_slice(&self.slab[off..off + self.row_bytes]);
        true
    }

    fn insert(&mut self, row: u64, src: &[u8]) {
        if self.cap == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&row) {
            self.used[slot] = 1;
            let off = slot * self.row_bytes;
            self.slab[off..off + self.row_bytes].copy_from_slice(src);
            return;
        }
        let slot = if self.len < self.cap {
            let s = self.len;
            self.len += 1;
            s
        } else {
            loop {
                let s = self.hand;
                self.hand = if s + 1 == self.cap { 0 } else { s + 1 };
                if self.used[s] == 0 {
                    let old = self.tags[s];
                    if old != u64::MAX {
                        self.index.remove(&old);
                    }
                    break s;
                }
                self.used[s] = 0;
            }
        };
        self.tags[slot] = row;
        self.used[slot] = 1;
        self.index.insert(row, slot);
        let off = slot * self.row_bytes;
        self.slab[off..off + self.row_bytes].copy_from_slice(src);
    }
}

/// 64-shard compressed-row CLOCK cache for `per_layer_token_embd.weight`.
pub struct PleRowCache {
    row_bytes: usize,
    shards: Vec<Mutex<Shard>>,
}

impl PleRowCache {
    pub fn new(budget_bytes: usize, row_bytes: usize) -> Option<Self> {
        if budget_bytes == 0 || row_bytes == 0 {
            return None;
        }
        let total_rows = (budget_bytes / row_bytes).max(CACHE_SHARDS);
        let per_shard = (total_rows / CACHE_SHARDS).max(1);
        let shards = (0..CACHE_SHARDS).map(|_| Mutex::new(Shard::new(per_shard, row_bytes))).collect();
        Some(Self { row_bytes, shards })
    }

    pub fn row_bytes(&self) -> usize { self.row_bytes }

    fn shard_of(row: u64) -> usize {
        let mut h = row;
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (h as usize) & (CACHE_SHARDS - 1)
    }

    pub fn get_into(&self, row: u64, dst: &mut [u8]) -> bool {
        self.shards[Self::shard_of(row)].lock().unwrap_or_else(|e| e.into_inner()).get_into(row, dst)
    }

    pub fn insert(&self, row: u64, src: &[u8]) {
        self.shards[Self::shard_of(row)].lock().unwrap_or_else(|e| e.into_inner()).insert(row, src);
    }
}

/// Async prefill row prefetcher warming [`PleRowCache`] behind GPU compute.
pub struct PlePrefetcher {
    tx: Option<mpsc::Sender<Vec<u64>>>,
    handle: Option<JoinHandle<()>>,
}

impl PlePrefetcher {
    pub fn start(reader: Arc<DirectBatchReader>, cache: Arc<PleRowCache>) -> Self {
        let (tx, rx) = mpsc::channel::<Vec<u64>>();
        let handle = thread::Builder::new().name("strata-ple-prefetch".into()).spawn(move || {
            let rb = cache.row_bytes();
            let mut probe = vec![0u8; rb];
            let mut scratch = Vec::new();
            while let Ok(rows) = rx.recv() {
                let mut miss: Vec<u64> = rows.into_iter().filter(|&r| !cache.get_into(r, &mut probe)).collect();
                if miss.is_empty() {
                    continue;
                }
                miss.sort_unstable();
                miss.dedup();
                scratch.resize(miss.len() * rb, 0);
                if reader.read_rows_raw(&miss, &mut scratch).is_ok() {
                    for (i, &r) in miss.iter().enumerate() {
                        cache.insert(r, &scratch[i * rb..(i + 1) * rb]);
                    }
                }
            }
        }).ok();
        Self { tx: handle.as_ref().map(|_| tx), handle }
    }

    pub fn send(&self, rows: Vec<u64>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(rows);
        }
    }
}

impl Drop for PlePrefetcher {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::FileExt;

    #[test]
    fn direct_batch_reader_and_ple_cache_match_file_bytes() {
        let dir = std::env::temp_dir().join(format!("strata-ple-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple.bin");

        let row_bytes = 96usize;
        let n_rows = 256usize;
        let table_off = 512u64;
        let mut raw = vec![0u8; table_off as usize + n_rows * row_bytes + 128];
        for r in 0..n_rows {
            for c in 0..row_bytes {
                raw[table_off as usize + r * row_bytes + c] = ((r * 37 + c * 13) & 0xFF) as u8;
            }
        }
        std::fs::write(&path, &raw).unwrap();

        let reader = DirectBatchReader::open(&path, table_off, row_bytes, true).expect("DirectBatchReader open");
        let cache = PleRowCache::new(CACHE_SHARDS * 8 * row_bytes, row_bytes).expect("PleRowCache create");

        let query = vec![3u64, 17, 17, 250, 0, 129, 3, 64];
        let mut got = vec![0u8; query.len() * row_bytes];
        reader.read_rows_cached(Some(&cache), &query, &mut got).unwrap();

        let f = File::open(&path).unwrap();
        let mut want = vec![0u8; row_bytes];
        for (i, &r) in query.iter().enumerate() {
            f.read_exact_at(&mut want, table_off + r * row_bytes as u64).unwrap();
            assert_eq!(&got[i * row_bytes..(i + 1) * row_bytes], &want[..], "mismatch row {r}");
        }

        // Verify cached rows hit on repeated read_rows_cached / get_into.
        for &r in &[3u64, 17, 250, 0, 129, 64] {
            let mut buf = vec![0u8; row_bytes];
            assert!(cache.get_into(r, &mut buf));
            f.read_exact_at(&mut want, table_off + r * row_bytes as u64).unwrap();
            assert_eq!(buf, want);
        }

        drop(reader);
        std::fs::remove_dir_all(&dir).ok();
    }
}
