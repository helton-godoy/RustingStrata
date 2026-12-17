//! The CPU side of the expert pool in a decode token (see `pool`): the mailboxes and flags of `crate::cpu_worker`,
//! one per layer run whose experts are not all in VRAM, answered with `run_experts` as `plan`'s CPU experts are.
//! `ink_slots` raises a run's request flag when one of its experts missed, else its skip flag;
//! `ink_ffn_sum_mb` waits for the done flag only after a miss.
use super::*;
use crate::backend::{Backend, Buf};
use crate::cpu_worker::{DONE, IDS, Mailbox, REQ, SKIP, read_wc, wait_req_hot};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

/// A layer's routed experts in the mapped file, for the worker thread.
#[derive(Clone)]
pub(super) struct HostExperts { pub gate_up: Mat<'static>, pub down: Mat<'static>, pub gu_scale: Vec<f32> }

pub(super) struct InkWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes: run `il` at `dev + 4 * il * layout.stride`.
    pub dev: u64,
    pub layout: Mailbox,
    seq: u32,
    tx: Option<mpsc::Sender<u32>>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl InkWorker {
    /// `runs`: (mailbox index, layer) of every layer run with a mailbox, in the order a token runs them;
    /// `experts[ip]` the host experts of each such layer.
    pub fn new(be: &dyn Backend, cfg: &Inkling2Config, runs: Vec<(usize, usize)>, experts: Vec<Option<HostExperts>>) -> Result<Self> {
        let layout = Mailbox::new(cfg.n_used, cfg.n_embd);
        let len = layout.stride * runs.iter().map(|r| r.0 + 1).max().unwrap_or(1);
        let (mem, host) = be.host_mailbox(len)?;
        let (host, dev) = (host as usize, mem.addr());
        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn, cfg) = (stop.clone(), busy_ns.clone(), cfg.clone());
        let lay = Mailbox::new(cfg.n_used, cfg.n_embd);
        // Its own pool, as `CpuWorker`'s: the expert passes start on the spinning thread at once.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(rayon::current_num_threads())
            .thread_name(|i| format!("inkling-experts-{i}")).build()?;
        let thread = std::thread::Builder::new().name("inkling-cpu-experts".into()).spawn(move || pool.install(move || {
            let w = |i: usize| (host + 4 * i) as *mut u32;
            let (ne, nf, n, k_max) = (cfg.n_expert, cfg.n_ff_exp, lay.n, lay.k);
            let (beta, lb) = (cfg.situ_beta, cfg.situ_linear_beta);
            // Pre-allocated scratch reused across every layer run and token (zero heap allocations on hot path).
            let mut v_buf = vec![0u32; (3 * k_max).next_multiple_of(4)];
            let mut h_u32 = vec![0u32; n.next_multiple_of(4)];
            let mut h_f32 = vec![0f32; n];
            let mut xq_h: Vec<crate::cpu_moe::Q8K> = Vec::with_capacity(n.div_ceil(256));
            let mut act = vec![0f32; k_max * nf];
            let mut xq_act: Vec<Vec<crate::cpu_moe::Q8K>> = (0..k_max).map(|_| Vec::with_capacity(nf.div_ceil(256))).collect();
            let mut mix = vec![0f32; n];
            let mut list: Vec<(Mat<'static>, Mat<'static>, f32, f32)> = Vec::with_capacity(k_max);
            let cpu_ref = std::env::var_os("STRATA_CPU_REF").is_some();
            // Default ON (A/B proved -3.4 ms/tok on InkWorker without hurting TDP); STRATA_INK_WAIT_HOT=0 disables.
            let wait_hot = std::env::var("STRATA_INK_WAIT_HOT").map_or(true, |v| v != "0");
            // Strictly opt-in cold-miss cap (0 = off / 100% lossless default).
            let max_cpu_miss: usize = std::env::var("STRATA_INK_MAX_CPU_MISS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            while let Ok(seq) = rx.recv() {
                for &(il, ip) in &runs {
                    let at = |o: usize| w(il * lay.stride + o);
                    let r = if wait_hot {
                        match wait_req_hot(seq, || unsafe { at(REQ).read_volatile() }, || unsafe { at(SKIP).read_volatile() }, &st) {
                            Some(r) => r,
                            None => return,
                        }
                    } else {
                        let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
                        let mut r;
                        while { r = unsafe { at(REQ).read_volatile() }; r != seq } {
                            if st.load(Ordering::Relaxed) { return; }
                            if ahead(r) || ahead(unsafe { at(SKIP).read_volatile() }) { break; }
                            std::hint::spin_loop();
                        }
                        r
                    };
                    if r != seq { continue; }
                    fence(Ordering::SeqCst);
                    let t0 = std::time::Instant::now();
                    unsafe { read_wc(at(IDS), &mut v_buf) };
                    unsafe { read_wc(at(lay.h), &mut h_u32) };
                    for (dst, &bits) in h_f32.iter_mut().zip(&h_u32[..n]) {
                        *dst = f32::from_bits(bits);
                    }
                    let ex = experts[ip].as_ref().expect("a mailbox run of a layer without host experts");
                    // `--tail-skip` (upstream) + opt-in `STRATA_INK_MAX_CPU_MISS`; when all CPU experts are dropped,
                    // write zeros so `ink_ffn_sum_mb` adds 0 cleanly.
                    let keep = crate::cpu_worker::tail_select(&v_buf, k_max, k_max);
                    list.clear();
                    for j in 0..k_max {
                        if (v_buf[2 * k_max + j] as i32) < 0 && keep[j] {
                            let e = v_buf[j] as usize;
                            list.push((ex.gate_up.expert_host(e, ne), ex.down.expert_host(e, ne), f32::from_bits(v_buf[k_max + j]), ex.gu_scale[e]));
                        }
                    }
                    if max_cpu_miss > 0 && list.len() > max_cpu_miss {
                        list.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
                        list.truncate(max_cpu_miss);
                    }
                    let m_cnt = list.len();
                    if m_cnt == 0 {
                        mix.fill(0.0);
                        unsafe { std::ptr::copy_nonoverlapping(mix.as_ptr(), at(lay.y) as *mut f32, n) };
                    } else {
                        let fast = !cpu_ref && nf % 32 == 0
                            && list[0].0.gpu.is_none() && list[0].1.gpu.is_none()
                            && n % list[0].0.ty.block_elems() == 0 && nf % list[0].1.ty.block_elems() == 0;
                        if fast
                            && let (Some(gu_dot), Some(dn_dot)) = (crate::cpu_moe::int_dot(list[0].0.ty), crate::cpu_moe::int_dot(list[0].1.ty))
                        {
                            let gu_rb = list[0].0.ty.row_bytes(n as u64);
                            let dn_rb = list[0].1.ty.row_bytes(nf as u64);
                            // Quantize activation h ONCE for all missed experts.
                            crate::cpu_moe::quantize_q8k_into(&h_f32, &mut xq_h);
                            let xq_ref = &xq_h[..];
                            let list_ref = &list[..m_cnt];
                            // Pass 1: fused gate_up + situ in 32-row contiguous sequential bursts (optimal L2 stream prefetch).
                            act[..m_cnt * nf].par_chunks_mut(32).enumerate().for_each(|(c, out)| {
                                let base_idx = c * 32;
                                let ei = base_idx / nf;
                                let r0 = base_idx % nf;
                                let len = out.len();
                                let (gu, _, _, gs) = list_ref[ei];
                                let sc = gu.scale * gs;
                                let mut g_tmp = [0f32; 32];
                                let mut u_tmp = [0f32; 32];
                                for j in 0..len {
                                    let row = r0 + j;
                                    g_tmp[j] = gu_dot(&gu.data[row * gu_rb..(row + 1) * gu_rb], xq_ref) * sc;
                                }
                                for j in 0..len {
                                    let row = nf + r0 + j;
                                    u_tmp[j] = gu_dot(&gu.data[row * gu_rb..(row + 1) * gu_rb], xq_ref) * sc;
                                }
                                for j in 0..len {
                                    let (g, u) = (g_tmp[j], u_tmp[j]);
                                    let up = if lb > 0.0 { lb * tanh(u / lb) } else { u };
                                    out[j] = beta * tanh(g / beta) * sigmoid(g) * up;
                                }
                            });
                            // Quantize m_cnt small (1152-elem) hidden activations directly (~3 us total, avoiding 48 extra rayon barriers).
                            for ei in 0..m_cnt {
                                crate::cpu_moe::quantize_q8k_into(&act[ei * nf..(ei + 1) * nf], &mut xq_act[ei]);
                            }
                            let xq_acts = &xq_act[..m_cnt];
                            // Pass 2: fused down + weighted accumulation directly into `mix` (zero intermediate buffer).
                            mix.par_chunks_mut(32).enumerate().for_each(|(c, out)| {
                                let r0 = c * 32;
                                let len = out.len();
                                let mut acc = [0f32; 32];
                                for (ei, &(_, dn, wt, _)) in list_ref.iter().enumerate() {
                                    let xqa = &xq_acts[ei][..];
                                    let wsc = wt * dn.scale;
                                    for j in 0..len {
                                        let row = r0 + j;
                                        acc[j] += wsc * dn_dot(&dn.data[row * dn_rb..(row + 1) * dn_rb], xqa);
                                    }
                                }
                                out.copy_from_slice(&acc[..len]);
                            });
                            unsafe { std::ptr::copy_nonoverlapping(mix.as_ptr(), at(lay.y) as *mut f32, n) };
                        } else {
                            let y = run_experts(&list, &h_f32, &cfg);
                            unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y) as *mut f32, n) };
                        }
                    }
                    fence(Ordering::SeqCst);
                    unsafe { at(DONE).write_volatile(seq) };
                    fence(Ordering::SeqCst);
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }))?;
        Ok(InkWorker { _mem: mem, host, dev, layout, seq: 0, tx: Some(tx), stop, busy_ns, thread: Some(thread) })
    }

    /// Start a token: the sequence number the kernels must find in `step[1]`.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// Mailbox of run `il` on the device.
    pub fn mb(&self, il: usize) -> u64 { self.dev + (4 * il * self.layout.stride) as u64 }

    /// The routing of run `il` in the last token: (expert, slot or -1) for each of its k experts.
    pub fn routing(&self, il: usize) -> Vec<(usize, i32)> {
        let k = self.layout.k;
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(il * self.layout.stride + IDS), &mut v) };
        (0..k).map(|j| (v[j] as usize, v[2 * k + j] as i32)).collect()
    }

    /// Time the worker spent computing experts.
    pub fn busy(&self) -> std::time::Duration { std::time::Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

impl Drop for InkWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}
