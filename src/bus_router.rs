//! Measured PCIe DMA || CPU memory-bus makespan router for hybrid expert prefill and host share.
//!
//! Uses a frozen load-time `BusBaseline` `(B_dma_alone, B_dma_contended, B_joint)` and residual
//! CPU bus bandwidth law `1 / t_cpu_bus = 1 / t_joint - 1 / t_dma_eff` to pick the makespan-optimal
//! subset `C*` of smallest-row missed experts for the CPU, suppressing CPU offload when bus
//! contention slows GPU transfers more than CPU parallelism gains (`1/t_link_c + 1/effective_one <= 1/t_link_u`).

use crate::backend::Backend;
use std::time::Instant;

/// Frozen load-time measurements of isolated PCIe H2D vs concurrent H2D + CPU streaming.
#[derive(Clone, Copy, Debug)]
pub struct BusBaseline {
    /// Bytes per nanosecond for uncontended PCIe H2D copy.
    pub dma_bpns: f64,
    /// Bytes per nanosecond for PCIe H2D copy while CPU expert threads stream memory.
    pub dma_cont_bpns: f64,
    /// Joint (contended DMA + CPU streaming) bytes per nanosecond.
    pub joint_bpns: f64,
}

impl BusBaseline {
    /// Measure actual `DMA alone` and `DMA || CPU` on the active backend + thread pool using a ~2 MiB H2D copy.
    pub fn probe(gpu: &dyn Backend, cpu_threads: usize) -> Option<Self> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let len = 2usize << 20;
        let Ok(dev) = gpu.zeros::<u8>(len) else { return None };
        let host = vec![1u8; len];

        // Warmup
        let _ = gpu.htod(&host, &dev, 0);
        let _ = gpu.sync();

        let mut dma_times = [0.0f64; 3];
        for slot in &mut dma_times {
            let t0 = Instant::now();
            if gpu.htod(&host, &dev, 0).is_err() || gpu.sync().is_err() {
                return None;
            }
            *slot = t0.elapsed().as_nanos() as f64;
        }
        dma_times.sort_by(f64::total_cmp);
        let dma_ns = dma_times[1].max(1.0);
        let dma_bpns = (len as f64) / dma_ns;

        // Stream > LLC capacity (64 MiB) so CPU cores measure actual DDR4 bus contention alongside DMA.
        let cpu_len = 64usize << 20;
        let threads = cpu_threads.clamp(1, 8);
        let chunk = (cpu_len / threads) & !63;
        let mem = vec![1u8; cpu_len];

        let mut joint_times = [0.0f64; 3];
        let mut dma_cont_times = [0.0f64; 3];
        for i in 0..3 {
            let start_barrier = std::sync::Barrier::new(threads + 1);
            let stop = AtomicBool::new(false);
            let cpu_bytes = AtomicUsize::new(0);
            let mut dma_e = 0.0f64;
            std::thread::scope(|sc| {
                for slice_chunk in mem.chunks_exact(chunk).take(threads) {
                    let (b_ref, stop_ref, bytes_ref) = (&start_barrier, &stop, &cpu_bytes);
                    sc.spawn(move || {
                        let mut acc = 0u64;
                        let mut moved = 0usize;
                        b_ref.wait();
                        while !stop_ref.load(Relaxed) {
                            for block in slice_chunk.chunks_exact(4096) {
                                if stop_ref.load(Relaxed) { break; }
                                for c in block.chunks_exact(64) {
                                    acc = acc.wrapping_add(c[0] as u64);
                                }
                                moved += 4096;
                            }
                        }
                        bytes_ref.fetch_add(moved, Relaxed);
                        std::hint::black_box(acc);
                    });
                }
                start_barrier.wait();
                let t0 = Instant::now();
                let _ = gpu.htod(&host, &dev, 0);
                let _ = gpu.sync();
                dma_e = t0.elapsed().as_nanos() as f64;
                stop.store(true, Relaxed);
            });
            let dma_eff_e = dma_e.max(dma_ns);
            let dma_cont_bp = (len as f64) / dma_eff_e;
            let cpu_cont_bp = (cpu_bytes.load(Relaxed) as f64) / dma_eff_e;
            dma_cont_times[i] = dma_eff_e;
            joint_times[i] = dma_cont_bp + cpu_cont_bp;
        }
        dma_cont_times.sort_by(f64::total_cmp);
        joint_times.sort_by(f64::total_cmp);
        let dma_cont_bpns = ((len as f64) / dma_cont_times[1].max(1.0)).min(dma_bpns);
        let joint_bpns = joint_times[1].max(dma_cont_bpns);
        Some(Self { dma_bpns, dma_cont_bpns, joint_bpns })
    }

    /// Residual CPU bus time (nanoseconds) for moving `expert_bytes` beside DMA.
    pub fn cpu_bus_ns(&self, expert_bytes: f64) -> Option<f64> {
        let t_dma = expert_bytes / self.dma_bpns;
        let t_dma_c = expert_bytes / self.dma_cont_bpns;
        let t_joint = expert_bytes / self.joint_bpns;
        if t_joint >= t_dma || t_joint >= t_dma_c {
            return None;
        }
        Some((t_joint * t_dma_c) / (t_dma_c - t_joint))
    }

    /// Whether CPU concurrent execution on `expert_bytes` improves net system bandwidth over GPU-only link.
    pub fn aggregate_throughput_gain(&self, expert_bytes: f64, resident_ns: f64, cpu_one_ns: f64) -> bool {
        let Some(t_cpu_bus) = self.cpu_bus_ns(expert_bytes) else {
            return false;
        };
        let eff_one = cpu_one_ns.max(t_cpu_bus);
        let t_dma = expert_bytes / self.dma_bpns;
        let t_dma_c = expert_bytes / self.dma_cont_bpns;
        let t_link_u = t_dma + resident_ns;
        let t_link_c = (t_dma_c + resident_ns).max(t_link_u);
        (1.0 / t_link_c) + (1.0 / eff_one) > (1.0 / t_link_u)
    }
}

/// Adaptive OLS/EWMA prefill cost parameters used to pick `C*` missed experts on CPU.
#[derive(Clone, Debug)]
pub struct BusMakespanRouter {
    pub baseline: BusBaseline,
    pub expert_bytes: f64,
    pub cpu_handshake_ns: f64,
    pub cpu_one_ns: f64,
    pub cpu_per_row_ns: f64,
    pub gpu_per_row_ns: f64,
    pub resident_ns_base: f64,
    pub samples: usize,
}

impl BusMakespanRouter {
    pub fn new(baseline: BusBaseline, expert_bytes: f64) -> Self {
        let t_cpu_est = baseline.cpu_bus_ns(expert_bytes).unwrap_or(100_000.0);
        Self {
            baseline,
            expert_bytes,
            cpu_handshake_ns: 8_000.0,
            cpu_one_ns: t_cpu_est,
            cpu_per_row_ns: 12_000.0,
            gpu_per_row_ns: 4_000.0,
            resident_ns_base: 50_000.0,
            samples: 0,
        }
    }

    pub fn observe(&mut self, cpu_experts: usize, cpu_rows: usize, cpu_ns: f64, gpu_misses: usize, gpu_rows: usize, gpu_ns: f64) {
        let alpha = if self.samples < 4 { 0.4 } else { 0.2 };
        if cpu_experts > 0 && cpu_ns > 0.0 {
            let overhead_plus_one = (cpu_ns - self.cpu_handshake_ns).max(1_000.0);
            let est_one = (overhead_plus_one / cpu_experts as f64) * 0.5;
            let est_row = if cpu_rows > 0 { (overhead_plus_one * 0.5) / cpu_rows as f64 } else { self.cpu_per_row_ns };
            self.cpu_one_ns = (1.0 - alpha) * self.cpu_one_ns + alpha * est_one;
            self.cpu_per_row_ns = (1.0 - alpha) * self.cpu_per_row_ns + alpha * est_row;
        }
        if gpu_ns > 0.0 {
            let dma_link = (gpu_misses as f64) * (self.expert_bytes / if cpu_experts > 0 { self.baseline.dma_cont_bpns } else { self.baseline.dma_bpns });
            let compute_est = (gpu_ns - dma_link).max(10_000.0);
            if gpu_rows > 0 {
                let row_est = (compute_est * 0.7) / gpu_rows as f64;
                self.gpu_per_row_ns = (1.0 - alpha) * self.gpu_per_row_ns + alpha * row_est;
                self.resident_ns_base = (1.0 - alpha) * self.resident_ns_base + alpha * (compute_est * 0.3);
            }
        }
        self.samples += 1;
    }

    /// Sort `missed` ascending by row count and return the prefix assigned to CPU (`C*` minimizing `max(gpu_c, cpu_c)`).
    pub fn pick_cpu_experts(&self, missed: &mut Vec<usize>, off: &[usize], early_ids: &[usize], probe_if_empty: bool) -> Vec<usize> {
        let n = missed.len();
        if n == 0 {
            return Vec::new();
        }
        let Some(t_cpu_bus) = self.baseline.cpu_bus_ns(self.expert_bytes) else {
            if !probe_if_empty {
                missed.sort_unstable();
                return Vec::new();
            }
            let rows = |e: usize| off[e + 1] - off[e];
            missed.sort_unstable_by_key(|&e| (early_ids.binary_search(&e).is_ok(), rows(e), std::cmp::Reverse(e)));
            let mut cpu: Vec<_> = missed.drain(..1).collect();
            cpu.sort_unstable();
            missed.sort_unstable();
            return cpu;
        };
        let eff_one = self.cpu_one_ns.max(t_cpu_bus);
        if !self.baseline.aggregate_throughput_gain(self.expert_bytes, self.resident_ns_base, eff_one) && !probe_if_empty {
            missed.sort_unstable();
            return Vec::new();
        }

        let rows = |e: usize| off[e + 1] - off[e];
        missed.sort_unstable_by_key(|&e| (early_ids.binary_search(&e).is_ok(), rows(e), std::cmp::Reverse(e)));

        let t_dma_u = self.expert_bytes / self.baseline.dma_bpns;
        let t_dma_c = self.expert_bytes / self.baseline.dma_cont_bpns;
        let total_rows: usize = missed.iter().map(|&e| rows(e)).sum();

        let gpu_only_ns = self.resident_ns_base + (n as f64) * t_dma_u + (total_rows as f64) * self.gpu_per_row_ns;
        let mut best_c = 0usize;
        let mut best_makespan = gpu_only_ns;

        let mut cpu_rows = 0usize;
        for c in 1..=n {
            cpu_rows += rows(missed[c - 1]);
            let gpu_rows = total_rows - cpu_rows;
            let gpu_c = self.resident_ns_base + ((n - c) as f64) * t_dma_c + (gpu_rows as f64) * self.gpu_per_row_ns;
            let cpu_c = self.cpu_handshake_ns + (c as f64) * eff_one + (cpu_rows as f64) * self.cpu_per_row_ns;
            let mk = gpu_c.max(cpu_c);
            if mk < best_makespan {
                best_makespan = mk;
                best_c = c;
            }
        }
        if best_c == 0 && probe_if_empty {
            best_c = 1;
        }
        let mut cpu: Vec<_> = missed.drain(..best_c).collect();
        cpu.sort_unstable();
        missed.sort_unstable();
        cpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_cpu_when_bus_contention_kills_net_throughput() {
        let base = BusBaseline {
            dma_bpns: 10.0,
            dma_cont_bpns: 5.0,
            joint_bpns: 9.0, // joint (9) < uncontended DMA (10) -> contention destroys gain
        };
        assert!(!base.aggregate_throughput_gain(1_000_000.0, 50_000.0, 10_000.0));
        let router = BusMakespanRouter::new(base, 1_000_000.0);
        let mut missed = vec![0, 1, 2, 3];
        let off = [0, 4, 8, 12, 16];
        let picked = router.pick_cpu_experts(&mut missed, &off, &[], false);
        assert!(picked.is_empty());
        assert_eq!(missed.len(), 4);
        assert!(missed.windows(2).all(|w| w[0] < w[1]), "missed must stay sorted when suppressed: {missed:?}");

        let mut missed_probe = vec![0, 1, 2, 3];
        let off_probe = [0, 20, 22, 30, 40];
        let picked_probe = router.pick_cpu_experts(&mut missed_probe, &off_probe, &[], true);
        assert_eq!(picked_probe.len(), 1);
        assert!(missed_probe.windows(2).all(|w| w[0] < w[1]), "missed must stay sorted when probing: {missed_probe:?}");
    }

    #[test]
    fn picks_makespan_optimal_smallest_row_prefix() {
        // Simulated GTX 1650 + Tiger Lake DDR4: DMA=2.78 GB/s, DMA_c=2.48 GB/s, joint=24.40 GB/s
        let base = BusBaseline {
            dma_bpns: 2.78,
            dma_cont_bpns: 2.48,
            joint_bpns: 24.40,
        };
        let exp_bytes = 1_769_472.0;
        let mut router = BusMakespanRouter::new(base, exp_bytes);
        router.cpu_handshake_ns = 10_000.0;
        router.cpu_one_ns = 120_000.0;
        router.cpu_per_row_ns = 5_000.0;
        router.gpu_per_row_ns = 3_000.0;
        router.resident_ns_base = 50_000.0;

        assert!(base.aggregate_throughput_gain(exp_bytes, 50_000.0, 120_000.0));
        // Missed experts: 0 has 100 rows, 1 has 2 rows, 2 has 4 rows, 3 has 50 rows
        let off = [0, 100, 102, 106, 156];
        let mut missed = vec![0, 1, 2, 3];
        let picked = router.pick_cpu_experts(&mut missed, &off, &[], false);
        assert!(!picked.is_empty() && picked.len() < 4);
        assert!(picked.contains(&1) && picked.contains(&2), "smallest-row experts should go to CPU: {picked:?}");
        assert!(missed.contains(&0), "largest-row expert should stay on GPU");
    }
}
