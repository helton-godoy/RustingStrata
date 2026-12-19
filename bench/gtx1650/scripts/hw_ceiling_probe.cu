// Self-contained hardware ceiling microbenchmark for Qwen4-35B-A3B tuning
// Target: Core i5-11300H (AVX-512) + GTX 1650 Mobile (sm_75, 4GB) + NVMe (io_uring / O_DIRECT)
//
// Compile:
//   nvcc -O3 -arch=sm_75 -Xcompiler "-O3 -march=native -pthread" \
//       bench/gtx1650/scripts/hw_ceiling_probe.cu \
//       -o bench/gtx1650/scripts/hw_ceiling_probe

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <immintrin.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>
#include <algorithm>

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_NOHUGEPAGE
#define MADV_NOHUGEPAGE 15
#endif
#ifndef MADV_RANDOM
#define MADV_RANDOM 1
#endif

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

// ============================================================
// 1. CPU Memory Bandwidth Benchmark (AVX-512 & AVX2, pinned/unpinned, THP)
// ============================================================
struct CpuStreamArg {
    const uint8_t* buf;
    size_t start;
    size_t len;
    int cpu_id; // < 0 means unpinned
    int use_avx512;
    int iters;
    volatile uint64_t sink;
    double elapsed_sec;
};

__attribute__((target("avx512f")))
static uint64_t stream_read_avx512(const uint8_t* p, size_t n) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        a0 = _mm512_add_epi32(a0, _mm512_load_si512((const __m512i*)(p + i)));
        a1 = _mm512_add_epi32(a1, _mm512_load_si512((const __m512i*)(p + i + 64)));
        a2 = _mm512_add_epi32(a2, _mm512_load_si512((const __m512i*)(p + i + 128)));
        a3 = _mm512_add_epi32(a3, _mm512_load_si512((const __m512i*)(p + i + 192)));
    }
    a0 = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
    uint64_t tmp[8];
    _mm512_storeu_si512((__m512i*)tmp, a0);
    return tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3] ^ tmp[4] ^ tmp[5] ^ tmp[6] ^ tmp[7];
}

__attribute__((target("avx2")))
static uint64_t stream_read_avx2(const uint8_t* p, size_t n) {
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        a0 = _mm256_add_epi32(a0, _mm256_load_si256((const __m256i*)(p + i)));
        a1 = _mm256_add_epi32(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
        a2 = _mm256_add_epi32(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
        a3 = _mm256_add_epi32(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
    }
    a0 = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, a0);
    return tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3];
}

static pthread_barrier_t g_barrier;

static void* cpu_worker_fn(void* arg) {
    CpuStreamArg* a = (CpuStreamArg*)arg;
    if (a->cpu_id >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(a->cpu_id, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
    pthread_barrier_wait(&g_barrier);
    double t0 = now_sec();
    uint64_t s = 0;
    for (int it = 0; it < a->iters; ++it) {
        if (a->use_avx512) s ^= stream_read_avx512(a->buf + a->start, a->len);
        else               s ^= stream_read_avx2(a->buf + a->start, a->len);
    }
    pthread_barrier_wait(&g_barrier);
    a->elapsed_sec = now_sec() - t0;
    a->sink = s;
    return nullptr;
}

static double bench_cpu_bw(const uint8_t* buf, size_t total_bytes, int n_threads, int pin_phys, int use_avx512, int iters) {
    std::vector<pthread_t> tids(n_threads);
    std::vector<CpuStreamArg> args(n_threads);
    pthread_barrier_init(&g_barrier, nullptr, n_threads + 1);
    size_t chunk = (total_bytes / n_threads) & ~((size_t)255);
    for (int t = 0; t < n_threads; ++t) {
        args[t].buf = buf;
        args[t].start = t * chunk;
        args[t].len = chunk;
        args[t].cpu_id = pin_phys ? t : -1;
        args[t].use_avx512 = use_avx512;
        args[t].iters = iters;
        args[t].sink = 0;
        pthread_create(&tids[t], nullptr, cpu_worker_fn, &args[t]);
    }
    pthread_barrier_wait(&g_barrier);
    double t0 = now_sec();
    pthread_barrier_wait(&g_barrier);
    double dt = now_sec() - t0;
    for (int t = 0; t < n_threads; ++t) pthread_join(tids[t], nullptr);
    pthread_barrier_destroy(&g_barrier);
    double gb = (double)(chunk * n_threads) * iters / 1e9;
    return gb / dt;
}

// ============================================================
// 2. GPU Compute, Memory BW & Concurrent DMA || CPU (B_joint)
// ============================================================
__global__ void fp16_fma_kernel(half2* out, int n, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    half2 a = __float2half2_rn(1.0001f);
    half2 b = __float2half2_rn(0.9999f);
    half2 c = __float2half2_rn(0.0001f);
    for (int i = 0; i < iters; ++i) {
        a = __hfma2(a, b, c);
        b = __hfma2(b, a, c);
    }
    out[idx] = a;
}

__global__ void dp4a_kernel(int32_t* out, int n, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int a = 0x01020304 + (idx & 7);
    int b = 0x01010101;
    int acc = 0;
    for (int i = 0; i < iters; ++i) {
        acc = __dp4a(a, b, acc);
        a ^= 0x01010101;
    }
    out[idx] = acc;
}

struct JointDmaArg {
    uint8_t* h_dma;
    uint8_t* d_dma;
    size_t bytes;
    volatile int* stop;
    double dma_gbps;
};

static void* dma_loop_fn(void* p) {
    JointDmaArg* a = (JointDmaArg*)p;
    cudaStream_t st;
    check_cuda(cudaStreamCreate(&st), "stream");
    double t0 = now_sec();
    size_t iters = 0;
    while (!(*a->stop)) {
        check_cuda(cudaMemcpyAsync(a->d_dma, a->h_dma, a->bytes, cudaMemcpyHostToDevice, st), "h2d loop");
        check_cuda(cudaStreamSynchronize(st), "sync loop");
        iters++;
    }
    double dt = now_sec() - t0;
    a->dma_gbps = ((double)a->bytes * iters / 1e9) / dt;
    cudaStreamDestroy(st);
    return nullptr;
}

// ============================================================
// 3. NVMe 4KB 16-read burst probe (pread vs thread-pool vs io_uring vs mmap)
// ============================================================
static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(425, entries, p);
}
static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(426, fd, to_submit, min_complete, flags, NULL, 0);
}

struct PreadJob {
    int fd;
    uint64_t off;
    void* buf;
};
static void* pread_worker(void* arg) {
    PreadJob* j = (PreadJob*)arg;
    ssize_t r = pread(j->fd, j->buf, 4096, j->off);
    (void)r;
    return nullptr;
}

static void bench_nvme(const char* path) {
    const size_t FILE_SZ = 256ULL << 20;
    const size_t N_PAGES = FILE_SZ / 4096;
    printf("\n=== NVMe 16x 4KB Random Read Burst Probe (%s) ===\n", path);

    int fd_w = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd_w < 0) { perror("open write"); return; }
    std::vector<uint8_t> zeros(1 << 20, 0x5A);
    for (size_t i = 0; i < FILE_SZ / (1 << 20); ++i) {
        if (write(fd_w, zeros.data(), zeros.size()) < 0) { perror("write"); break; }
    }
    fsync(fd_w);
    close(fd_w);

    int fd_dir = open(path, O_RDONLY | O_DIRECT);
    int fd_buf = open(path, O_RDONLY);
    if (fd_dir < 0 || fd_buf < 0) {
        perror("open probe");
        unlink(path);
        return;
    }

    void* aligned_bufs = nullptr;
    if (posix_memalign(&aligned_bufs, 4096, 16 * 4096) != 0) abort();

    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_page = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (rng % N_PAGES) * 4096ULL;
    };

    const int BURSTS = 200;
    // (a) Sequential O_DIRECT pread
    std::vector<double> lat_seq, lat_thr, lat_uring, lat_mmap;
    for (int b = 0; b < BURSTS; ++b) {
        uint64_t offs[16];
        for (int k = 0; k < 16; ++k) offs[k] = next_page();
        double t0 = now_sec();
        for (int k = 0; k < 16; ++k) {
            ssize_t r = pread(fd_dir, (uint8_t*)aligned_bufs + k * 4096, 4096, offs[k]);
            (void)r;
        }
        lat_seq.push_back((now_sec() - t0) * 1e6);
    }

    // (b) 16-thread O_DIRECT pread
    for (int b = 0; b < BURSTS; ++b) {
        PreadJob jobs[16];
        pthread_t tids[16];
        for (int k = 0; k < 16; ++k) {
            jobs[k] = { fd_dir, next_page(), (uint8_t*)aligned_bufs + k * 4096 };
        }
        double t0 = now_sec();
        for (int k = 0; k < 16; ++k) pthread_create(&tids[k], nullptr, pread_worker, &jobs[k]);
        for (int k = 0; k < 16; ++k) pthread_join(tids[k], nullptr);
        lat_thr.push_back((now_sec() - t0) * 1e6);
    }

    // (c) Raw io_uring O_DIRECT 16-SQE single syscall
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int ring_fd = sys_io_uring_setup(32, &p);
    if (ring_fd >= 0) {
        size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        void* sq_ptr = mmap(0, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        void* cq_ptr = mmap(0, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        struct io_uring_sqe* sqes = (struct io_uring_sqe*)mmap(0, p.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        unsigned* sq_tail = (unsigned*)((uint8_t*)sq_ptr + p.sq_off.tail);
        unsigned* sq_mask = (unsigned*)((uint8_t*)sq_ptr + p.sq_off.ring_mask);
        unsigned* sq_arr  = (unsigned*)((uint8_t*)sq_ptr + p.sq_off.array);
        unsigned* cq_head = (unsigned*)((uint8_t*)cq_ptr + p.cq_off.head);
        unsigned* cq_tail = (unsigned*)((uint8_t*)cq_ptr + p.cq_off.tail);
        unsigned* cq_mask = (unsigned*)((uint8_t*)cq_ptr + p.cq_off.ring_mask);
        struct io_uring_cqe* cqes = (struct io_uring_cqe*)((uint8_t*)cq_ptr + p.cq_off.cqes);

        for (int b = 0; b < BURSTS; ++b) {
            uint64_t offs[16];
            for (int k = 0; k < 16; ++k) offs[k] = next_page();
            double t0 = now_sec();
            unsigned tail = *sq_tail;
            for (int k = 0; k < 16; ++k) {
                unsigned idx = tail & *sq_mask;
                memset(&sqes[idx], 0, sizeof(struct io_uring_sqe));
                sqes[idx].opcode = IORING_OP_READ;
                sqes[idx].fd = fd_dir;
                sqes[idx].off = offs[k];
                sqes[idx].addr = (uint64_t)((uint8_t*)aligned_bufs + k * 4096);
                sqes[idx].len = 4096;
                sq_arr[idx] = idx;
                tail++;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            int ret = sys_io_uring_enter(ring_fd, 16, 16, IORING_ENTER_GETEVENTS);
            if (ret < 0) { perror("io_uring_enter"); break; }
            unsigned head = *cq_head;
            while (head != __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE)) {
                (void)cqes[head & *cq_mask].res;
                head++;
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            lat_uring.push_back((now_sec() - t0) * 1e6);
        }
        munmap(sqes, p.sq_entries * sizeof(struct io_uring_sqe));
        munmap(cq_ptr, cq_sz);
        munmap(sq_ptr, sq_sz);
        close(ring_fd);
    } else {
        perror("io_uring_setup");
    }

    // (d) mmap MADV_RANDOM | MADV_NOHUGEPAGE (drop page cache first via DONTNEED)
    uint8_t* mp = (uint8_t*)mmap(nullptr, FILE_SZ, PROT_READ, MAP_SHARED, fd_buf, 0);
    if (mp != MAP_FAILED) {
        madvise(mp, FILE_SZ, MADV_RANDOM);
        madvise(mp, FILE_SZ, MADV_NOHUGEPAGE);
        madvise(mp, FILE_SZ, MADV_DONTNEED);
        volatile uint8_t acc = 0;
        for (int b = 0; b < BURSTS; ++b) {
            uint64_t offs[16];
            for (int k = 0; k < 16; ++k) offs[k] = next_page();
            double t0 = now_sec();
            for (int k = 0; k < 16; ++k) acc ^= mp[offs[k]];
            lat_mmap.push_back((now_sec() - t0) * 1e6);
        }
        (void)acc;
        munmap(mp, FILE_SZ);
    }

    auto report = [](const char* name, std::vector<double>& v) {
        if (v.empty()) { printf("  %-26s: N/A\n", name); return; }
        std::sort(v.begin(), v.end());
        double med = v[v.size() / 2];
        double p95 = v[(v.size() * 95) / 100];
        printf("  %-26s: median = %7.1f us/16-read burst (%7.0f IOPS), p95 = %7.1f us\n",
               name, med, 16.0 / (med * 1e-6), p95);
    };
    report("seq O_DIRECT pread", lat_seq);
    report("16-thr O_DIRECT pread", lat_thr);
    report("io_uring O_DIRECT (1 sys)", lat_uring);
    report("mmap MADV_RANDOM+NOHUGE", lat_mmap);

    free(aligned_bufs);
    close(fd_dir);
    close(fd_buf);
    unlink(path);
}

static void read_clocks(const char* tag) {
    long f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    auto rf = [](const char* p) -> long {
        FILE* f = fopen(p, "r");
        long v = 0;
        if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
        return v / 1000;
    };
    f0 = rf("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    f1 = rf("/sys/devices/system/cpu/cpu1/cpufreq/scaling_cur_freq");
    f2 = rf("/sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq");
    f3 = rf("/sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq");
    printf("  [%s] CPU0..3 MHz: %ld %ld %ld %ld | ", tag, f0, f1, f2, f3);
    fflush(stdout);
    int rc = system("nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader");
    (void)rc;
}

int main(int argc, char** argv) {
    const char* nvme_path = argc > 1 ? argv[1] : "/tmp/qwen4_nvme_probe.bin";
    printf("=== CPU RAM Streaming Bandwidth (256 MiB buffer) ===\n");
    const size_t RAM_SZ = 256ULL << 20;
    uint8_t* buf_nohuge = (uint8_t*)mmap(nullptr, RAM_SZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(buf_nohuge, RAM_SZ, MADV_NOHUGEPAGE);
    memset(buf_nohuge, 1, RAM_SZ);

    uint8_t* buf_huge = (uint8_t*)mmap(nullptr, RAM_SZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(buf_huge, RAM_SZ, MADV_HUGEPAGE);
    memset(buf_huge, 1, RAM_SZ);

    printf("  1 thr AVX-512 (pinned 0, nohuge) : %6.2f GB/s\n", bench_cpu_bw(buf_nohuge, RAM_SZ, 1, 1, 1, 6));
    printf("  2 thr AVX-512 (pinned 0..1, huge): %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 2, 1, 1, 8));
    printf("  3 thr AVX-512 (pinned 0..2, huge): %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 3, 1, 1, 10));
    printf("  4 thr AVX-512 (pinned 0..3, nohg): %6.2f GB/s\n", bench_cpu_bw(buf_nohuge, RAM_SZ, 4, 1, 1, 10));
    printf("  4 thr AVX-512 (pinned 0..3, huge): %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 4, 1, 1, 10));
    printf("  4 thr AVX2    (pinned 0..3, huge): %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 4, 1, 0, 10));
    printf("  4 thr AVX-512 (unpinned, huge)   : %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 4, 0, 1, 10));
    printf("  8 thr AVX-512 (unpinned, huge)   : %6.2f GB/s\n", bench_cpu_bw(buf_huge, RAM_SZ, 8, 0, 1, 10));

    printf("\n=== GTX 1650 Mobile CUDA Ceilings ===\n");
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "props");
    printf("  GPU: %s (cc %d.%d, %d SMs, %.2f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // GDDR6 D2D bandwidth (256 MiB)
    void *d_a = nullptr, *d_b = nullptr;
    check_cuda(cudaMalloc(&d_a, RAM_SZ), "d_a");
    check_cuda(cudaMalloc(&d_b, RAM_SZ), "d_b");
    check_cuda(cudaMemset(d_a, 1, RAM_SZ), "memset");
    check_cuda(cudaMemcpy(d_b, d_a, RAM_SZ, cudaMemcpyDeviceToDevice), "warmup");
    cudaDeviceSynchronize();
    double t0 = now_sec();
    for (int i = 0; i < 20; ++i) check_cuda(cudaMemcpy(d_b, d_a, RAM_SZ, cudaMemcpyDeviceToDevice), "d2d");
    cudaDeviceSynchronize();
    double dt = now_sec() - t0;
    printf("  GDDR6 D2D Copy BW (256 MiB x2)   : %6.2f GB/s\n", (2.0 * RAM_SZ * 20 / 1e9) / dt);

    // FP16 & DP4A compute
    const int N_ELEM = 1024 * 1024;
    const int ITERS = 4096;
    fp16_fma_kernel<<<N_ELEM / 256, 256>>>((half2*)d_a, N_ELEM, 16);
    cudaDeviceSynchronize();
    t0 = now_sec();
    fp16_fma_kernel<<<N_ELEM / 256, 256>>>((half2*)d_a, N_ELEM, ITERS);
    cudaDeviceSynchronize();
    dt = now_sec() - t0;
    double fp16_tflops = ((double)N_ELEM * ITERS * 8.0 / 1e12) / dt; // 2 half2 * 2 ops * 2 (FMA)
    printf("  GTX 1650 FP16 FMA peak           : %6.2f TFLOPS\n", fp16_tflops);

    dp4a_kernel<<<N_ELEM / 256, 256>>>((int32_t*)d_a, N_ELEM, 16);
    cudaDeviceSynchronize();
    t0 = now_sec();
    dp4a_kernel<<<N_ELEM / 256, 256>>>((int32_t*)d_a, N_ELEM, ITERS);
    cudaDeviceSynchronize();
    dt = now_sec() - t0;
    double dp4a_tops = ((double)N_ELEM * ITERS * 8.0 / 1e12) / dt;
    printf("  GTX 1650 INT8 DP4A peak          : %6.2f TOPS\n", dp4a_tops);

    // PCIe H2D & D2H (64 MiB pinned)
    const size_t PCIE_SZ = 64ULL << 20;
    uint8_t* h_pin = nullptr;
    check_cuda(cudaHostAlloc(&h_pin, PCIE_SZ, cudaHostAllocDefault), "hostalloc");
    memset(h_pin, 2, PCIE_SZ);
    check_cuda(cudaMemcpy(d_a, h_pin, PCIE_SZ, cudaMemcpyHostToDevice), "warm h2d");
    t0 = now_sec();
    for (int i = 0; i < 16; ++i) check_cuda(cudaMemcpy(d_a, h_pin, PCIE_SZ, cudaMemcpyHostToDevice), "h2d");
    cudaDeviceSynchronize();
    double b_pcie_h2d = ((double)PCIE_SZ * 16 / 1e9) / (now_sec() - t0);

    check_cuda(cudaMemcpy(h_pin, d_a, PCIE_SZ, cudaMemcpyDeviceToHost), "warm d2h");
    t0 = now_sec();
    for (int i = 0; i < 16; ++i) check_cuda(cudaMemcpy(h_pin, d_a, PCIE_SZ, cudaMemcpyDeviceToHost), "d2h");
    cudaDeviceSynchronize();
    double b_pcie_d2h = ((double)PCIE_SZ * 16 / 1e9) / (now_sec() - t0);
    printf("  PCIe Gen3 x4 H2D / D2H (pinned)  : %6.2f / %6.2f GB/s\n", b_pcie_h2d, b_pcie_d2h);

    // Concurrent DMA || CPU (B_joint & B_dma_contended)
    printf("\n=== Concurrent DMA || CPU Shared-Bus Contention ===\n");
    for (int cpu_thr : {3, 4}) {
        volatile int stop = 0;
        JointDmaArg jarg = { h_pin, (uint8_t*)d_a, PCIE_SZ, &stop, 0.0 };
        pthread_t dtid;
        pthread_create(&dtid, nullptr, dma_loop_fn, &jarg);
        usleep(100000);
        double b_cpu_c = bench_cpu_bw(buf_huge, RAM_SZ, cpu_thr, 1, 1, 12);
        stop = 1;
        pthread_join(dtid, nullptr);
        double b_dma_c = jarg.dma_gbps;
        double b_joint = b_cpu_c + b_dma_c;
        printf("  DMA || %d CPU pinned AVX-512: CPU=%.2f GB/s, DMA=%.2f GB/s, B_joint=%.2f GB/s (DMA slowdown=%.1f%%)\n",
               cpu_thr, b_cpu_c, b_dma_c, b_joint, 100.0 * (1.0 - b_dma_c / b_pcie_h2d));
    }

    // 30-second concurrent CPU+GPU thermal test
    printf("\n=== 20-second Combined CPU AVX-512 + GPU Thermal Check ===\n");
    read_clocks("t=0s");
    volatile int stop_therm = 0;
    JointDmaArg targ = { h_pin, (uint8_t*)d_a, PCIE_SZ, &stop_therm, 0.0 };
    pthread_t dtid_t;
    pthread_create(&dtid_t, nullptr, dma_loop_fn, &targ);
    double t_start = now_sec();
    bool logged10 = false;
    while (now_sec() - t_start < 20.0) {
        fp16_fma_kernel<<<N_ELEM / 256, 256>>>((half2*)d_a, N_ELEM, 1024);
        bench_cpu_bw(buf_huge, RAM_SZ, 4, 1, 1, 4);
        if (!logged10 && now_sec() - t_start >= 10.0) {
            read_clocks("t=10s");
            logged10 = true;
        }
    }
    read_clocks("t=20s");
    stop_therm = 1;
    pthread_join(dtid_t, nullptr);

    bench_nvme(nvme_path);

    cudaFreeHost(h_pin);
    cudaFree(d_a);
    cudaFree(d_b);
    munmap(buf_nohuge, RAM_SZ);
    munmap(buf_huge, RAM_SZ);
    return 0;
}
