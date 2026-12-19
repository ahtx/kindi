/* kcpu_npu.c - Kindi's optional RK3588 NPU backend for prompt reading (Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only).

   Nothing from Rockchip is bundled. At run time this file dlopen()s the user's own librknnrt.so (Rockchip's NPU
   runtime, shipped by board vendors) and calls its matmul API; the few structures it passes are declared below from
   that library's documented ABI (librknnrt 2.x, AArch64). Without the library npu_open() returns an error and
   Kindi stays on the CPU.

   One matrix (R rows x C columns of ternary weights in the q2 layout of kcpu.c, scales S [R/8][C/128][8]) becomes
   int8 weights resident in NPU memory: each row's group scales are folded into the codes, q = round(127 S_g / max S)
   x ternary, with the row factor max S / 127 kept in float. The input is quantised to int8 per token over the whole
   row (d = max|x| / 127, round to nearest even). The NPU's int32 sums are exact; Y = sum x d x row factor.
   Measured on an RK3588 (runtime 2.3.0): the combined core mask is rejected for matmul, so the rows are split in
   three parts (multiples of 32) on three contexts, one per core, run by three threads; K above ~3,072 runs 50x slower,
   so the columns are cut in chunks of at most 3,072 and the int32 partial sums added here. Contexts are shared by
   every matrix of the same (chunk K, part N) shape, with dynamic M; each matrix part owns its weight buffer. */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <dlfcn.h>
#include <sched.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

/* ---- the librknnrt ABI subset (sizes checked at open: 64 / 332 / 40 bytes) ---- */
typedef uint64_t rk_ctx;
typedef struct { int32_t M, K, N, type; int16_t B_layout, B_quant_type, AC_layout, AC_quant_type;
                 int32_t iommu_domain_id; int16_t group_size; int8_t reserved[34]; } rk_info;
typedef struct { char name[256]; uint32_t n_dims, dims[16], size; int32_t type; } rk_attr;
typedef struct { rk_attr A, B, C; } rk_io;
typedef struct { void* virt_addr; uint64_t phys_addr; int32_t fd, offset; uint32_t size, flags; void* priv_data; } rk_mem;
typedef struct { int32_t M, K, N; } rk_shape;
enum { RK_I8_I8_I32 = 2, RK_CORE0 = 1 };

static struct {
  int (*create_dyn)(rk_ctx*, rk_info*, int, rk_shape*, rk_io*);
  int (*set_shape)(rk_ctx, rk_shape*);
  int (*set_io)(rk_ctx, rk_mem*, rk_attr*);
  int (*set_core)(rk_ctx, int);
  int (*run)(rk_ctx);
  int (*destroy)(rk_ctx);
  int (*b_native)(void*, void*, int, int, rk_info*);
  rk_mem* (*mem)(rk_ctx, uint32_t);
  int (*mem_free)(rk_ctx, rk_mem*);
  int (*sync)(rk_ctx, rk_mem*, int);   /* rknn_mem_sync: the buffers are cacheable (the runtime's default) */
} rk;
enum { RK_TO_DEV = 1, RK_FROM_DEV = 2 };
static int sync_bad;
static void mem_sync(rk_ctx c, rk_mem* m, int mode){ if(rk.sync(c, m, mode) && !sync_bad++) fprintf(stderr, "kindi: rknn_mem_sync failed\n"); }
#define TO_DEV(ctx, m) mem_sync((ctx), (m), RK_TO_DEV)
#define FROM_DEV(ctx, m) mem_sync((ctx), (m), RK_FROM_DEV)

#define NPART 3
#define KMAX 3072
/* Intermediate sizes keep an uneven final prompt chunk from rounding
   all the way up to the next power of two. Largest buffers stay unchanged. */
static const int MSH[] = {32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512};
enum { NMSH = sizeof(MSH) / sizeof(MSH[0]) };
#define MMAX 512

typedef struct {                       /* one (chunk K, part N) shape: a context and buffers per core */
  int K, N;
  rk_ctx ctx[NPART];
  rk_io io[NPART][NMSH];
  rk_mem* c[NPART];
} Shape;
typedef struct { int K, c; rk_mem* a; } ABuf;          /* the int8 input of chunk c of width K, shared by all contexts */
static ABuf abufs[64]; static int nabufs;
typedef struct { int k0, K; Shape* sh[NPART]; rk_mem* b[NPART]; rk_mem* a; } Chunk;
typedef struct { int R, C, nchunk, n0[NPART + 1]; Chunk* ch; float* rs; } NMat;

static Shape* shapes; static int nshapes, cap_shapes;
static NMat* mats; static int cap_mats;
static long long npu_bytes;
static char npu_err[256];

static Shape* shape_for(int K, int N){
  for(int i = 0; i < nshapes; ++i) if(shapes[i].K == K && shapes[i].N == N) return shapes + i;
  if(nshapes == cap_shapes){ cap_shapes = cap_shapes ? 2 * cap_shapes : 16; shapes = realloc(shapes, sizeof(Shape) * cap_shapes); }
  Shape* s = shapes + nshapes;
  memset(s, 0, sizeof *s); s->K = K; s->N = N;
  rk_shape dyn[NMSH];
  for(int i = 0; i < NMSH; ++i){ dyn[i].M = MSH[i]; dyn[i].K = K; dyn[i].N = N; }
  for(int p = 0; p < NPART; ++p){
    rk_info info; memset(&info, 0, sizeof info);
    info.M = MMAX; info.K = K; info.N = N; info.type = RK_I8_I8_I32; info.B_layout = 1;
    if(rk.create_dyn(&s->ctx[p], &info, NMSH, dyn, s->io[p])){ snprintf(npu_err, sizeof npu_err, "matmul context %dx%d", K, N); return NULL; }
    rk.set_core(s->ctx[p], RK_CORE0 << p);
    s->c[p] = rk.mem(s->ctx[p], s->io[p][NMSH - 1].C.size);
    if(!s->c[p]){ snprintf(npu_err, sizeof npu_err, "NPU buffers %dx%d", K, N); return NULL; }
  }
  nshapes++;
  return s;
}

const char* npu_error(void){ return npu_err; }

/* 0: the runtime is loaded; -1: no librknnrt.so (or an unknown ABI) */
int npu_open(const char* path){
  if(rk.run) return 0;
  void* h = dlopen(path && *path ? path : "librknnrt.so", RTLD_NOW | RTLD_LOCAL);
  if(!h){ snprintf(npu_err, sizeof npu_err, "%s", dlerror()); return -1; }
#define SYM(f, n) if(!(*(void**)&rk.f = dlsym(h, n))){ snprintf(npu_err, sizeof npu_err, "librknnrt.so lacks %s", n); return -1; }
  SYM(create_dyn, "rknn_matmul_create_dynamic_shape") SYM(set_shape, "rknn_matmul_set_dynamic_shape")
  SYM(set_io, "rknn_matmul_set_io_mem") SYM(set_core, "rknn_matmul_set_core_mask") SYM(destroy, "rknn_matmul_destroy")
  SYM(b_native, "rknn_B_normal_layout_to_native_layout") SYM(mem, "rknn_create_mem") SYM(mem_free, "rknn_destroy_mem")
  SYM(run, "rknn_matmul_run") SYM(sync, "rknn_mem_sync")
#undef SYM
  if(sizeof(rk_info) != 64 || sizeof(rk_attr) != 332 || sizeof(rk_mem) != 40){ snprintf(npu_err, sizeof npu_err, "ABI size"); rk.run = 0; return -1; }
  struct rlimit rl;                     /* every weight buffer holds a dma-buf descriptor: lift the soft limit */
  if(!getrlimit(RLIMIT_NOFILE, &rl) && rl.rlim_cur < rl.rlim_max){ rl.rlim_cur = rl.rlim_max; setrlimit(RLIMIT_NOFILE, &rl); }
  return 0;
}

long long npu_resident(void){ return npu_bytes; }

/* the NPU memory one matrix needs (int8 weights; the scratch of shared shapes is not counted) */
long long npu_cost(int R, int C){ return (long long)R * C; }

/* Load matrix `id`: q2 codes W [R/8][C/128][256], scales S [R/8][C/128][8]. 0 on success. */
int npu_add(int id, const uint8_t* W, const float* S, int R, int C){
  if(!rk.run){ snprintf(npu_err, sizeof npu_err, "npu_open first"); return -1; }
  if((R % (32 * NPART)) && (R % 32)){ snprintf(npu_err, sizeof npu_err, "rows %d not a multiple of 32", R); return -2; }
  if(id >= cap_mats){ int n = id + 64; mats = realloc(mats, sizeof(NMat) * n); memset(mats + cap_mats, 0, sizeof(NMat) * (n - cap_mats)); cap_mats = n; }
  NMat* m = mats + id;
  const int G = C / 128;
  m->R = R; m->C = C;
  /* parts: R/32 blocks of 32 rows split as evenly as possible over the three cores */
  const int blocks = R / 32;
  for(int p = 0; p <= NPART; ++p) m->n0[p] = (int)((long long)blocks * p / NPART) * 32;
  m->nchunk = (C + KMAX - 1) / KMAX;
  m->ch = calloc(m->nchunk, sizeof(Chunk));
  m->rs = malloc(sizeof(float) * R);
  /* per-row fold: q[r][g] = round(127 S / max|S|), row factor max|S| / 127 */
  int8_t* q = malloc((size_t)R * G);
  for(int r = 0; r < R; ++r){
    const float* s = S + (size_t)(r / 8) * G * 8 + (r % 8);
    float mx = 0.0f;
    for(int g = 0; g < G; ++g) mx = fmaxf(mx, fabsf(s[(size_t)g * 8]));
    m->rs[r] = mx / 127.0f;
    for(int g = 0; g < G; ++g) q[(size_t)r * G + g] = (int8_t)(mx > 0.0f ? lrintf(127.0f * s[(size_t)g * 8] / mx) : 0);
  }
  for(int c = 0; c < m->nchunk; ++c){
    Chunk* ch = m->ch + c;
    ch->k0 = c * C / m->nchunk / 32 * 32; const int k1 = (c + 1) == m->nchunk ? C : (c + 1) * C / m->nchunk / 32 * 32;
    ch->K = k1 - ch->k0;
    for(int p = 0; p < NPART; ++p){
      const int N = m->n0[p + 1] - m->n0[p];
      Shape* sh = shape_for(ch->K, N);
      if(!sh) return -3;
      ch->sh[p] = sh;
      rk_mem* b = rk.mem(sh->ctx[p], sh->io[p][NMSH - 1].B.size);
      if(!b){ snprintf(npu_err, sizeof npu_err, "NPU weight buffer (%d x %d)", ch->K, N); return -4; }
      int8_t* Bn = malloc((size_t)ch->K * N);           /* normal layout B [K][N] = W^T of this chunk and part */
      #pragma omp parallel for schedule(static)
      for(int n = 0; n < N; ++n){
        const int r = m->n0[p] + n, rb = r / 8, h = (r % 8) / 4, i = r % 4;
        for(int kk = 0; kk < ch->K; ++kk){
          const int col = ch->k0 + kk, g = col / 128, k = (col % 128) / 16, s4 = (col % 16) / 4, j = col % 4;
          const uint8_t byte = W[(((size_t)rb * G + g) * 8 + k) * 32 + h * 16 + 4 * i + j];
          Bn[(size_t)kk * N + n] = (int8_t)(((int)((byte >> (2 * s4)) & 3) - 1) * q[(size_t)r * G + g]);
        }
      }
      rk_info info; memset(&info, 0, sizeof info);
      info.M = MMAX; info.K = ch->K; info.N = N; info.type = RK_I8_I8_I32; info.B_layout = 1;
      rk.b_native(Bn, b->virt_addr, ch->K, N, &info);
      TO_DEV(sh->ctx[p], b);
      free(Bn);
      ch->b[p] = b;
      if(!ch->a){
        for(int i = 0; i < nabufs; ++i) if(abufs[i].K == ch->K && abufs[i].c == c) ch->a = abufs[i].a;
        if(!ch->a && nabufs < 64){
          ch->a = abufs[nabufs].a = rk.mem(sh->ctx[p], sh->io[p][NMSH - 1].A.size);
          abufs[nabufs].K = ch->K; abufs[nabufs].c = c; nabufs++;
        }
        if(!ch->a){ snprintf(npu_err, sizeof npu_err, "NPU input buffer"); return -5; }
      }
      npu_bytes += (long long)ch->K * N;
    }
  }
  free(q);
  return 0;
}

/* ---- three workers, one per NPU core: each quantises a third of the tokens into every chunk's input buffer, waits
   for the others, runs its part of the rows through the chunks and scales its rows into Y ---- */
typedef struct { const NMat* m; const float* X; float* Y; int ldY, M, Mp, ish; int32_t* acc; float* d; int rc, kind; } Job;
static Job job;
static pthread_t thr[NPART];
static pthread_barrier_t bar_go, bar_done, bar_q;
static int started;

static double prof[5];                                  /* worker 0: quantise, wait, run, sum, scale (seconds) */
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
void npu_prof(double* out){ for(int i = 0; i < 5; ++i){ out[i] = prof[i]; prof[i] = 0; } }
static void part_run(int p){
  double t0 = now_s(), t1;
#define PT(i) do { if(!p){ t1 = now_s(); prof[i] += t1 - t0; t0 = t1; } } while(0)
  const NMat* m = job.m;
  const int C = m->C, M = job.M, Mp = job.Mp;
  for(int t = p; t < Mp; t += NPART){                   /* int8 per token over the whole row; padding rows zero */
    if(t >= M){ for(int c = 0; c < m->nchunk; ++c) memset((int8_t*)m->ch[c].a->virt_addr + (size_t)t * m->ch[c].K, 0, m->ch[c].K); continue; }
    const float* x = job.X + (size_t)t * C;
    float32x4_t va = vdupq_n_f32(0.0f);
    for(int k = 0; k < C; k += 4) va = vmaxq_f32(va, vabsq_f32(vld1q_f32(x + k)));
    const float a = vmaxvq_f32(va);
    const float id8 = a > 0.0f ? 127.0f / a : 0.0f;
    job.d[t] = a / 127.0f;
    for(int c = 0; c < m->nchunk; ++c){
      int8_t* q = (int8_t*)m->ch[c].a->virt_addr + (size_t)t * m->ch[c].K;
      const float* xc = x + m->ch[c].k0;
      for(int k = 0; k < m->ch[c].K; k += 16){           /* round to nearest even, as lrintf; |x id8| <= 127 */
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xc + k), id8)), i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xc + k + 4), id8));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xc + k + 8), id8)), i3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xc + k + 12), id8));
        const int16x8_t h0 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1)), h1 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
        vst1q_s8(q + k, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
      }
    }
  }
  PT(0);
  pthread_barrier_wait(&bar_q);
  if(p < m->nchunk) TO_DEV(m->ch[p].sh[0]->ctx[0], m->ch[p].a);   /* chunk inputs to the device (one thread each) */
  for(int c = NPART + p; c < m->nchunk; c += NPART) TO_DEV(m->ch[c].sh[0]->ctx[0], m->ch[c].a);
  pthread_barrier_wait(&bar_q);
  PT(1);
  const int N = m->n0[p + 1] - m->n0[p];
  int32_t* acc = job.acc + (size_t)m->n0[p] * MMAX;     /* this part's [Mp][N] block of the int32 sums */
  for(int c = 0; c < m->nchunk; ++c){
    const Chunk* ch = m->ch + c;
    Shape* sh = ch->sh[p];
    rk_io* io = &sh->io[p][job.ish];
    rk_shape s = {Mp, ch->K, N};
    int rc = rk.set_shape(sh->ctx[p], &s);
    rc |= rk.set_io(sh->ctx[p], ch->a, &io->A);
    rc |= rk.set_io(sh->ctx[p], ch->b[p], &io->B);
    rc |= rk.set_io(sh->ctx[p], sh->c[p], &io->C);
    rc |= rk.run(sh->ctx[p]);
    PT(2);
    if(rc){ job.rc = rc; return; }
    FROM_DEV(sh->ctx[p], sh->c[p]);
    const int32_t* cc = sh->c[p]->virt_addr;
    if(m->nchunk == 1) acc = (int32_t*)cc;
    else if(c == 0) memcpy(acc, cc, sizeof(int32_t) * (size_t)M * N);
    else for(size_t i = 0; i < (size_t)M * N; ++i) acc[i] += cc[i];
    PT(3);
  }
  const float* rs = m->rs + m->n0[p];
  for(int t = 0; t < M; ++t){
    float* y = job.Y + (size_t)t * job.ldY + m->n0[p];
    const float d = job.d[t];
    const int32_t* a = acc + (size_t)t * N;
    int n = 0;
    for(; n + 4 <= N; n += 4)
      vst1q_f32(y + n, vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(a + n)), d), vld1q_f32(rs + n)));
    for(; n < N; ++n) y[n] = (float)a[n] * d * rs[n];
  }
  PT(4);
#undef PT
}
static cpu_set_t wcpus; static int wcpus_set;
/* the CPUs the NPU workers may run on (Kindi passes the big cores); before the first npu_gemm */
void npu_set_cpus(int n, const int* cpus){
  CPU_ZERO(&wcpus);
  for(int i = 0; i < n; ++i) CPU_SET(cpus[i], &wcpus);
  wcpus_set = n > 0;
}
static void attn_run(int p);
static void* worker(void* arg){
  const int p = (int)(intptr_t)arg;
  if(wcpus_set) pthread_setaffinity_np(pthread_self(), sizeof wcpus, &wcpus);
  for(;;){
    pthread_barrier_wait(&bar_go);
    if(job.kind) attn_run(p); else part_run(p);
    pthread_barrier_wait(&bar_done);
  }
  return NULL;
}

static float* gd; static int32_t* gacc; static size_t gacc_n;
static void start_workers(void){
  if(started) return;
  pthread_barrier_init(&bar_go, NULL, NPART + 1); pthread_barrier_init(&bar_done, NULL, NPART + 1);
  pthread_barrier_init(&bar_q, NULL, NPART);
  for(int p = 0; p < NPART; ++p) pthread_create(thr + p, NULL, worker, (void*)(intptr_t)p);
  gd = malloc(sizeof(float) * MMAX);
  started = 1;
}

/* Y [M][ldY] = matrix id applied to X [M][C] (fp32). 0: done on the NPU; otherwise the caller uses the CPU. */
int npu_gemm(int id, const float* X, int M, float* Y, int ldY){
  if(!rk.run || id < 0 || id >= cap_mats || !mats[id].ch) return -1;
  const NMat* m = mats + id;
  start_workers();
  if(gacc_n < (size_t)MMAX * m->R){ free(gacc); gacc = malloc(sizeof(int32_t) * (size_t)MMAX * m->R); gacc_n = (size_t)MMAX * m->R; }
  for(int t0 = 0; t0 < M; t0 += MMAX){
    const int Mc = M - t0 < MMAX ? M - t0 : MMAX;
    int ish = 0;
    while(MSH[ish] < Mc) ++ish;
    job.m = m; job.X = X + (size_t)t0 * m->C; job.Y = Y + (size_t)t0 * ldY; job.ldY = ldY;
    job.M = Mc; job.Mp = MSH[ish]; job.ish = ish; job.acc = gacc; job.d = gd; job.rc = 0; job.kind = 0;
    pthread_barrier_wait(&bar_go);
    pthread_barrier_wait(&bar_done);
    if(job.rc) return job.rc;
  }
  return 0;
}

/* ------------------------------------------------------------------------------------------- attention
   A prompt chunk's attention for one layer on the NPU in fp16 (fp16 x fp16 -> fp32): per kv head, the G query heads of
   the chunk's M tokens are the rows (r = t G + g, at most 2,048) of S = Q K^T over position tiles of T = 1,024 (the
   fp16 product slows down 2-3x past about 1-2K in N or K), a causal softmax per row on the CPU (fp32, probabilities
   rounded to fp16), and O = P V summed over the tiles. K^T and V tiles stay in the NPU's native layout per (layer,
   kv head, tile); only the tiles the chunk writes into are converted again. npu_attn_reset() forgets them (a new
   prompt, a restored cache). One kv head per job, three cores. */
enum { RK_F16_F16_F32 = 1 };
#define AT 1024
#define AMG 2048
static const int AMS[] = {256, 512, 1024, 2048};
#define NAMS 4
typedef struct { rk_mem *bk, *bv; } ATile;
typedef struct { int ntiles, upto; ATile* t; } AHead;
static AHead* aheads; static int naheads;
static struct {
  int HD, ready, maxtiles;
  rk_ctx qk[NPART], pv[NPART];
  rk_io ioqk[NPART][NAMS], iopv[NPART][NAMS];
  rk_mem *aq[NPART], *co[NPART];
  rk_mem **cs[NPART], **ap[NPART];
} at;
static struct { int layer, NKV, HD, NH, M, pos0; const uint16_t *Kc, *Vc; const float* QR; float* ATT; } aj;
static pthread_mutex_t aj_lock = PTHREAD_MUTEX_INITIALIZER;
static double aprof[4];                                  /* worker 0: convert, QK, softmax, PV (seconds) */
void npu_attn_prof(double* out){ for(int i = 0; i < 4; ++i){ out[i] = aprof[i]; aprof[i] = 0; } }

void npu_attn_reset(void){ for(int i = 0; i < naheads; ++i) aheads[i].upto = 0; }

static int attn_setup(int HD, int ctx){
  if(at.ready) return at.HD == HD ? 0 : -1;
  at.HD = HD; at.maxtiles = (ctx + AT - 1) / AT;
  for(int p = 0; p < NPART; ++p){
    rk_shape sq[NAMS], sv[NAMS];
    for(int i = 0; i < NAMS; ++i){ sq[i].M = AMS[i]; sq[i].K = HD; sq[i].N = AT; sv[i].M = AMS[i]; sv[i].K = AT; sv[i].N = HD; }
    rk_info info; memset(&info, 0, sizeof info);
    info.M = AMG; info.K = HD; info.N = AT; info.type = RK_F16_F16_F32; info.B_layout = 1;
    if(rk.create_dyn(&at.qk[p], &info, NAMS, sq, at.ioqk[p])) return -2;
    info.K = AT; info.N = HD;
    if(rk.create_dyn(&at.pv[p], &info, NAMS, sv, at.iopv[p])) return -3;
    rk.set_core(at.qk[p], RK_CORE0 << p); rk.set_core(at.pv[p], RK_CORE0 << p);
    at.aq[p] = rk.mem(at.qk[p], at.ioqk[p][NAMS - 1].A.size);
    at.co[p] = rk.mem(at.pv[p], at.iopv[p][NAMS - 1].C.size);
    at.cs[p] = calloc(at.maxtiles, sizeof(rk_mem*)); at.ap[p] = calloc(at.maxtiles, sizeof(rk_mem*));
    for(int i = 0; i < at.maxtiles; ++i){
      at.cs[p][i] = rk.mem(at.qk[p], at.ioqk[p][NAMS - 1].C.size);
      at.ap[p][i] = rk.mem(at.pv[p], at.iopv[p][NAMS - 1].A.size);
      if(!at.cs[p][i] || !at.ap[p][i]) return -4;
    }
    if(!at.aq[p] || !at.co[p]) return -4;
  }
  at.ready = 1;
  return 0;
}

/* exp(x) for x <= 0 (softmax): 2^n e^r, n = round(x / ln 2), r in [-ln2/2, ln2/2] by a two-part ln 2, a degree-6
   Taylor polynomial (relative error about 2e-7); below -87 the result is 0 */
static inline float32x4_t exp_neg(float32x4_t x){
  x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static void attn_convert(int kv){
  const int HD = aj.HD, NKV = aj.NKV, n = aj.pos0 + aj.M;
  AHead* ah = aheads + (size_t)aj.layer * NKV + kv;
  if(!ah->t){ ah->ntiles = at.maxtiles; ah->t = calloc(ah->ntiles, sizeof(ATile)); }
  const int nt = (n + AT - 1) / AT;
  rk_info info; memset(&info, 0, sizeof info);
  info.M = AMG; info.type = RK_F16_F16_F32; info.B_layout = 1;
  uint16_t* nb = malloc(sizeof(uint16_t) * (size_t)AT * HD);
  for(int ti = ah->upto / AT; ti < nt; ++ti){        /* K^T and V tiles that are new or were partly filled */
    ATile* tl = ah->t + ti;
    if(!tl->bk){                                       /* rknn_create_mem is not thread-safe: one at a time */
      pthread_mutex_lock(&aj_lock);
      tl->bk = rk.mem(at.qk[0], at.ioqk[0][NAMS - 1].B.size); tl->bv = rk.mem(at.pv[0], at.iopv[0][NAMS - 1].B.size);
      pthread_mutex_unlock(&aj_lock);
    }
    const int j0 = ti * AT, jn = n - j0 < AT ? n - j0 : AT;
    memset(nb, 0, sizeof(uint16_t) * (size_t)AT * HD);
    for(int j = 0; j < jn; ++j){                       /* K^T normal [HD][AT] */
      const uint16_t* kr = aj.Kc + ((size_t)(j0 + j) * NKV + kv) * HD;
      for(int d = 0; d < HD; ++d) nb[(size_t)d * AT + j] = kr[d];
    }
    info.K = HD; info.N = AT;
    pthread_mutex_lock(&aj_lock);
    rk.b_native(nb, tl->bk->virt_addr, HD, AT, &info);
    pthread_mutex_unlock(&aj_lock);
    TO_DEV(at.qk[0], tl->bk);
    for(int j = 0; j < jn; ++j)                         /* V normal [AT][HD] */
      memcpy(nb + (size_t)j * HD, aj.Vc + ((size_t)(j0 + j) * NKV + kv) * HD, sizeof(uint16_t) * HD);
    if(jn < AT) memset(nb + (size_t)jn * HD, 0, sizeof(uint16_t) * (size_t)(AT - jn) * HD);
    info.K = AT; info.N = HD;
    pthread_mutex_lock(&aj_lock);
    rk.b_native(nb, tl->bv->virt_addr, AT, HD, &info);
    pthread_mutex_unlock(&aj_lock);
    TO_DEV(at.pv[0], tl->bv);
  }
  free(nb);
}

/* rows [r0, r1) of one kv head's query rows (r = t G + g) */
static void attn_head(int p, int kv, int r0, int r1){
  const int HD = aj.HD, NKV = aj.NKV, G = aj.NH / NKV, M = aj.M, pos0 = aj.pos0, n = pos0 + M;
  (void)M;
  double t0 = now_s(), t1;
#define AP(i) do { if(!p){ t1 = now_s(); aprof[i] += t1 - t0; t0 = t1; } } while(0)
  const int MR = r1 - r0;
  int ish = 0;
  while(AMS[ish] < MR) ++ish;
  const int MGp = AMS[ish];
  AHead* ah = aheads + (size_t)aj.layer * NKV + kv;
  const int nt = (n + AT - 1) / AT;
  __fp16* q = at.aq[p]->virt_addr;                      /* Q rows in fp16, zero padding */
  for(int r = r0; r < r1; ++r){
    const int t = r / G, g = r % G;
    const float* src = aj.QR + (size_t)t * aj.NH * HD + (size_t)(kv * G + g) * HD;
    __fp16* dst = q + (size_t)(r - r0) * HD;
    for(int d = 0; d < HD; d += 4) vst1_f16(dst + d, vcvt_f16_f32(vld1q_f32(src + d)));
  }
  if(MGp > MR) memset(q + (size_t)MR * HD, 0, sizeof(__fp16) * (size_t)(MGp - MR) * HD);
  TO_DEV(at.qk[p], at.aq[p]);
  AP(0);
  int rc = 0;
  for(int ti = 0; ti < nt; ++ti){
    rk_shape s = {MGp, HD, AT};
    rc |= rk.set_shape(at.qk[p], &s);
    rc |= rk.set_io(at.qk[p], at.aq[p], &at.ioqk[p][ish].A);
    rc |= rk.set_io(at.qk[p], ah->t[ti].bk, &at.ioqk[p][ish].B);
    rc |= rk.set_io(at.qk[p], at.cs[p][ti], &at.ioqk[p][ish].C);
    rc |= rk.run(at.qk[p]);
    FROM_DEV(at.qk[p], at.cs[p][ti]);
  }
  AP(1);
  const float sc = 1.0f / sqrtf((float)HD);          /* causal softmax per row over 0 .. pos0 + t */
  float* erow = malloc(sizeof(float) * (size_t)nt * AT);
  for(int rr = 0; rr < MGp; ++rr){
    const int lim = rr < MR ? pos0 + (r0 + rr) / G + 1 : 0;
    float32x4_t vm = vdupq_n_f32(-INFINITY);
    float mx = -INFINITY;
    for(int ti = 0; ti < nt && ti * AT < lim; ++ti){
      const float* srow = (const float*)at.cs[p][ti]->virt_addr + (size_t)rr * AT;
      const int e = lim - ti * AT < AT ? lim - ti * AT : AT;
      int j = 0;
      for(; j + 4 <= e; j += 4) vm = vmaxq_f32(vm, vld1q_f32(srow + j));
      for(; j < e; ++j) mx = fmaxf(mx, srow[j]);
    }
    mx = fmaxf(mx, vmaxvq_f32(vm));
    /* exponentials into a CPU row (never into the NPU's output buffer: a dirty cache line written back after the
       next product would overwrite the device's results) */
    float32x4_t vt = vdupq_n_f32(0.0f);
    float tot = 0.0f;
    const float32x4_t vmx = vdupq_n_f32(mx);
    for(int ti = 0; ti < nt && ti * AT < lim; ++ti){
      const float* srow = (const float*)at.cs[p][ti]->virt_addr + (size_t)rr * AT;
      float* er = erow + (size_t)ti * AT;
      const int e = lim - ti * AT < AT ? lim - ti * AT : AT;
      int j = 0;
      for(; j + 4 <= e; j += 4){ const float32x4_t v = exp_neg(vmulq_n_f32(vsubq_f32(vld1q_f32(srow + j), vmx), sc)); vst1q_f32(er + j, v); vt = vaddq_f32(vt, v); }
      for(; j < e; ++j){ const float v = expf((srow[j] - mx) * sc); er[j] = v; tot += v; }
    }
    tot += vaddvq_f32(vt);
    const float inv = lim ? 1.0f / tot : 0.0f;
    for(int ti = 0; ti < nt; ++ti){
      const float* srow = erow + (size_t)ti * AT;
      __fp16* prow = (__fp16*)at.ap[p][ti]->virt_addr + (size_t)rr * AT;
      const int e = lim - ti * AT <= 0 ? 0 : (lim - ti * AT < AT ? lim - ti * AT : AT);
      int j = 0;
      for(; j + 4 <= e; j += 4) vst1_f16(prow + j, vcvt_f16_f32(vmulq_n_f32(vld1q_f32(srow + j), inv)));
      for(; j < e; ++j) prow[j] = (__fp16)(srow[j] * inv);
      if(e < AT) memset(prow + e, 0, sizeof(__fp16) * (size_t)(AT - e));
    }
  }
  free(erow);
  for(int ti = 0; ti < nt; ++ti) TO_DEV(at.pv[p], at.ap[p][ti]);
  AP(2);
  float* o = calloc((size_t)MR * HD, sizeof(float));  /* O = sum over the tiles of P V */
  for(int ti = 0; ti < nt; ++ti){
    rk_shape s = {MGp, AT, HD};
    rc |= rk.set_shape(at.pv[p], &s);
    rc |= rk.set_io(at.pv[p], at.ap[p][ti], &at.iopv[p][ish].A);
    rc |= rk.set_io(at.pv[p], ah->t[ti].bv, &at.iopv[p][ish].B);
    rc |= rk.set_io(at.pv[p], at.co[p], &at.iopv[p][ish].C);
    rc |= rk.run(at.pv[p]);
    FROM_DEV(at.pv[p], at.co[p]);
    const float* c = at.co[p]->virt_addr;
    for(size_t i = 0; i < (size_t)MR * HD; ++i) o[i] += c[i];
  }
  for(int r = r0; r < r1; ++r){
    const int t = r / G, g = r % G;
    memcpy(aj.ATT + (size_t)t * aj.NH * HD + (size_t)(kv * G + g) * HD, o + (size_t)(r - r0) * HD, sizeof(float) * HD);
  }
  free(o);
  AP(3);
#undef AP
  if(rc) job.rc = rc;
}
/* two phases: the K/V tile conversions (one job per kv head), then the products and the softmax for halves of each kv
   head's query rows (2 NKV jobs over the three cores) */
#define ASPLIT 2
static void attn_run(int p){
  /* Keep each query range on the same NPU core across calls. On the RK3588
     dynamic assignment can change low bits of the fp16 attention products. */
  for(int kv = p; kv < aj.NKV; kv += NPART) attn_convert(kv);
  pthread_barrier_wait(&bar_q);
  const int MG = aj.M * (aj.NH / aj.NKV);
  for(int j = p; j < aj.NKV * ASPLIT; j += NPART){
    const int kv = j / ASPLIT, h = j % ASPLIT;
    const int r0 = (int)((long long)MG * h / ASPLIT), r1 = (int)((long long)MG * (h + 1) / ASPLIT);
    if(r1 > r0) attn_head(p, kv, r0, r1);
  }
}

/* One attention layer for M prompt tokens at pos0, their K/V already in the fp16 caches Kc/Vc [ctx][NKV][HD]. QR
   [M][NH*HD]: the rotated queries; ATT [M][NH*HD]: the softmax-weighted values (before the output gate). 0: done. */
int npu_attn(int layer, int nlayers, const uint16_t* Kc, const uint16_t* Vc, int NKV, int HD, int NH, int ctx,
             const float* QR, int M, int pos0, float* ATT){
  if(!rk.run || M * (NH / NKV) > AMG || HD % 32 || pos0 + M > ctx) return -1;
  if(attn_setup(HD, ctx)) return -2;
  if(!aheads){ naheads = nlayers * NKV; aheads = calloc(naheads, sizeof(AHead)); }
  for(int kv = 0; kv < NKV; ++kv){                     /* positions from pos0 on are being written now */
    AHead* ah = aheads + (size_t)layer * NKV + kv;
    if(ah->upto > pos0) ah->upto = pos0 / AT * AT;
  }
  start_workers();
  aj.layer = layer; aj.NKV = NKV; aj.HD = HD; aj.NH = NH; aj.M = M; aj.pos0 = pos0;
  aj.Kc = Kc; aj.Vc = Vc; aj.QR = QR; aj.ATT = ATT;
  job.kind = 1; job.rc = 0;
  pthread_barrier_wait(&bar_go);
  pthread_barrier_wait(&bar_done);
  job.kind = 0;
  if(job.rc) return job.rc;
  for(int kv = 0; kv < NKV; ++kv) aheads[(size_t)layer * NKV + kv].upto = (pos0 + M) / AT * AT;
  return 0;
}
