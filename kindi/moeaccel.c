/* moeaccel.c - Kindi's shared MoE acceleration policies (F9); see moeaccel.h. Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only. Plain C, no CUDA: the engines do the copies and the maths. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE                   /* cpu_set_t, pthread_setaffinity_np (ma_xc's helper) */
#endif
#include "moeaccel.h"
#include <stdlib.h>
#include <string.h>

struct ma_cache {
    int nl, ne, nslot, window, swap;
    float decay;
    float* score;                 /* [nl * ne] aged use count */
    int* slot_of;                 /* [nl * ne] admitted slot, or -1 */
    unsigned char* state;         /* [nl * ne] 0 none, 1 cached (admitted), 2 copying, 3 excluded */
    int* owner;                   /* [nslot] key, or -1; a copying slot keeps its new key */
    unsigned char* ready;         /* [nslot] admitted */
    int ticks;
    int nlive;                    /* slots [0, nlive) have memory (0: all) */
    long long picks, hits, swaps, admits, windows;
    /* 1.3 xcache: KINDI_MA_POLICY lfu (0, the aged counts) or lru (1: the last round a key was asked for; the
       candidates are the keys asked for since the last round); KINDI_MA_MARGIN m >= 0: a swap only when the
       candidate's score is above the victim's * (1 + m) + m (hysteresis: near-equal swaps cost a copy for no hits) */
    int policy;
    float margin;
    int round;
    int* lastr;                   /* [nl * ne] the round a key was last asked for (lru), 0 never */
    int vscan;                    /* KINDI_MA_VICTIM_SCAN=1: the 1.2 victim scan per candidate (the reference) */
};

static int envi(const char* n, int d) { const char* s = getenv(n); return s && s[0] ? atoi(s) : d; }
static float envf(const char* n, float d) { const char* s = getenv(n); return s && s[0] ? (float)atof(s) : d; }

ma_cache* ma_cache_new(int nl, int ne, int nslot, int window, int swap, float decay) {
    ma_cache* c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->nl = nl; c->ne = ne; c->nslot = nslot;
    c->window = envi("KINDI_MA_WINDOW", window);
    c->swap = envi("KINDI_MA_SWAP", swap);
    c->decay = envf("KINDI_MA_DECAY", decay);
    if (c->window < 1) c->window = 1;
    if (c->swap < 0) c->swap = 0;
    const char* pol = getenv("KINDI_MA_POLICY");
    c->policy = pol && !strcmp(pol, "lru") ? 1 : 0;
    c->margin = envf("KINDI_MA_MARGIN", 0.f);
    if (c->margin < 0.f) c->margin = 0.f;
    c->round = 1;
    c->vscan = envi("KINDI_MA_VICTIM_SCAN", 0);
    const size_t k = (size_t)nl * ne;
    c->score = calloc(k, sizeof(float));
    c->slot_of = malloc(k * sizeof(int));
    c->state = calloc(k, 1);
    c->owner = malloc((size_t)(nslot > 0 ? nslot : 1) * sizeof(int));
    c->ready = calloc((size_t)(nslot > 0 ? nslot : 1), 1);
    c->lastr = calloc(k, sizeof(int));
    if (!c->score || !c->slot_of || !c->state || !c->owner || !c->ready || !c->lastr) { ma_cache_free(c); return NULL; }
    for (size_t i = 0; i < k; i++) c->slot_of[i] = -1;
    for (int s = 0; s < nslot; s++) c->owner[s] = -1;
    return c;
}
void ma_cache_free(ma_cache* c) {
    if (!c) return;
    free(c->score); free(c->slot_of); free(c->state); free(c->owner); free(c->ready); free(c->lastr); free(c);
}
void ma_cache_exclude(ma_cache* c, int l, int e) {
    if (l < 0 || l >= c->nl || e < 0 || e >= c->ne) return;
    const int k = l * c->ne + e;
    if (c->state[k] == 0) c->state[k] = 3;
}
void ma_cache_exclude_layer(ma_cache* c, int l) {
    for (int e = 0; e < c->ne; e++) ma_cache_exclude(c, l, e);
}
int ma_cache_seed_at(ma_cache* c, int slot, int layer, int expert) {
    if (slot < 0 || slot >= c->nslot || c->owner[slot] >= 0 ||
        layer < 0 || layer >= c->nl || expert < 0 || expert >= c->ne) return 0;
    const int key = layer * c->ne + expert;
    if (c->state[key]) return 0;
    c->owner[slot] = key;
    c->ready[slot] = 1;
    c->slot_of[key] = slot;
    c->state[key] = 1;
    return 1;
}

int ma_cache_seed(ma_cache* c, const int* layer, const int* expert, int n) {
    int s = 0;
    for (int i = 0; i < n && s < c->nslot; i++) {
        while (s < c->nslot && c->owner[s] >= 0) s++;
        if (s == c->nslot) break;
        s += ma_cache_seed_at(c, s, layer[i], expert[i]);
    }
    int filled = 0;
    for (int i = 0; i < c->nslot; i++) filled += c->owner[i] >= 0;
    return filled;
}
int ma_cache_slot(const ma_cache* c, int l, int e) {
    if (l < 0 || l >= c->nl || e < 0 || e >= c->ne) return -1;
    return c->slot_of[l * c->ne + e];
}
int ma_cache_owner(const ma_cache* c, int s) {
    return s >= 0 && s < c->nslot && c->ready[s] ? c->owner[s] : -1;
}
void ma_cache_note(ma_cache* c, int l, const int* ids, int n) {
    if (l < 0 || l >= c->nl) return;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= c->ne) continue;
        const int k = l * c->ne + ids[i];
        c->picks++;
        c->hits += c->slot_of[k] >= 0;
        c->score[k] += 1.f;
        c->lastr[k] = c->round;
    }
}
/* the swaps a round may start (the auto budget changes it between rounds; 0: no swaps) */
void ma_cache_set_swap(ma_cache* c, int swap) { c->swap = swap < 0 ? 0 : swap; }
int ma_cache_get_swap(const ma_cache* c) { return c->swap; }
/* the key's rank value for the policy: the aged count (lfu) or the last round asked for (lru; ties by the count) */
static inline float ma_key(const ma_cache* c, int k) {
    return c->policy ? (float)c->lastr[k] + c->score[k] * 1e-6f : c->score[k];
}
static inline int ma_beats(const ma_cache* c, int cand, int victim) {
    const float a = ma_key(c, cand), b = ma_key(c, victim);
    if (c->policy) return a > b;
    return a > b * (1.f + c->margin) + c->margin;
}
int ma_cache_tick(ma_cache* c, ma_swap* out, int max) {
    c->windows++;
    if (++c->ticks < c->window) return 0;
    c->ticks = 0;
    const int r0 = c->round++;           /* lru: this round's candidates are the keys asked for in round r0 */
    const int nk = c->nl * c->ne;
    /* aged; a score that has decayed below 1e-20 is 0 (left alone it goes subnormal, and subnormal multiplies run
       about 100x slower on x86: 7 classes x 24,576 keys took 2.9 ms a step on a rented RTX 3080 test machine) */
    for (int k = 0; k < nk; k++) {
        const float v = c->score[k] * c->decay;
        c->score[k] = v < 1e-20f ? 0.f : v;
    }
    int want = c->swap < max ? c->swap : max, n = 0;
    if (want <= 0 || c->nslot <= 0) return 0;
    /* the want most-asked keys that are not on the card (selection by repeated maximum: want is small) */
    /* the same choice as a scan for the lowest candidate at every key, with that lowest kept until it is replaced
       (keys below it are the common case once the list is full: one compare each) */
    int* cand = malloc(sizeof(int) * want);
    int nc = 0, lo = 0;
    for (int k = 0; k < nk; k++) {
        if (c->state[k] != 0 || c->score[k] <= 0.f) continue;
        if (c->policy && c->lastr[k] < r0) continue;
        if (nc < want) {
            cand[nc++] = k;
            if (nc == want) {
                lo = 0;
                for (int j = 1; j < nc; j++) if (ma_key(c, cand[j]) < ma_key(c, cand[lo])) lo = j;
            }
        } else if (ma_key(c, k) > ma_key(c, cand[lo])) {
            cand[lo] = k;
            lo = 0;
            for (int j = 1; j < nc; j++) if (ma_key(c, cand[j]) < ma_key(c, cand[lo])) lo = j;
        }
    }
    /* most asked first */
    for (int i = 1; i < nc; i++)
        for (int j = i; j > 0 && ma_key(c, cand[j]) > ma_key(c, cand[j - 1]); j--) { int t = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = t; }
    /* victims: the admitted slots with the lowest scores (copying slots are never victims): the empty slots first in
       slot order, then the admitted ones by (score, slot). The keys do not change within a round, so the list is made
       once (1.3: the scan per candidate, 64 x 2,381 slots a round, was most of the round's 0.6 ms) */
    const int live = c->nlive > 0 && c->nlive < c->nslot ? c->nlive : c->nslot;
    int* vic = malloc(sizeof(int) * (nc > 0 ? nc : 1));
    int nv = 0;
    if (c->vscan) {                                 /* the 1.2 scan: the lowest unused slot again for each candidate */
        unsigned char* used = calloc((size_t)c->nslot, 1);
        for (int i = 0; i < nc; i++) {
            int v = -1;
            for (int s = 0; s < live; s++) {
                if (used[s]) continue;
                if (c->owner[s] < 0) { v = s; break; }
                if (!c->ready[s]) continue;
                if (v < 0 || ma_key(c, c->owner[s]) < ma_key(c, c->owner[v])) v = s;
            }
            if (v < 0) break;
            used[v] = 1;
            vic[nv++] = v;
        }
        free(used);
    } else {
        for (int s = 0; s < live && nv < nc; s++) if (c->owner[s] < 0) vic[nv++] = s;
    }
    if (nv < nc && !c->vscan) {
        const int k = nc - nv;                      /* the k lowest (score, slot) of the admitted slots, kept sorted */
        int* low = vic + nv;
        int nl = 0;
        for (int s = 0; s < live; s++) {
            if (c->owner[s] < 0 || !c->ready[s]) continue;
            const float ks = ma_key(c, c->owner[s]);
            if (nl == k && !(ks < ma_key(c, c->owner[low[nl - 1]]))) continue;
            int j = nl < k ? nl++ : nl - 1;
            while (j > 0 && ks < ma_key(c, c->owner[low[j - 1]])) { low[j] = low[j - 1]; j--; }
            low[j] = s;
        }
        nv += nl;
    }
    for (int i = 0; i < nc; i++) {
        if (i >= nv) break;
        const int v = vic[i];
        if (c->owner[v] >= 0 && !ma_beats(c, cand[i], c->owner[v])) break;
        if (c->owner[v] >= 0) {                                    /* evict at once */
            const int old = c->owner[v];
            c->slot_of[old] = -1;
            if (c->state[old] == 1) c->state[old] = 0;
        }
        c->owner[v] = cand[i]; c->ready[v] = 0; c->state[cand[i]] = 2;
        out[n].slot = v; out[n].layer = cand[i] / c->ne; out[n].expert = cand[i] % c->ne;
        n++;
    }
    free(vic); free(cand);
    c->swaps += n;
    return n;
}
/* slots [0, n) have card memory (the elastic tail is partly or not mapped): the policy picks targets only there */
void ma_cache_set_live(ma_cache* c, int n) { c->nlive = n; }
void ma_cache_admit(ma_cache* c, int s) {
    if (s < 0 || s >= c->nslot || c->ready[s] || c->owner[s] < 0) return;
    const int k = c->owner[s];
    c->ready[s] = 1; c->slot_of[k] = s; c->state[k] = 1;
    c->admits++;
}
void ma_cache_cancel(ma_cache* c, int s) {
    if (s < 0 || s >= c->nslot || c->ready[s] || c->owner[s] < 0) return;
    const int k = c->owner[s];
    if (c->state[k] == 2) c->state[k] = 0;
    c->owner[s] = -1; c->ready[s] = 1;
    c->swaps--;
}
void ma_cache_stats(const ma_cache* c, long long* out) {
    out[0] = c->picks; out[1] = c->hits; out[2] = c->swaps; out[3] = c->admits; out[4] = c->windows;
}

struct ma_off { float share, maxshare; long long feeds; };
ma_off* ma_off_new(float share0, float maxshare) {
    ma_off* o = calloc(1, sizeof *o);
    if (!o) return NULL;
    o->share = envf("KINDI_MA_OFF_SHARE", share0);
    o->maxshare = maxshare;
    if (o->share < 0.f) o->share = 0.f;
    if (o->share > o->maxshare) o->share = o->maxshare;
    return o;
}
void ma_off_free(ma_off* o) { free(o); }
int ma_off_count(ma_off* o, int n) {
    int k = (int)(o->share * n + 0.5f);
    return k < 0 ? 0 : k > n ? n : k;
}
void ma_off_feed(ma_off* o, double cpu_ms, int n_cpu, double copy_ms, int n_copy) {
    if (n_cpu <= 0 || n_copy <= 0 || cpu_ms <= 0 || copy_ms <= 0) return;
    const double tc = cpu_ms / n_cpu, tg = copy_ms / n_copy;
    const double f = tc / (tc + tg);                /* (1 - f) n tc = f n tg: both sides finish together */
    o->share += 0.2f * ((float)f - o->share);
    if (o->share < 0.f) o->share = 0.f;
    if (o->share > o->maxshare) o->share = o->maxshare;
    o->feeds++;
}
float ma_off_share(const ma_off* o) { return o->share; }

/* ---------------------------------------------------------------- the mailbox (see moeaccel.h, moeaccel.cuh) */
#include <stdatomic.h>
#include <time.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MA_PAUSE() _mm_pause()
#else
#define MA_PAUSE() ((void)0)
#endif

static long ma_al(long v) { return (v + 63) / 64 * 64; }
void ma_box_layout(int tmax, int nsel, long kin_bytes, long row_bytes, int per_pair, long* off) {
    off[0] = 256;
    off[1] = off[0] + ma_al((long)tmax * nsel * 4);
    off[2] = off[1] + ma_al((long)tmax * kin_bytes);
    off[3] = off[2] + ma_al((long)tmax * (per_pair ? nsel : 1) * row_bytes);
}
static double ma_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
/* the last pass's host timeline (KINDI_QXG_TIMELINE): per layer the time the post was seen and the time the CPU's
   rows were done (CLOCK_MONOTONIC seconds) */
#define MA_TL_MAX 64
static double ma_tl[MA_TL_MAX][2];
void ma_timeline(double* out, int n) {
    for (int i = 0; i < n && i < MA_TL_MAX; i++) { out[2 * i] = ma_tl[i][0]; out[2 * i + 1] = ma_tl[i][1]; }
}
int ma_box_serve_pass(void* host, int nl, int tmax, int nsel, long kin_bytes, long row_bytes, int per_pair,
                      unsigned seq, ma_fn fn, void* ctx, double timeout_s) {
    long off[4];
    ma_box_layout(tmax, nsel, kin_bytes, row_bytes, per_pair, off);
    const double t0 = ma_now();
    for (int l = 0; l < nl; l++) {
        unsigned char* b = (unsigned char*)host + (size_t)l * off[3];
        volatile unsigned* posted = (volatile unsigned*)(b + 0);
        for (long n = 0; *posted != seq; n++) {
            MA_PAUSE();
            if ((n & 4095) == 4095 && ma_now() - t0 > timeout_s) return -(1 + l);
        }
        atomic_thread_fence(memory_order_acquire);
        if (l < MA_TL_MAX) ma_tl[l][0] = ma_now();
        const int T = *(volatile int*)(b + 192);
        int r = T >= 1 && T <= tmax ? fn(ctx, l, T, (const int*)(b + off[0]), b + off[1], b + off[2]) : -1;
        atomic_thread_fence(memory_order_release);
        if (l < MA_TL_MAX) ma_tl[l][1] = ma_now();
        if (r < 0) *(volatile unsigned*)(b + 128) = 2u;
        *(volatile unsigned*)(b + 64) = seq;          /* done: the card goes on (with the err word set on an error) */
        if (r < 0) return -(1 + l);
    }
    return 0;
}

/* ---------------------------------------------------------------- ma_xc: the card cache's swap engine (1.3 xcache)
   See moeaccel.h. The decode thread calls ma_xc_step() once a step, between two passes: it admits the copies that
   have landed, runs the policy's round (ma_cache_tick), evicts the victims and queues their copies, and writes the
   changed layers' slot tables to the card, all in C (1.2 did this in Python: about 1.25 ms a token on an RTX 3060,
   most of the adaptive cache's cost). A helper thread issues the queued copies (driver calls, and for unlocked
   experts the staging memcpy) on its own stream. Only the decode thread touches the policy and the tables; the
   helper touches only its jobs, so no lock guards them. The driver functions come in as pointers (this file stays
   free of CUDA headers): cuMemcpyHtoDAsync_v2, cuEventRecord, cuEventQuery, cuStreamWaitEvent, cuEventSynchronize,
   cuCtxSetCurrent. */
#include <pthread.h>
#include <sched.h>

typedef int (*ma_cu_cpy)(unsigned long long dst, const void* src, size_t n, void* stream);
typedef int (*ma_cu_rec)(void* ev, void* stream);
typedef int (*ma_cu_query)(void* ev);
typedef int (*ma_cu_wait)(void* stream, void* ev, unsigned flags);
typedef int (*ma_cu_sync)(void* ev);
typedef int (*ma_cu_ctx)(void* ctx);
#define MA_NOT_READY 600              /* CUDA_ERROR_NOT_READY */
#define MA_XC_NAFTER 64

typedef struct { int cls, dslot, pslot, layer, expert, after; } ma_xjob;

struct ma_xc {
    int nl, ne, ncls;
    int* cls_of;                       /* [nl] class, or -1 (a layer this card does not cache) */
    int** slot;                        /* [nl] the host slot tables (page-locked int32 [ne]) */
    unsigned char* oncard;             /* [nl * ne] the mailbox's card set, or NULL (bound per decoder) */
    unsigned long long* slotmap;       /* [nl] the decoder's card slot tables, or 0 (bound per decoder) */
    const unsigned char** src;         /* [nl * 3] host address of expert 0's gate, up, down */
    long* srcn;                        /* [nl * 3] their bytes per expert */
    ma_cache** cache;                  /* [ncls] */
    unsigned long long* buf;           /* [ncls] card address of row 0 */
    long* rowbytes;                    /* [ncls] */
    int** owner;                       /* [ncls] int32 [rows][2]: slot -> (layer, expert), -1 */
    int *base_rows, *spare0, *live_rows;
    ma_cu_cpy cpy; ma_cu_rec rec; ma_cu_query query; ma_cu_wait wait; ma_cu_sync sync; ma_cu_ctx setctx;
    void *cuctx, *copy_stream;
    void** ev;                         /* [cap] one event per job slot */
    void* after_ev[MA_XC_NAFTER];      /* recorded on the decode stream before a round's evictions are reused */
    int after_i;
    unsigned char* stage;              /* unlocked experts: nstage page-locked rows of stage_rb bytes, or NULL */
    long stage_rb;
    int nstage, stage_i;
    long long* stage_job;              /* [nstage] the job that last used the row, -1 */
    ma_xjob* job;
    int cap;
    long long head;                    /* the oldest job not admitted (decode thread) */
    _Atomic long long tail;            /* the next job to queue (written by the decode thread) */
    _Atomic long long issue;           /* the next job to issue (written by the helper) */
    _Atomic int err;                   /* a driver error (the helper stops; nothing more is admitted) */
    _Atomic int stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t th;
    int started;
    int* cpus;                         /* the helper's cores (none: inherited) */
    int ncpus;
    unsigned char* dirty;              /* [nl] */
    ma_swap* sw;
    int swmax;
    long long copies, cancels;
};

ma_xc* ma_xc_new(int nl, int ne, int ncls, int cap) {
    ma_xc* x = calloc(1, sizeof *x);
    if (!x) return NULL;
    x->nl = nl; x->ne = ne; x->ncls = ncls; x->cap = cap > 0 ? cap : 2048;
    x->cls_of = malloc(sizeof(int) * nl);
    x->slot = calloc(nl, sizeof(int*));
    x->slotmap = calloc(nl, sizeof(unsigned long long));
    x->src = calloc((size_t)nl * 3, sizeof(void*));
    x->srcn = calloc((size_t)nl * 3, sizeof(long));
    x->cache = calloc(ncls, sizeof(void*));
    x->buf = calloc(ncls, sizeof(unsigned long long));
    x->rowbytes = calloc(ncls, sizeof(long));
    x->owner = calloc(ncls, sizeof(int*));
    x->base_rows = calloc(ncls, sizeof(int));
    x->spare0 = calloc(ncls, sizeof(int));
    x->live_rows = calloc(ncls, sizeof(int));
    x->ev = calloc(x->cap, sizeof(void*));
    x->job = calloc(x->cap, sizeof(ma_xjob));
    x->dirty = calloc(nl, 1);
    x->swmax = 256;                    /* the 1.2 Python path's swap buffer */
    x->sw = calloc(x->swmax, sizeof(ma_swap));
    if (!x->cls_of || !x->slot || !x->slotmap || !x->src || !x->srcn || !x->cache || !x->buf || !x->rowbytes ||
        !x->owner || !x->base_rows || !x->spare0 || !x->live_rows || !x->ev || !x->job || !x->dirty || !x->sw) {
        ma_xc_free(x);
        return NULL;
    }
    for (int l = 0; l < nl; l++) x->cls_of[l] = -1;
    pthread_mutex_init(&x->mu, NULL);
    pthread_cond_init(&x->cv, NULL);
    return x;
}
void ma_xc_set_driver(ma_xc* x, void* cpy, void* rec, void* query, void* wait, void* sync, void* setctx, void* cuctx,
                      void* copy_stream, void* const* job_events, void* const* after_events) {
    x->cpy = (ma_cu_cpy)cpy; x->rec = (ma_cu_rec)rec; x->query = (ma_cu_query)query; x->wait = (ma_cu_wait)wait;
    x->sync = (ma_cu_sync)sync; x->setctx = (ma_cu_ctx)setctx; x->cuctx = cuctx; x->copy_stream = copy_stream;
    for (int i = 0; i < x->cap; i++) x->ev[i] = job_events[i];
    for (int i = 0; i < MA_XC_NAFTER; i++) x->after_ev[i] = after_events[i];
}
void ma_xc_set_class(ma_xc* x, int ci, ma_cache* c, unsigned long long buf, long rowbytes, int* owner, int base_rows,
                     int spare0) {
    if (ci < 0 || ci >= x->ncls) return;
    x->cache[ci] = c; x->buf[ci] = buf; x->rowbytes[ci] = rowbytes; x->owner[ci] = owner;
    x->base_rows[ci] = base_rows; x->spare0[ci] = spare0; x->live_rows[ci] = base_rows;
}
/* the class's rows with card memory now (the plan's rows plus the mapped part of the elastic tail) */
void ma_xc_set_live_rows(ma_xc* x, int ci, int rows) { if (ci >= 0 && ci < x->ncls) x->live_rows[ci] = rows; }
void ma_xc_set_layer(ma_xc* x, int l, int ci, int* slot, const void* g, long gn, const void* u, long un, const void* d,
                     long dn) {
    if (l < 0 || l >= x->nl) return;
    x->cls_of[l] = ci; x->slot[l] = slot;
    x->src[3 * l] = g; x->src[3 * l + 1] = u; x->src[3 * l + 2] = d;
    x->srcn[3 * l] = gn; x->srcn[3 * l + 1] = un; x->srcn[3 * l + 2] = dn;
}
void ma_xc_set_stage(ma_xc* x, void* stage, long rb, int n) {
    free(x->stage_job);
    x->stage = stage; x->stage_rb = rb; x->nstage = n; x->stage_i = 0;
    x->stage_job = n > 0 ? malloc(sizeof(long long) * n) : NULL;
    for (int i = 0; i < n; i++) x->stage_job[i] = -1;
}
/* the decoder whose tables follow the cache: its card slot tables (nl addresses, 0: none) and its mailbox card set */
void ma_xc_bind(ma_xc* x, const unsigned long long* slotmap, unsigned char* oncard) {
    for (int l = 0; l < x->nl; l++) x->slotmap[l] = slotmap ? slotmap[l] : 0;
    x->oncard = oncard;
}
void ma_xc_set_cpus(ma_xc* x, const int* cpus, int n) {
    free(x->cpus);
    x->cpus = n > 0 ? malloc(sizeof(int) * n) : NULL;
    x->ncpus = x->cpus ? n : 0;
    for (int i = 0; i < x->ncpus; i++) x->cpus[i] = cpus[i];
}

static int ma_xc_issue(ma_xc* x, long long j) {
    const ma_xjob* b = &x->job[j % x->cap];
    int r = 0;
    if (b->after >= 0) r = x->wait(x->copy_stream, x->after_ev[b->after], 0);
    unsigned long long dst = x->buf[b->cls] + (unsigned long long)b->dslot * (unsigned long long)x->rowbytes[b->cls];
    if (!r && !x->stage) {
        for (int p = 0; p < 3 && !r; p++) {
            const long n = x->srcn[3 * b->layer + p];
            r = x->cpy(dst, x->src[3 * b->layer + p] + (size_t)b->expert * n, n, x->copy_stream);
            dst += n;
        }
    } else if (!r) {
        const int k = x->stage_i;
        x->stage_i = (k + 1) % x->nstage;
        if (x->stage_job[k] >= 0) r = x->sync(x->ev[x->stage_job[k] % x->cap]);   /* the row's last copy is done */
        unsigned char* h = x->stage + (size_t)k * x->stage_rb;
        long off = 0;
        for (int p = 0; p < 3 && !r; p++) {
            const long n = x->srcn[3 * b->layer + p];
            memcpy(h + off, x->src[3 * b->layer + p] + (size_t)b->expert * n, n);
            off += n;
        }
        if (!r) r = x->cpy(dst, h, off, x->copy_stream);
        x->stage_job[k] = j;
    }
    if (!r) r = x->rec(x->ev[j % x->cap], x->copy_stream);
    return r;
}
static void* ma_xc_run(void* arg) {
    ma_xc* x = arg;
    if (x->ncpus > 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        for (int i = 0; i < x->ncpus; i++) if (x->cpus[i] >= 0 && x->cpus[i] < CPU_SETSIZE) CPU_SET(x->cpus[i], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    if (x->setctx && x->cuctx) x->setctx(x->cuctx);
    for (;;) {
        pthread_mutex_lock(&x->mu);
        while (!atomic_load(&x->stop) && atomic_load(&x->issue) == atomic_load(&x->tail))
            pthread_cond_wait(&x->cv, &x->mu);
        pthread_mutex_unlock(&x->mu);
        if (atomic_load(&x->stop) && atomic_load(&x->issue) == atomic_load(&x->tail)) return NULL;
        long long i = atomic_load_explicit(&x->issue, memory_order_relaxed);
        const long long t = atomic_load_explicit(&x->tail, memory_order_acquire);
        for (; i < t; i++) {
            const int r = ma_xc_issue(x, i);
            if (r) { atomic_store(&x->err, r); return NULL; }      /* the job is not issued: it is never admitted */
            atomic_store_explicit(&x->issue, i + 1, memory_order_release);
        }
    }
}
int ma_xc_start(ma_xc* x) {
    if (x->started) return 0;
    if (!x->cpy || !x->rec || !x->query || !x->wait || (x->stage && !x->sync)) return -1;
    if (pthread_create(&x->th, NULL, ma_xc_run, x)) return -2;
    x->started = 1;
    return 0;
}
/* the helper ends after the copies it has queued */
void ma_xc_stop(ma_xc* x) {
    if (!x || !x->started) return;
    pthread_mutex_lock(&x->mu);
    atomic_store(&x->stop, 1);
    pthread_cond_signal(&x->cv);
    pthread_mutex_unlock(&x->mu);
    pthread_join(x->th, NULL);
    x->started = 0;
}
void ma_xc_free(ma_xc* x) {
    if (!x) return;
    ma_xc_stop(x);
    free(x->cls_of); free(x->slot); free(x->slotmap); free(x->src); free(x->srcn); free(x->cache); free(x->buf);
    free(x->rowbytes); free(x->owner); free(x->base_rows); free(x->spare0); free(x->live_rows); free(x->ev);
    free(x->job); free(x->dirty); free(x->sw); free(x->stage_job); free(x->cpus);
    free(x);
}
static inline void ma_xc_table(ma_xc* x, int l, int e, int s) {
    x->slot[l][e] = s;
    if (x->oncard) x->oncard[(size_t)l * x->ne + e] = s >= 0;
    x->dirty[l] = 1;
}
static int ma_xc_admit(ma_xc* x, int wait) {
    const long long is = atomic_load_explicit(&x->issue, memory_order_acquire);
    int n = 0;
    while (x->head < is) {
        const ma_xjob* b = &x->job[x->head % x->cap];
        int r = x->query(x->ev[x->head % x->cap]);
        while (r == MA_NOT_READY && wait) { sched_yield(); r = x->query(x->ev[x->head % x->cap]); }
        if (r == MA_NOT_READY) break;                  /* one stream: the later copies land after this one */
        if (r) { atomic_store(&x->err, r); break; }
        ma_cache_admit(x->cache[b->cls], b->pslot);
        x->owner[b->cls][2 * b->dslot] = b->layer;
        x->owner[b->cls][2 * b->dslot + 1] = b->expert;
        ma_xc_table(x, b->layer, b->expert, b->dslot);
        x->head++;
        n++;
    }
    return n;
}
static int ma_xc_flush(ma_xc* x, void* stream) {
    int nd = 0;
    for (int l = 0; l < x->nl; l++) {
        if (!x->dirty[l]) continue;
        x->dirty[l] = 0;
        if (!x->slotmap[l]) continue;
        const int r = x->cpy(x->slotmap[l], x->slot[l], sizeof(int) * (size_t)x->ne, stream);
        if (r) { x->dirty[l] = 1; atomic_store(&x->err, r); return -r; }
        nd++;
    }
    return nd;
}
/* one decode step's bookkeeping (stream: the decode stream). Returns the slot tables written to the card, or
   -error: a driver error (the helper's included) stops the cache's changes; the tables stay consistent */
int ma_xc_step(ma_xc* x, void* stream) {
    if (atomic_load(&x->err)) return -atomic_load(&x->err);
    ma_xc_admit(x, 0);
    int after = -1, pushed = 0;
    long long t = atomic_load_explicit(&x->tail, memory_order_relaxed);
    for (int ci = 0; ci < x->ncls; ci++) {
        if (!x->cache[ci]) continue;
        long long room = x->cap - (t - x->head);
        const int max = room < x->swmax ? (int)room : x->swmax;
        const int n = ma_cache_tick(x->cache[ci], x->sw, max);
        for (int i = 0; i < n; i++) {
            const int ps = x->sw[i].slot;
            const int ds = ps >= x->spare0[ci] ? ps + (x->base_rows[ci] - x->spare0[ci]) : ps;
            if (ds >= x->live_rows[ci]) {               /* the tail has no memory now: the expert stays the CPU's */
                ma_cache_cancel(x->cache[ci], ps);
                x->cancels++;
                continue;
            }
            int* ow = x->owner[ci] + 2 * ds;
            if (ow[0] >= 0) {                           /* evicted at once (the next step computes it on the CPU) */
                ma_xc_table(x, ow[0], ow[1], -1);
                ow[0] = -1; ow[1] = -1;
            }
            if (after < 0) {                            /* the work queued so far may read the victims */
                after = x->after_i;
                x->after_i = (x->after_i + 1) % MA_XC_NAFTER;
                const int r = x->rec(x->after_ev[after], stream);
                if (r) { atomic_store(&x->err, r); return -r; }
            }
            ma_xjob* b = &x->job[t % x->cap];
            b->cls = ci; b->dslot = ds; b->pslot = ps; b->layer = x->sw[i].layer; b->expert = x->sw[i].expert;
            b->after = after;
            t++;
            pushed++;
        }
    }
    if (pushed) {
        x->copies += pushed;
        pthread_mutex_lock(&x->mu);
        atomic_store_explicit(&x->tail, t, memory_order_release);
        pthread_cond_signal(&x->cv);
        pthread_mutex_unlock(&x->mu);
    }
    return ma_xc_flush(x, stream);
}
/* every queued copy issued and landed, then admitted (a prompt read takes the elastic tail's memory) */
int ma_xc_drain(ma_xc* x, void* stream) {
    if (x->started)
        while (atomic_load_explicit(&x->issue, memory_order_acquire) < atomic_load(&x->tail) && !atomic_load(&x->err))
            sched_yield();
    ma_xc_admit(x, 1);
    const int nd = ma_xc_flush(x, stream);         /* the copies that landed before an error are admitted */
    return atomic_load(&x->err) ? -atomic_load(&x->err) : nd;
}
/* test hook: wait until the helper has issued every queued copy */
void ma_xc_wait_issued(ma_xc* x) {
    while (x->started && atomic_load_explicit(&x->issue, memory_order_acquire) < atomic_load(&x->tail) &&
           !atomic_load(&x->err))
        sched_yield();
}
/* copies queued and not yet admitted */
int ma_xc_queued(const ma_xc* x) { return (int)(atomic_load(&((ma_xc*)x)->tail) - x->head); }
/* [0] copies queued in all, [1] admitted, [2] cancelled (tail without memory), [3] driver error */
void ma_xc_stats(const ma_xc* x, long long* out) {
    out[0] = x->copies; out[1] = x->head; out[2] = x->cancels; out[3] = atomic_load(&((ma_xc*)x)->err);
}
