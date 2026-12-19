/* Native tokenizer core for Kindi (kindi/fasttok.py binds it). Written from the algorithms the pure-Python tokenizers in
 * this repository implement: byte-level BPE with a hand-written pre-tokenizer state machine per pattern family, the
 * Gemma 4 newline-run BPE, and the SentencePiece score merge. Every function here has a Python reference (the
 * tokenizer modules) and must return the same ids; the differential tests in tests/test_fasttok.py are the gate.
 *
 * Portable build: no -march flags. AVX2 (x86-64) is a run-time-dispatched function in this file, SSE2 and NEON
 * are baseline on their architectures, and a scalar path gives the same result.
 *
 * Unicode properties are not compiled in: Python hands over a table built from its own unicodedata
 * (ft_set_unicode), so the classes are exactly the ones the Python tokenizers see. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if defined(_WIN32)
#include <windows.h>
#define FT_EXPORT __declspec(dllexport)
typedef HANDLE ft_thread_t;
typedef CRITICAL_SECTION ft_mutex_t;
static void ft_mutex_init(ft_mutex_t *m) { InitializeCriticalSection(m); }
static void ft_mutex_lock(ft_mutex_t *m) { EnterCriticalSection(m); }
static void ft_mutex_unlock(ft_mutex_t *m) { LeaveCriticalSection(m); }
static void ft_mutex_destroy(ft_mutex_t *m) { DeleteCriticalSection(m); }
typedef DWORD (WINAPI *ft_thread_fn)(LPVOID);
static int ft_thread_start(ft_thread_t *t, ft_thread_fn fn, void *arg) {
    *t = CreateThread(NULL, 0, fn, arg, 0, NULL);
    return *t == NULL;
}
static void ft_thread_join(ft_thread_t t) { WaitForSingleObject(t, INFINITE); CloseHandle(t); }
#define FT_THREAD_RET DWORD WINAPI
#define FT_THREAD_OK 0
#else
#include <pthread.h>
#define FT_EXPORT __attribute__((visibility("default")))
typedef pthread_t ft_thread_t;
typedef pthread_mutex_t ft_mutex_t;
static void ft_mutex_init(ft_mutex_t *m) { pthread_mutex_init(m, NULL); }
static void ft_mutex_lock(ft_mutex_t *m) { pthread_mutex_lock(m); }
static void ft_mutex_unlock(ft_mutex_t *m) { pthread_mutex_unlock(m); }
static void ft_mutex_destroy(ft_mutex_t *m) { pthread_mutex_destroy(m); }
typedef void *(*ft_thread_fn)(void *);
static int ft_thread_start(ft_thread_t *t, ft_thread_fn fn, void *arg) { return pthread_create(t, NULL, fn, arg); }
static void ft_thread_join(ft_thread_t t) { pthread_join(t, NULL); }
#define FT_THREAD_RET void *
#define FT_THREAD_OK NULL
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline int ft_ctz(unsigned x) { unsigned long i; _BitScanForward(&i, x); return (int)i; }
#define FT_AVX2_FN
#else
#define ft_ctz(x) __builtin_ctz(x)
#define FT_AVX2_FN __attribute__((target("avx2")))
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define FT_X86 1
#include <emmintrin.h>
#if defined(_M_X64) && defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#define FT_HAVE_AVX2 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(FT_NO_AVX2)
#include <immintrin.h>
#define FT_HAVE_AVX2 1
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define FT_NEON 1
#include <arm_neon.h>
#endif

/* tunables (tests set them small): the least gap between checkpoints and the least parallel region, in bytes */
static uint64_t g_ck_gap = 256;
static size_t g_min_target = 32768;
static size_t g_spm_target = 16384; /* SentencePiece merges a part in n log n: small parts are faster, and they are checkpoints */
FT_EXPORT void ft_set_param(int which, int64_t v) {
    if (which == 0) g_ck_gap = (uint64_t)v;
    else if (which == 1) g_min_target = (size_t)v;
    else if (which == 2) g_spm_target = (size_t)v;
}

/* ------------------------------------------------------------------------------------------ unicode flags */
enum {
    F_L = 1 << 0,     /* category L*                                  */
    F_M = 1 << 1,     /* M*                                           */
    F_N = 1 << 2,     /* N*                                           */
    F_P = 1 << 3,     /* P*                                           */
    F_S = 1 << 4,     /* S*                                           */
    F_UP = 1 << 5,    /* Lu Lt Lm Lo                                  */
    F_LO = 1 << 6,    /* Ll Lm Lo                                     */
    F_PYSP = 1 << 7,  /* str.isspace()                                */
    F_WSA = 1 << 8,   /* the White_Space set of the DeepSeek module   */
    F_WSB = 1 << 9    /* the White_Space set of the GPT-4o module     */
};
#define NCP 0x110000u
static uint16_t *g_flags = NULL;

FT_EXPORT int ft_set_unicode(const uint16_t *flags, uint32_t n) {
    if (n != NCP) return -1;
    uint16_t *copy = (uint16_t *)malloc(sizeof(uint16_t) * NCP);
    if (!copy) return -1;
    memcpy(copy, flags, sizeof(uint16_t) * NCP);
    uint16_t *old = g_flags;
    g_flags = copy;
    (void)old; /* never freed: another thread may still be reading it */
    return 0;
}
#define FLG(c) (g_flags[(c)])

/* ------------------------------------------------------------------------------------------ SIMD helpers */
static int g_simd = -1; /* 0 scalar, 1 SSE2/NEON, 2 AVX2; -1 not chosen yet */

static size_t ascii_prefix_scalar(const uint8_t *p, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        if (w & 0x8080808080808080ull) break;
        i += 8;
    }
    while (i < n && p[i] < 0x80) i++;
    return i;
}
#if defined(FT_X86)
static size_t ascii_prefix_sse2(const uint8_t *p, size_t n) {
    size_t i = 0;
    while (i + 16 <= n) {
        __m128i v = _mm_loadu_si128((const __m128i *)(p + i));
        int m = _mm_movemask_epi8(v);
        if (m) return i + (size_t)ft_ctz((unsigned)m);
        i += 16;
    }
    while (i < n && p[i] < 0x80) i++;
    return i;
}
#endif
#if defined(FT_HAVE_AVX2)
FT_AVX2_FN static size_t ascii_prefix_avx2(const uint8_t *p, size_t n) {
    size_t i = 0;
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
        unsigned m = (unsigned)_mm256_movemask_epi8(v);
        if (m) return i + (size_t)ft_ctz(m);
        i += 32;
    }
    return i + ascii_prefix_sse2(p + i, n - i);
}
#endif
#if defined(FT_NEON)
static size_t ascii_prefix_neon(const uint8_t *p, size_t n) {
    size_t i = 0;
    while (i + 16 <= n) {
        uint8x16_t v = vld1q_u8(p + i);
        if (vmaxvq_u8(v) >= 0x80) break;
        i += 16;
    }
    while (i < n && p[i] < 0x80) i++;
    return i;
}
#endif

#if defined(FT_HAVE_AVX2)
static int cpu_has_avx2(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27)) || !(r[2] & (1 << 28))) return 0; /* OSXSAVE and AVX */
    if ((_xgetbv(0) & 6) != 6) return 0;                         /* the OS saves YMM state */
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0), "c"(0));
    if (a < 7) return 0;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
    if (!(c & (1u << 27)) || !(c & (1u << 28))) return 0; /* OSXSAVE and AVX */
    unsigned xlo, xhi;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 6) != 6) return 0; /* the OS saves YMM state */
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0));
    return (b & (1u << 5)) != 0;
#endif
}
#endif
static void simd_pick(void) {
    if (g_simd >= 0) return;
    int lvl = 0;
#if defined(FT_X86)
    lvl = 1;
#if defined(FT_HAVE_AVX2)
    if (cpu_has_avx2()) lvl = 2;
#endif
#elif defined(FT_NEON)
    lvl = 1;
#endif
    g_simd = lvl;
}
/* test hook: cap the SIMD level (0 scalar, 1 SSE2/NEON, 2 AVX2); returns the level in force */
FT_EXPORT int ft_set_simd(int level) {
    g_simd = -1;
    simd_pick();
    if (level >= 0 && level < g_simd) g_simd = level;
    return g_simd;
}
static inline size_t ascii_prefix(const uint8_t *p, size_t n) {
#if defined(FT_HAVE_AVX2)
    if (g_simd == 2) return ascii_prefix_avx2(p, n);
#endif
#if defined(FT_X86)
    if (g_simd >= 1) return ascii_prefix_sse2(p, n);
#elif defined(FT_NEON)
    if (g_simd >= 1) return ascii_prefix_neon(p, n);
#endif
    return ascii_prefix_scalar(p, n);
}

/* first position in p[0..n) whose byte has tab[byte] != 0 (n when none); tab is a 256-entry table */
static size_t find_set(const uint8_t *p, size_t n, const uint8_t *tab, int nset, const uint8_t *set) {
    size_t i = 0;
#if defined(FT_X86)
    if (g_simd >= 1 && (nset == 1 || nset == 2)) {
        __m128i a = _mm_set1_epi8((char)set[0]), b = _mm_set1_epi8((char)set[nset - 1]);
        while (i + 16 <= n) {
            __m128i v = _mm_loadu_si128((const __m128i *)(p + i));
            int m = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, a), _mm_cmpeq_epi8(v, b)));
            if (m) return i + (size_t)ft_ctz((unsigned)m);
            i += 16;
        }
    }
#elif defined(FT_NEON)
    if (g_simd >= 1 && (nset == 1 || nset == 2)) {
        uint8x16_t a = vdupq_n_u8(set[0]), b = vdupq_n_u8(set[nset - 1]);
        while (i + 16 <= n) {
            uint8x16_t v = vld1q_u8(p + i);
            uint8x16_t m = vorrq_u8(vceqq_u8(v, a), vceqq_u8(v, b));
            if (vmaxvq_u8(m)) break;
            i += 16;
        }
    }
#endif
    while (i < n && !tab[p[i]]) i++;
    return i;
}

/* ------------------------------------------------------------------------------------------ small containers */
typedef struct { int32_t *v; size_t n, cap; } ivec;
static int ivec_reserve(ivec *a, size_t need) {
    if (need <= a->cap) return 0;
    size_t nc = a->cap ? a->cap : 256;
    while (nc < need) nc *= 2;
    int32_t *p = (int32_t *)realloc(a->v, nc * sizeof(int32_t));
    if (!p) return -1;
    a->v = p;
    a->cap = nc;
    return 0;
}
static inline int ivec_push(ivec *a, int32_t x) {
    if (a->n == a->cap && ivec_reserve(a, a->n + 1)) return -1;
    a->v[a->n++] = x;
    return 0;
}

typedef struct { uint64_t off, need, count; } ckpt;
typedef struct { ckpt *v; size_t n, cap; } ckvec;
static int ckvec_push(ckvec *a, uint64_t off, uint64_t need, uint64_t count) {
    if (a->n == a->cap) {
        size_t nc = a->cap ? a->cap * 2 : 64;
        ckpt *p = (ckpt *)realloc(a->v, nc * sizeof(ckpt));
        if (!p) return -1;
        a->v = p;
        a->cap = nc;
    }
    a->v[a->n].off = off;
    a->v[a->n].need = need;
    a->v[a->n].count = count;
    a->n++;
    return 0;
}

static inline int eqbytes(const uint8_t *a, const uint8_t *b, size_t n) {
    while (n >= 8) {
        uint64_t x, y;
        memcpy(&x, a, 8);
        memcpy(&y, b, 8);
        if (x != y) return 0;
        a += 8; b += 8; n -= 8;
    }
    while (n) { if (*a++ != *b++) return 0; n--; }
    return 1;
}

static inline uint64_t hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)n * 0xFF51AFD7ED558CCDull);
    while (n >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        h = (h ^ w) * 0x9FB21C651E98DF25ull;
        h ^= h >> 29;
        p += 8;
        n -= 8;
    }
    if (n) {
        uint64_t w = 0;
        for (size_t i = 0; i < n; i++) w |= (uint64_t)p[i] << (8 * i);
        h = (h ^ w) * 0x9FB21C651E98DF25ull;
        h ^= h >> 29;
    }
    h *= 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 32;
    return h;
}

/* ------------------------------------------------------------------------------------------ tokenizer object */
enum { FAM_QWEN35 = 0, FAM_P3 = 1, FAM_DSV41 = 2, FAM_GPT4O = 3, FAM_PIXTRAL = 4, FAM_GEMMA = 5, FAM_SPM = 6 };

typedef struct { uint32_t a, b, rank, res; } mslot;
#define M_EMPTY 0xFFFFFFFFu

typedef struct { int32_t child, sib, tid; uint8_t ch; } tnode;

#define CACHE_BITS 16
#define CACHE_SLOTS (1u << CACHE_BITS)
#define CACHE_KEYPOOL (1u << 20)
#define CACHE_IDPOOL (1u << 18)
typedef struct { uint64_t h; uint32_t koff, ioff; uint16_t klen, nids; } cslot;

typedef struct ft_ctx {
    struct ft_ctx *next_free;
    int in_use;
    /* decode scratch */
    uint32_t *cp;
    uint32_t *off;
    size_t cp_cap;
    /* BPE scratch */
    int32_t *sym, *nx, *pv;
    uint32_t *rk, *rs;
    uint64_t *heap;
    size_t sym_cap, heap_cap;
    uint8_t *tmp;
    size_t tmp_cap;
    /* SPM scratch */
    float *sc;
    /* memo cache */
    cslot *cslots;
    uint8_t *ckeys;
    int32_t *cids;
    uint32_t c_count, c_keyn, c_idn;
    /* region state */
    const uint8_t *base;
    uint64_t base_abs, seg_abs_end;
    ivec *out;
    ckvec *ck;
    int ck_on;
    uint64_t last_ck;
    int err;
    size_t nchars;
    uint64_t ms;
    uint64_t stat_pieces, stat_hits;
} ft_ctx;

typedef struct ft_tok {
    int family, ndig, digit_split, whole_lookup, space_prefix, first_wins;
    int32_t n_vocab;
    uint8_t *vblob;
    uint64_t *voff;
    int32_t *vlen; /* -1: absent */
    uint64_t *vtab;     /* slots: id in the low 32 bits (all ones: empty), hash tag in the high 32 */
    uint64_t vmask;
    int32_t byte_id[256];
    int32_t max_tok_bytes;
    /* raw (gpt2-decoded) whole-piece table */
    int32_t *rtab;
    uint8_t *rblob;
    uint64_t *roff;
    int32_t *rlen;
    uint64_t rmask;
    /* merges */
    mslot *mtab;
    uint64_t mmask;
    size_t n_merges;
    /* specials */
    tnode *trie;
    size_t n_trie;
    uint8_t first_set[256];
    uint8_t first_list[256];
    int n_first;
    int32_t max_special;
    /* spm */
    float *scores;
    uint64_t *jtab;     /* adjacent character pairs that some vocabulary piece contains */
    uint64_t jmask;
    /* contexts */
    ft_mutex_t lock;
    ft_ctx *free_ctx;
    int n_ctx;
    int threads;
    size_t par_min;
    uint32_t b2u[256];
} ft_tok;

static int32_t vfind(const ft_tok *t, const uint8_t *p, size_t n) {
    uint64_t hv = hash_bytes(p, n);
    uint32_t tag = (uint32_t)(hv >> 32);
    uint64_t i = hv & t->vmask;
    for (;;) {
        uint64_t sl = t->vtab[i];
        int32_t id = (int32_t)(uint32_t)sl;
        if (id < 0) return -1;
        if ((uint32_t)(sl >> 32) == tag && (size_t)t->vlen[id] == n && eqbytes(t->vblob + t->voff[id], p, n)) return id;
        i = (i + 1) & t->vmask;
    }
}
static inline int32_t vlookup_span(const ft_tok *t, const uint8_t *p, size_t n) {
    if ((int64_t)n > t->max_tok_bytes) return -1;
    return vfind(t, p, n);
}
static int32_t rfind(const ft_tok *t, const uint8_t *p, size_t n) {
    if (!t->rtab) return -1;
    uint64_t i = hash_bytes(p, n) & t->rmask;
    for (;;) {
        int32_t id = t->rtab[i];
        if (id < 0) return -1;
        if ((size_t)t->rlen[id] == n && memcmp(t->rblob + t->roff[id], p, n) == 0) return id;
        i = (i + 1) & t->rmask;
    }
}
static inline const mslot *mfind(const ft_tok *t, int32_t a, int32_t b) {
    if (a < 0 || b < 0) return NULL;
    uint64_t h = ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4Full);
    h ^= h >> 29;
    uint64_t i = h & t->mmask;
    for (;;) {
        const mslot *s = &t->mtab[i];
        if (s->a == M_EMPTY) return NULL;
        if (s->a == (uint32_t)a && s->b == (uint32_t)b) return s;
        i = (i + 1) & t->mmask;
    }
}
static void minsert(ft_tok *t, uint32_t a, uint32_t b, uint32_t rank, uint32_t res) {
    uint64_t h = ((uint64_t)a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)b * 0xC2B2AE3D27D4EB4Full);
    h ^= h >> 29;
    uint64_t i = h & t->mmask;
    for (;;) {
        mslot *s = &t->mtab[i];
        if (s->a == M_EMPTY || (s->a == a && s->b == b)) {
            s->a = a; s->b = b; s->rank = rank; s->res = res;
            return;
        }
        i = (i + 1) & t->mmask;
    }
}

/* ------------------------------------------------------------------------------------------ build */
static uint64_t pow2_at_least(uint64_t n) { uint64_t p = 16; while (p < n) p <<= 1; return p; }

static void vinsert(ft_tok *t, int32_t id) {
    uint64_t hv = hash_bytes(t->vblob + t->voff[id], (size_t)t->vlen[id]);
    uint64_t i = hv & t->vmask;
    uint64_t entry = ((hv >> 32) << 32) | (uint32_t)id;
    for (;;) {
        uint64_t sl = t->vtab[i];
        int32_t o = (int32_t)(uint32_t)sl;
        if (o < 0) { t->vtab[i] = entry; return; }
        if (t->vlen[o] == t->vlen[id] && memcmp(t->vblob + t->voff[o], t->vblob + t->voff[id], (size_t)t->vlen[id]) == 0) {
            if (!t->first_wins) t->vtab[i] = entry;
            return;
        }
        i = (i + 1) & t->vmask;
    }
}

static int utf8_decode_one(const uint8_t *s, size_t len, uint32_t *cp) {
    uint8_t b = s[0];
    if (b < 0x80) { *cp = b; return 1; }
    if (b >= 0xC2 && b < 0xE0) {
        if (len < 2 || (s[1] & 0xC0) != 0x80) return 0;
        *cp = ((uint32_t)(b & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if (b >= 0xE0 && b < 0xF0) {
        if (len < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
        uint32_t c = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        if (c < 0x800 || (c >= 0xD800 && c < 0xE000)) return 0;
        *cp = c;
        return 3;
    }
    if (b >= 0xF0 && b < 0xF5) {
        if (len < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
        uint32_t c = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) | ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        if (c < 0x10000 || c > 0x10FFFF) return 0;
        *cp = c;
        return 4;
    }
    return 0;
}

static void trie_add(ft_tok *t, const uint8_t *s, size_t n, int32_t id, size_t *cap) {
    int32_t node = 0;
    for (size_t k = 0; k < n; k++) {
        int32_t c = t->trie[node].child, found = -1;
        while (c >= 0) {
            if (t->trie[c].ch == s[k]) { found = c; break; }
            c = t->trie[c].sib;
        }
        if (found < 0) {
            if (t->n_trie == *cap) {
                *cap *= 2;
                t->trie = (tnode *)realloc(t->trie, *cap * sizeof(tnode));
            }
            found = (int32_t)t->n_trie++;
            t->trie[found].ch = s[k];
            t->trie[found].tid = -1;
            t->trie[found].child = -1;
            t->trie[found].sib = t->trie[node].child;
            t->trie[node].child = found;
        }
        node = found;
    }
    t->trie[node].tid = id;
}

static void tok_free(ft_tok *t);

/* Build a tokenizer. Strings are UTF-8 blobs with offsets. vocab_len[i] < 0 marks an id with no string.
 * Merges are (a, b, rank) triples as strings; all of a, b and a+b must be vocabulary entries or the build fails
 * (the caller then keeps the Python tokenizer). Returns NULL and writes err on failure. */
FT_EXPORT ft_tok *ft_build(int family, int ndig, int digit_split, int whole_lookup, int space_prefix, int first_wins,
                           int32_t n_vocab, const uint8_t *vblob, const uint64_t *voff, const int32_t *vlen,
                           int64_t n_merges, const uint8_t *mblob, const uint64_t *moff_a, const int32_t *mlen_a,
                           const uint64_t *moff_b, const int32_t *mlen_b, const uint32_t *mrank,
                           int32_t n_special, const uint8_t *sblob, const uint64_t *soff, const int32_t *slen,
                           const int32_t *sids, const float *scores, const int32_t *byte_tok, const uint32_t *b2u,
                           int threads, int64_t par_min, char *err, int errn) {
    simd_pick();
    ft_tok *t = (ft_tok *)calloc(1, sizeof(ft_tok));
    if (!t) { snprintf(err, errn, "out of memory"); return NULL; }
    t->family = family; t->ndig = ndig; t->digit_split = digit_split; t->whole_lookup = whole_lookup;
    t->space_prefix = space_prefix; t->first_wins = first_wins; t->n_vocab = n_vocab;
    t->threads = threads < 1 ? 1 : threads;
    t->par_min = par_min > 0 ? (size_t)par_min : (size_t)65536;
    ft_mutex_init(&t->lock);
    if (g_flags == NULL) { snprintf(err, errn, "unicode table not set"); tok_free(t); return NULL; }
    /* vocabulary */
    uint64_t total = 0;
    for (int32_t i = 0; i < n_vocab; i++) if (vlen[i] > 0) total += (uint64_t)vlen[i];
    t->vblob = (uint8_t *)malloc(total ? total : 1);
    t->voff = (uint64_t *)malloc(sizeof(uint64_t) * (n_vocab ? n_vocab : 1));
    t->vlen = (int32_t *)malloc(sizeof(int32_t) * (n_vocab ? n_vocab : 1));
    t->vmask = pow2_at_least((uint64_t)n_vocab * 2) - 1;
    t->vtab = (uint64_t *)malloc(sizeof(uint64_t) * (t->vmask + 1));
    if (!t->vblob || !t->voff || !t->vlen || !t->vtab) { snprintf(err, errn, "out of memory"); tok_free(t); return NULL; }
    memset(t->vtab, 0xFF, sizeof(uint64_t) * (t->vmask + 1));
    uint64_t pos = 0;
    for (int32_t i = 0; i < n_vocab; i++) {
        t->vlen[i] = vlen[i];
        t->voff[i] = pos;
        if (vlen[i] > 0) { memcpy(t->vblob + pos, vblob + voff[i], (size_t)vlen[i]); pos += (uint64_t)vlen[i]; }
        if (vlen[i] > t->max_tok_bytes) t->max_tok_bytes = vlen[i];
    }
    for (int32_t i = 0; i < n_vocab; i++) if (t->vlen[i] >= 0) vinsert(t, i);
    memcpy(t->b2u, b2u, sizeof(t->b2u));
    for (int b = 0; b < 256; b++) t->byte_id[b] = -1;
    if (family == FAM_GEMMA || family == FAM_SPM) {
        for (int b = 0; b < 256; b++) t->byte_id[b] = byte_tok[b];
    } else {
        for (int b = 0; b < 256; b++) {
            uint8_t u[4];
            uint32_t c = b2u[b];
            size_t k = 0;
            if (c < 0x80) u[k++] = (uint8_t)c;
            else { u[k++] = (uint8_t)(0xC0 | (c >> 6)); u[k++] = (uint8_t)(0x80 | (c & 0x3F)); }
            t->byte_id[b] = vfind(t, u, k);
        }
    }
    /* raw whole-piece table: a vocabulary string made only of byte symbols, as the bytes it stands for */
    if (whole_lookup && family != FAM_GEMMA && family != FAM_SPM) {
        int16_t *inv = (int16_t *)malloc(sizeof(int16_t) * 512);
        memset(inv, 0xFF, sizeof(int16_t) * 512);
        for (int b = 0; b < 256; b++) if (b2u[b] < 512) inv[b2u[b]] = (int16_t)b;
        t->rlen = (int32_t *)malloc(sizeof(int32_t) * (n_vocab ? n_vocab : 1));
        t->roff = (uint64_t *)malloc(sizeof(uint64_t) * (n_vocab ? n_vocab : 1));
        t->rblob = (uint8_t *)malloc(total ? total : 1);
        t->rmask = pow2_at_least((uint64_t)n_vocab * 2) - 1;
        t->rtab = (int32_t *)malloc(sizeof(int32_t) * (t->rmask + 1));
        if (!t->rlen || !t->roff || !t->rblob || !t->rtab) { free(inv); snprintf(err, errn, "out of memory"); tok_free(t); return NULL; }
        memset(t->rtab, 0xFF, sizeof(int32_t) * (t->rmask + 1));
        uint64_t rp = 0;
        for (int32_t i = 0; i < n_vocab; i++) {
            t->rlen[i] = -1;
            t->roff[i] = rp;
            if (t->vlen[i] < 0) continue;
            const uint8_t *s = t->vblob + t->voff[i];
            size_t n = (size_t)t->vlen[i], k = 0, m = 0;
            int ok = 1;
            while (k < n) {
                uint32_t c;
                int l = utf8_decode_one(s + k, n - k, &c);
                if (!l || c >= 512 || inv[c] < 0) { ok = 0; break; }
                t->rblob[rp + m++] = (uint8_t)inv[c];
                k += (size_t)l;
            }
            if (!ok) continue;
            t->rlen[i] = (int32_t)m;
            rp += m;
            uint64_t h = hash_bytes(t->rblob + t->roff[i], m) & t->rmask;
            for (;;) {
                int32_t o = t->rtab[h];
                if (o < 0) { t->rtab[h] = i; break; }
                if (t->rlen[o] == (int32_t)m && memcmp(t->rblob + t->roff[o], t->rblob + t->roff[i], m) == 0) {
                    t->rtab[h] = i; /* the Python dict keeps the last id of a duplicated string */
                    break;
                }
                h = (h + 1) & t->rmask;
            }
        }
        free(inv);
    }
    /* merges */
    if (family != FAM_SPM) {
        t->n_merges = (size_t)n_merges;
        t->mmask = pow2_at_least((uint64_t)n_merges * 2 + 16) - 1;
        t->mtab = (mslot *)malloc(sizeof(mslot) * (t->mmask + 1));
        if (!t->mtab) { snprintf(err, errn, "out of memory"); tok_free(t); return NULL; }
        for (uint64_t i = 0; i <= t->mmask; i++) t->mtab[i].a = M_EMPTY;
        uint8_t *cat = (uint8_t *)malloc(4096);
        size_t catcap = 4096;
        for (int64_t m = 0; m < n_merges; m++) {
            const uint8_t *a = mblob + moff_a[m], *b = mblob + moff_b[m];
            size_t la = (size_t)mlen_a[m], lb = (size_t)mlen_b[m];
            int32_t ia = vfind(t, a, la), ib = vfind(t, b, lb);
            if (la + lb > catcap) { catcap = (la + lb) * 2; cat = (uint8_t *)realloc(cat, catcap); }
            memcpy(cat, a, la);
            memcpy(cat + la, b, lb);
            int32_t ir = vfind(t, cat, la + lb);
            if (ia < 0 || ib < 0 || ir < 0) {
                snprintf(err, errn, "merge %lld has a piece outside the vocabulary", (long long)m);
                free(cat);
                tok_free(t);
                return NULL;
            }
            minsert(t, (uint32_t)ia, (uint32_t)ib, mrank[m], (uint32_t)ir);
        }
        free(cat);
    }
    /* specials */
    size_t tcap = 1024;
    t->trie = (tnode *)malloc(tcap * sizeof(tnode));
    t->n_trie = 1;
    t->trie[0].child = -1; t->trie[0].sib = -1; t->trie[0].tid = -1; t->trie[0].ch = 0;
    for (int32_t s = 0; s < n_special; s++) {
        if (slen[s] <= 0) { snprintf(err, errn, "empty special token"); tok_free(t); return NULL; }
        trie_add(t, sblob + soff[s], (size_t)slen[s], sids[s], &tcap);
        t->first_set[sblob[soff[s]]] = 1;
        if (slen[s] > t->max_special) t->max_special = slen[s];
    }
    for (int b = 0; b < 256; b++) if (t->first_set[b]) t->first_list[t->n_first++] = (uint8_t)b;
    if (family == FAM_SPM) {
        /* SentencePiece splits the text on every special token in turn, longest first; that equals one left-to-right
         * scan only when no special token overlaps another (or itself). Otherwise the build fails. */
        for (int32_t s = 0; s < n_special; s++) {
            const uint8_t *str = sblob + soff[s];
            size_t n = (size_t)slen[s];
            for (size_t q = 0; q < n; q++) {
                int32_t node = 0;
                size_t k = q;
                for (; k < n; k++) {
                    int32_t c = t->trie[node].child, f = -1;
                    while (c >= 0) { if (t->trie[c].ch == str[k]) { f = c; break; } c = t->trie[c].sib; }
                    if (f < 0) break;
                    node = f;
                    if (t->trie[node].tid >= 0 && !(q == 0 && k + 1 == n)) { n = 0; break; }
                }
                if (n == 0 || (k == n && !(q == 0 && t->trie[node].child < 0))) {
                    snprintf(err, errn, "special tokens overlap");
                    tok_free(t);
                    return NULL;
                }
            }
        }
        t->scores = (float *)malloc(sizeof(float) * (n_vocab ? n_vocab : 1));
        memcpy(t->scores, scores, sizeof(float) * (size_t)n_vocab);
        /* A boundary between two characters that no piece contains side by side cannot be crossed by any merge, so the
         * text splits there into parts that merge independently (the order of pops inside a part is the same alone). */
        size_t npairs = 0;
        for (int32_t i = 0; i < n_vocab; i++) if (t->vlen[i] > 0) npairs += (size_t)t->vlen[i];
        t->jmask = pow2_at_least((uint64_t)npairs * 2 + 16) - 1;
        t->jtab = (uint64_t *)calloc((size_t)(t->jmask + 1), sizeof(uint64_t));
        if (!t->jtab) { snprintf(err, errn, "out of memory"); tok_free(t); return NULL; }
        for (int32_t i = 0; i < n_vocab; i++) {
            if (t->vlen[i] <= 0) continue;
            const uint8_t *str = t->vblob + t->voff[i];
            size_t n = (size_t)t->vlen[i], k = 0;
            uint32_t prev = 0;
            int have = 0;
            while (k < n) {
                uint32_t c;
                int l = utf8_decode_one(str + k, n - k, &c);
                if (!l) { snprintf(err, errn, "vocabulary piece %d is not UTF-8", i); tok_free(t); return NULL; }
                k += (size_t)l;
                if (have) {
                    uint64_t key = ((uint64_t)prev << 32) | c | (1ull << 63);
                    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 20 & t->jmask;
                    while (t->jtab[h] && t->jtab[h] != key) h = (h + 1) & t->jmask;
                    t->jtab[h] = key;
                }
                prev = c;
                have = 1;
            }
        }
    }
    return t;
}

static void ctx_free(ft_ctx *c) {
    free(c->cp); free(c->off); free(c->sym); free(c->nx); free(c->pv); free(c->rk); free(c->rs); free(c->heap);
    free(c->tmp); free(c->sc); free(c->cslots); free(c->ckeys); free(c->cids);
    free(c);
}
static void tok_free(ft_tok *t) {
    if (!t) return;
    ft_ctx *c = t->free_ctx;
    while (c) { ft_ctx *n = c->next_free; ctx_free(c); c = n; }
    free(t->vblob); free(t->voff); free(t->vlen); free(t->vtab);
    free(t->rtab); free(t->rblob); free(t->roff); free(t->rlen);
    free(t->mtab); free(t->trie); free(t->scores); free(t->jtab);
    ft_mutex_destroy(&t->lock);
    free(t);
}
FT_EXPORT void ft_destroy(ft_tok *t) { tok_free(t); }

/* ------------------------------------------------------------------------------------------ contexts */
static ft_ctx *ctx_get(ft_tok *t) {
    ft_mutex_lock(&t->lock);
    ft_ctx *c = t->free_ctx;
    if (c) t->free_ctx = c->next_free;
    ft_mutex_unlock(&t->lock);
    if (!c) {
        c = (ft_ctx *)calloc(1, sizeof(ft_ctx));
        if (!c) return NULL;
        c->cslots = (cslot *)calloc(CACHE_SLOTS, sizeof(cslot));
        c->ckeys = (uint8_t *)malloc(CACHE_KEYPOOL);
        c->cids = (int32_t *)malloc(sizeof(int32_t) * CACHE_IDPOOL);
        if (!c->cslots || !c->ckeys || !c->cids) { ctx_free(c); return NULL; }
    }
    c->err = 0;
    return c;
}
static void ctx_put(ft_tok *t, ft_ctx *c) {
    ft_mutex_lock(&t->lock);
    c->next_free = t->free_ctx;
    t->free_ctx = c;
    ft_mutex_unlock(&t->lock);
}

static int ctx_scratch(ft_ctx *c, size_t n) {
    if (n + 2 > c->cp_cap) {
        size_t nc = c->cp_cap ? c->cp_cap : 4096;
        while (nc < n + 2) nc *= 2;
        uint32_t *a = (uint32_t *)realloc(c->cp, nc * sizeof(uint32_t));
        if (!a) return -1;
        c->cp = a;
        uint32_t *b = (uint32_t *)realloc(c->off, nc * sizeof(uint32_t));
        if (!b) return -1;
        c->off = b;
        c->cp_cap = nc;
    }
    return 0;
}
static int ctx_syms(ft_ctx *c, size_t n) {
    if (n + 2 > c->sym_cap) {
        size_t nc = c->sym_cap ? c->sym_cap : 256;
        while (nc < n + 2) nc *= 2;
        int32_t *a = (int32_t *)realloc(c->sym, nc * sizeof(int32_t));
        int32_t *b = (int32_t *)realloc(c->nx, nc * sizeof(int32_t));
        int32_t *d = (int32_t *)realloc(c->pv, nc * sizeof(int32_t));
        uint32_t *e = (uint32_t *)realloc(c->rk, nc * sizeof(uint32_t));
        uint32_t *f = (uint32_t *)realloc(c->rs, nc * sizeof(uint32_t));
        float *g = (float *)realloc(c->sc, nc * sizeof(float));
        if (!a || !b || !d || !e || !f || !g) return -1;
        c->sym = a; c->nx = b; c->pv = d; c->rk = e; c->rs = f; c->sc = g;
        c->sym_cap = nc;
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------ decode */
static long decode_region(ft_ctx *c, const uint8_t *s, size_t len) {
    if (ctx_scratch(c, len)) return -1;
    uint32_t *cp = c->cp, *off = c->off;
    size_t i = 0, n = 0;
    while (i < len) {
        size_t run = ascii_prefix(s + i, len - i);
        for (size_t k = 0; k < run; k++) { cp[n + k] = s[i + k]; off[n + k] = (uint32_t)(i + k); }
        n += run;
        i += run;
        if (i >= len) break;
        uint32_t u;
        int l = utf8_decode_one(s + i, len - i, &u);
        if (!l) return -1;
        cp[n] = u;
        off[n] = (uint32_t)i;
        n++;
        i += (size_t)l;
    }
    off[n] = (uint32_t)len;
    return (long)n;
}

/* ------------------------------------------------------------------------------------------ BPE */
static int bpe_small(const ft_tok *t, int32_t *s, int n) {
    uint32_t NONE = 0xFFFFFFFFu;
    uint32_t rk[72], rs[72];
    for (int i = 0; i + 1 < n; i++) {
        const mslot *m = mfind(t, s[i], s[i + 1]);
        if (m) { rk[i] = m->rank; rs[i] = m->res; } else { rk[i] = NONE; rs[i] = 0; }
    }
    while (n > 1) {
        uint32_t best = NONE;
        int p = -1;
        for (int i = 0; i + 1 < n; i++) if (rk[i] < best) { best = rk[i]; p = i; }
        if (p < 0) break;
        s[p] = (int32_t)rs[p];
        for (int i = p + 1; i + 1 < n; i++) s[i] = s[i + 1];
        for (int i = p + 1; i + 2 < n; i++) { rk[i] = rk[i + 1]; rs[i] = rs[i + 1]; }
        n--;
        if (n >= 1) { rk[n - 1] = NONE; }
        if (p > 0) {
            const mslot *m = mfind(t, s[p - 1], s[p]);
            if (m) { rk[p - 1] = m->rank; rs[p - 1] = m->res; } else { rk[p - 1] = NONE; }
        }
        if (p + 1 < n) {
            const mslot *m = mfind(t, s[p], s[p + 1]);
            if (m) { rk[p] = m->rank; rs[p] = m->res; } else { rk[p] = NONE; }
        }
    }
    return n;
}

static void heap_push(ft_ctx *c, size_t *hn, uint64_t x) {
    uint64_t *h = c->heap;
    size_t i = (*hn)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h[p] <= x) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = x;
}
static uint64_t heap_pop(ft_ctx *c, size_t *hn) {
    uint64_t *h = c->heap;
    uint64_t top = h[0], x = h[--(*hn)];
    size_t i = 0, n = *hn;
    for (;;) {
        size_t l = 2 * i + 1;
        if (l >= n) break;
        if (l + 1 < n && h[l + 1] < h[l]) l++;
        if (h[l] >= x) break;
        h[i] = h[l];
        i = l;
    }
    if (n) h[i] = x;
    return top;
}

/* merge the n symbols in c->sym (ids; negative never merge) in place with the heap; returns the new count, symbols
 * compacted to the front, and when keep_pos is set c->nx[k] holds the original index of surviving symbol k */
static int bpe_heap(ft_ctx *c, const ft_tok *t, int n, int keep_pos) {
    int32_t *sym = c->sym, *nx = c->nx, *pv = c->pv;
    if (c->heap_cap < (size_t)n * 2 + 8) {
        size_t nc = (size_t)n * 4 + 64;
        uint64_t *h = (uint64_t *)realloc(c->heap, nc * sizeof(uint64_t));
        if (!h) return -1;
        c->heap = h;
        c->heap_cap = nc;
    }
    size_t hn = 0;
    for (int i = 0; i < n; i++) { nx[i] = i + 1 < n ? i + 1 : -1; pv[i] = i - 1; }
    for (int i = 0; i + 1 < n; i++) {
        const mslot *m = mfind(t, sym[i], sym[i + 1]);
        if (m) heap_push(c, &hn, ((uint64_t)m->rank << 32) | (uint32_t)i);
    }
    while (hn) {
        uint64_t e = heap_pop(c, &hn);
        int i = (int)(uint32_t)e;
        uint32_t rank = (uint32_t)(e >> 32);
        if (sym[i] == -1) continue;
        int j = nx[i];
        if (j < 0 || sym[j] == -1) continue;
        const mslot *m = mfind(t, sym[i], sym[j]);
        if (!m || m->rank != rank) continue;
        sym[i] = (int32_t)m->res;
        sym[j] = -1;
        int k = nx[j];
        nx[i] = k;
        if (k >= 0) pv[k] = i;
        if (hn + 4 >= c->heap_cap) {
            size_t nc = c->heap_cap * 2;
            uint64_t *h = (uint64_t *)realloc(c->heap, nc * sizeof(uint64_t));
            if (!h) return -1;
            c->heap = h;
            c->heap_cap = nc;
        }
        if (pv[i] >= 0) {
            const mslot *q = mfind(t, sym[pv[i]], sym[i]);
            if (q) heap_push(c, &hn, ((uint64_t)q->rank << 32) | (uint32_t)pv[i]);
        }
        if (k >= 0) {
            const mslot *q = mfind(t, sym[i], sym[k]);
            if (q) heap_push(c, &hn, ((uint64_t)q->rank << 32) | (uint32_t)i);
        }
    }
    /* compact. nx is walked from 0; positions go to rk when keep_pos */
    int out = 0;
    int i = 0;
    while (i >= 0) {
        int nxt = nx[i];
        if (keep_pos) c->rk[out] = (uint32_t)i;
        sym[out++] = sym[i];
        i = nxt;
    }
    return out;
}

/* ------------------------------------------------------------------------------------------ memo cache */
static inline int cache_find(ft_ctx *c, uint64_t h, const uint8_t *p, size_t n, const int32_t **ids, int *nids) {
    uint32_t i = (uint32_t)h & (CACHE_SLOTS - 1);
    for (;;) {
        const cslot *s = &c->cslots[i];
        if (s->klen == 0) return 0;
        if (s->h == h && s->klen == n && eqbytes(c->ckeys + s->koff, p, n)) {
            *ids = c->cids + s->ioff;
            *nids = s->nids;
            return 1;
        }
        i = (i + 1) & (CACHE_SLOTS - 1);
    }
}
static void cache_add(ft_ctx *c, uint64_t h, const uint8_t *p, size_t n, const int32_t *ids, int nids) {
    if (n == 0 || n > 200 || nids > 60) return;
    if (c->c_count >= CACHE_SLOTS / 2 || c->c_keyn + n > CACHE_KEYPOOL || c->c_idn + (uint32_t)nids > CACHE_IDPOOL) {
        memset(c->cslots, 0, sizeof(cslot) * CACHE_SLOTS);
        c->c_count = c->c_keyn = c->c_idn = 0;
    }
    uint32_t i = (uint32_t)h & (CACHE_SLOTS - 1);
    while (c->cslots[i].klen) i = (i + 1) & (CACHE_SLOTS - 1);
    cslot *s = &c->cslots[i];
    s->h = h;
    s->koff = c->c_keyn;
    s->ioff = c->c_idn;
    s->klen = (uint16_t)n;
    s->nids = (uint16_t)nids;
    memcpy(c->ckeys + c->c_keyn, p, n);
    memcpy(c->cids + c->c_idn, ids, sizeof(int32_t) * (size_t)nids);
    c->c_keyn += (uint32_t)n;
    c->c_idn += (uint32_t)nids;
    c->c_count++;
}

/* ids of one pre-token (raw bytes) under byte-level BPE; appended to out */
static int piece_bpe(ft_ctx *c, const ft_tok *t, const uint8_t *p, size_t m, ivec *out) {
    uint64_t h = hash_bytes(p, m);
    const int32_t *hit;
    int nh;
    c->stat_pieces++;
    if (cache_find(c, h, p, m, &hit, &nh)) {
        c->stat_hits++;
        if (out->n + (size_t)nh > out->cap && ivec_reserve(out, out->n + (size_t)nh)) return -1;
        int32_t *d = out->v + out->n;
        for (int k = 0; k < nh; k++) d[k] = hit[k];
        out->n += (size_t)nh;
        return 0;
    }
    int32_t sm_buf[72];
    int32_t *sym;
    int n = (int)m;
    if (t->whole_lookup) {
        int32_t id = rfind(t, p, m);
        if (id >= 0) {
            if (ivec_push(out, id)) return -1;
            cache_add(c, h, p, m, &id, 1);
            return 0;
        }
    }
    if (m <= 64) {
        sym = sm_buf;
    } else {
        if (ctx_syms(c, m)) return -1;
        sym = c->sym;
    }
    for (size_t k = 0; k < m; k++) {
        int32_t id = t->byte_id[p[k]];
        if (id < 0) return -1;
        sym[k] = id;
    }
    if (m <= 64) {
        n = bpe_small(t, sym, n);
    } else {
        n = bpe_heap(c, t, n, 0);
        if (n < 0) return -1;
    }
    if (ivec_reserve(out, out->n + (size_t)n)) return -1;
    memcpy(out->v + out->n, sym, sizeof(int32_t) * (size_t)n);
    out->n += (size_t)n;
    cache_add(c, h, p, m, sym, n);
    return 0;
}

/* ------------------------------------------------------------------------------------------ pre-tokenizers */
static inline int is_nl(uint32_t c) { return c == '\n' || c == '\r'; }
static inline uint16_t F(uint32_t c) { return FLG(c); }
static inline uint32_t lc(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; } /* ASCII lower; see header */


/* A checkpoint is a byte position after a newline from which the pre-tokenizer restarts whatever follows: the pieces
 * before it do not depend on the text after it, and the pieces after it are those of the remaining text alone.
 * The newline must end a piece (no whitespace or newline run continues past it: only blanks, then a character that
 * is not whitespace and not "/", follow), and no special token may straddle it (need covers the longest). */
static void ckpt_try(ft_ctx *c, size_t e) {
    if (!c->ck_on) return;
    const uint32_t *cp = c->cp;
    size_t n = c->nchars;
    uint64_t abs_s = c->base_abs + c->off[e];
    if (abs_s < c->last_ck + g_ck_gap) return;
    size_t j = e;
    while (j < n && (cp[j] == ' ' || cp[j] == '\t')) j++;
    if (j >= n) return;
    uint32_t ch = cp[j];
    if (ch == '/' || (F(ch) & (F_PYSP | F_WSA | F_WSB))) return;
    uint64_t need = c->base_abs + c->off[j + 1];
    if (abs_s + c->ms > need) need = abs_s + c->ms;
    if (ckvec_push(c->ck, abs_s, need, c->out->n)) { c->err = -2; return; }
    c->last_ck = abs_s;
}

static inline int emit(ft_ctx *c, const ft_tok *t, size_t i, size_t e) {
    const uint8_t *p = c->base + c->off[i];
    size_t m = (size_t)c->off[e] - (size_t)c->off[i];
    if (piece_bpe(c, t, p, m, c->out)) return -1;
    if (c->cp[e - 1] == '\n') {
        ckpt_try(c, e);
        if (c->err) return -1;
    }
    return 0;
}

static inline int contr3(uint32_t a, uint32_t b) {
    a = lc(a); b = lc(b);
    return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l');
}
static inline int contr2(uint32_t a) { a = lc(a); return a == 's' || a == 't' || a == 'm' || a == 'd'; }

/* whitespace run starting at i (every cp[i..k) has a bit of mask): the end of its first piece (rules 5, 6, 7) */
static inline size_t ws_end(const uint32_t *cp, size_t i, size_t n, uint16_t mask) {
    size_t k = i;
    while (k < n && (F(cp[k]) & mask)) k++;
    size_t last = (size_t)-1;
    for (size_t q = i; q < k; q++) if (cp[q] == '\n' || cp[q] == '\r') last = q;
    if (last != (size_t)-1) return last + 1;
    if (k == n) return k;
    if (k - 1 > i) return k - 1;
    return k;
}

#define OTHER_QW(ch) (!(F(ch) & (F_PYSP | F_L | F_M | F_N)))

/* kindi/tokenizer.py pretoken (Qwen 3.5 and the qwen pre-tokenizers of Lightning) */
static int pt_qwen35(ft_ctx *c, const ft_tok *t, size_t n) {
    const uint32_t *cp = c->cp;
    size_t i = 0;
    while (i < n) {
        uint32_t ch = cp[i];
        uint16_t f = F(ch);
        if (ch == '\'' && i + 1 < n) {
            if (i + 2 < n && contr3(cp[i + 1], cp[i + 2])) { if (emit(c, t, i, i + 3)) return -1; i += 3; continue; }
            if (contr2(cp[i + 1])) { if (emit(c, t, i, i + 2)) return -1; i += 2; continue; }
        }
        size_t j = (size_t)-1;
        if (!(f & (F_L | F_N)) && !is_nl(ch) && i + 1 < n && (F(cp[i + 1]) & (F_L | F_M))) j = i + 1;
        else if (f & (F_L | F_M)) j = i;
        if (j != (size_t)-1) {
            size_t k = j;
            while (k < n && (F(cp[k]) & (F_L | F_M))) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        if (f & F_N) { if (emit(c, t, i, i + 1)) return -1; i++; continue; }
        j = (ch == ' ' && i + 1 < n && OTHER_QW(cp[i + 1])) ? i + 1 : i;
        if (OTHER_QW(cp[j])) {
            size_t k = j;
            while (k < n && OTHER_QW(cp[k])) k++;
            while (k < n && is_nl(cp[k])) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        if (f & F_PYSP) {
            size_t e = ws_end(cp, i, n, F_PYSP);
            if (emit(c, t, i, e)) return -1;
            i = e;
            continue;
        }
        if (emit(c, t, i, i + 1)) return -1;
        i++;
    }
    return 0;
}

#define OTHER_P3(ch) (!(F(ch) & (F_PYSP | F_L | F_N)))

/* kindi/bpe_tok.py pretoken over cp[s..n): ndig 0 = unlimited digit runs */
static int pt_p3(ft_ctx *c, const ft_tok *t, size_t s, size_t n, int ndig) {
    const uint32_t *cp = c->cp;
    size_t i = s;
    while (i < n) {
        uint32_t ch = cp[i];
        uint16_t f = F(ch);
        if (ch == '\'' && i + 1 < n) {
            if (i + 2 < n && contr3(cp[i + 1], cp[i + 2])) { if (emit(c, t, i, i + 3)) return -1; i += 3; continue; }
            if (contr2(cp[i + 1])) { if (emit(c, t, i, i + 2)) return -1; i += 2; continue; }
        }
        size_t j = (size_t)-1;
        if (f & F_L) j = i;
        else if (!(f & F_N) && !is_nl(ch) && i + 1 < n && (F(cp[i + 1]) & F_L)) j = i + 1;
        if (j != (size_t)-1) {
            size_t k = j;
            while (k < n && (F(cp[k]) & F_L)) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        if (f & F_N) {
            size_t k = i;
            while (k < n && (F(cp[k]) & F_N) && (ndig == 0 || k - i < (size_t)ndig)) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        j = (ch == ' ' && i + 1 < n && OTHER_P3(cp[i + 1])) ? i + 1 : i;
        if (OTHER_P3(cp[j])) {
            size_t k = j;
            while (k < n && OTHER_P3(cp[k])) k++;
            while (k < n && is_nl(cp[k])) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        if (f & F_PYSP) {
            size_t e = ws_end(cp, i, n, F_PYSP);
            if (emit(c, t, i, e)) return -1;
            i = e;
            continue;
        }
        if (emit(c, t, i, i + 1)) return -1;
        i++;
    }
    return 0;
}

static int pt_minicpm(ft_ctx *c, const ft_tok *t, size_t n) {
    const uint32_t *cp = c->cp;
    size_t i = 0, s = 0;
    while (i < n) {
        if (F(cp[i]) & F_N) {
            if (s < i && pt_p3(c, t, s, i, 0)) return -1;
            size_t k = i;
            while (k < n && (F(cp[k]) & F_N) && k - i < 3) k++;
            if (pt_p3(c, t, i, k, 0)) return -1;
            i = s = k;
        } else {
            i++;
        }
    }
    if (s < n && pt_p3(c, t, s, n, 0)) return -1;
    return 0;
}

/* kindi/dsv41_tokenizer.py: three isolated splits in sequence */
static inline int is_cjk(uint32_t o) {
    return (o >= 0x4E00 && o <= 0x9FA5) || (o >= 0x3040 && o <= 0x309F) || (o >= 0x30A0 && o <= 0x30FF);
}
static inline int ascii_punct(uint32_t o) {
    return (o >= 33 && o <= 47) || (o >= 58 && o <= 64) || (o >= 91 && o <= 96) || (o >= 123 && o <= 126);
}
static inline int ascii_alpha(uint32_t o) { return ((o | 32) >= 'a' && (o | 32) <= 'z') && o < 128; }
#define PS_(ch) (F(ch) & (F_P | F_S))
#define LM_(ch) (F(ch) & (F_L | F_M))

static size_t ds_match(const uint32_t *cp, int level, size_t i, size_t n) {
    uint32_t ch = cp[i];
    if (level == 0) {
        size_t j = i;
        while (j < n && j - i < 3 && (F(cp[j]) & F_N)) j++;
        return j;
    }
    if (level == 1) {
        size_t j = i;
        while (j < n && is_cjk(cp[j])) j++;
        return j;
    }
    if (ascii_punct(ch) && i + 1 < n && ascii_alpha(cp[i + 1])) {
        size_t j = i + 1;
        while (j < n && ascii_alpha(cp[j])) j++;
        return j;
    }
    size_t j = i;
    if (!is_nl(ch) && !(F(ch) & (F_L | F_M | F_P | F_S)) && i + 1 < n && LM_(cp[i + 1])) j = i + 1;
    if (LM_(cp[j])) {
        while (j < n && LM_(cp[j])) j++;
        return j;
    }
    j = (ch == ' ' && i + 1 < n && PS_(cp[i + 1])) ? i + 1 : i;
    if (j < n && PS_(cp[j])) {
        while (j < n && PS_(cp[j])) j++;
        while (j < n && is_nl(cp[j])) j++;
        return j;
    }
    if (F(ch) & F_WSA) return ws_end(cp, i, n, F_WSA);
    return (size_t)-1;
}
static int ds_split(ft_ctx *c, const ft_tok *t, int level, size_t s, size_t e) {
    if (level == 3) return emit(c, t, s, e);
    const uint32_t *cp = c->cp;
    size_t i = s, un = s;
    while (i < e) {
        size_t j = ds_match(cp, level, i, e);
        if (j != (size_t)-1 && j > i) {
            if (un < i && ds_split(c, t, level + 1, un, i)) return -1;
            if (ds_split(c, t, level + 1, i, j)) return -1;
            i = un = j;
        } else {
            i++;
        }
    }
    if (un < e) return ds_split(c, t, level + 1, un, e);
    return 0;
}

/* GPT-4o (kindi/inkling2_tokenizer.py) and pixtral (kindi/lightning_tokenizer.py) */
static inline int up_like(uint32_t ch, int pix) {
    return pix ? (F(ch) & (F_UP | F_M)) != 0 : ((F(ch) & (F_L | F_M)) && !(ch >= 'a' && ch <= 'z'));
}
static inline int lo_like(uint32_t ch, int pix) {
    return pix ? (F(ch) & (F_LO | F_M)) != 0 : ((F(ch) & (F_L | F_M)) && !(ch >= 'A' && ch <= 'Z'));
}
static size_t contraction(const uint32_t *cp, size_t e, size_t n) {
    if (e >= n || cp[e] != '\'' || e + 1 >= n) return e;
    uint32_t c1 = lc(cp[e + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return e + 2;
    if (e + 2 < n) {
        uint32_t c2 = lc(cp[e + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return e + 3;
    }
    return e;
}
static size_t alt1(const uint32_t *cp, size_t j, size_t n, int pix) {
    size_t u = j;
    while (u < n && up_like(cp[u], pix)) u++;
    for (size_t b = u + 1; b-- > j;) {
        if (b < n && lo_like(cp[b], pix)) {
            size_t e = b + 1;
            while (e < n && lo_like(cp[e], pix)) e++;
            return pix ? e : contraction(cp, e, n);
        }
    }
    return (size_t)-1;
}
static size_t alt2(const uint32_t *cp, size_t j, size_t n, int pix) {
    size_t u = j;
    while (u < n && up_like(cp[u], pix)) u++;
    if (u == j) return (size_t)-1;
    while (u < n && lo_like(cp[u], pix)) u++;
    return pix ? u : contraction(cp, u, n);
}
static int pt_cased(ft_ctx *c, const ft_tok *t, size_t n, int pix) {
    const uint32_t *cp = c->cp;
    uint16_t wsm = pix ? F_PYSP : F_WSB;
    size_t i = 0;
    while (i < n) {
        uint32_t ch = cp[i];
        uint16_t f = F(ch);
        int pre = !is_nl(ch) && !(f & (F_L | F_N));
        size_t e = (size_t)-1;
        for (int a = 1; a <= 2 && e == (size_t)-1; a++) {
            if (pre) {
                e = a == 1 ? alt1(cp, i + 1, n, pix) : alt2(cp, i + 1, n, pix);
            }
            if (e == (size_t)-1) e = a == 1 ? alt1(cp, i, n, pix) : alt2(cp, i, n, pix);
        }
        if (e != (size_t)-1) {
            if (emit(c, t, i, e)) return -1;
            i = e;
            continue;
        }
        if (f & F_N) {
            size_t k = i + 1;
            if (!pix) while (k < n && k - i < 3 && (F(cp[k]) & F_N)) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
#define OTHER_C(x) (!(F(x) & (wsm | F_L | F_N)))
        size_t j = (ch == ' ' && i + 1 < n && OTHER_C(cp[i + 1])) ? i + 1 : i;
        if (j < n && OTHER_C(cp[j])) {
            size_t k = j;
            while (k < n && OTHER_C(cp[k])) k++;
            while (k < n && (is_nl(cp[k]) || cp[k] == '/')) k++;
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
#undef OTHER_C
        if (f & wsm) {
            size_t k = ws_end(cp, i, n, wsm);
            if (emit(c, t, i, k)) return -1;
            i = k;
            continue;
        }
        if (emit(c, t, i, i + 1)) return -1;
        i++;
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------ Gemma 4 */
static int gemma_run(ft_ctx *c, const ft_tok *t, size_t i, size_t e) {
    const uint32_t *cp = c->cp;
    const uint8_t *p = c->base + c->off[i];
    size_t m = (size_t)c->off[e] - (size_t)c->off[i];
    ivec *out = c->out;
    uint64_t h = hash_bytes(p, m);
    const int32_t *hit;
    int nh;
    c->stat_pieces++;
    if (cache_find(c, h, p, m, &hit, &nh)) {
        c->stat_hits++;
        if (ivec_reserve(out, out->n + (size_t)nh)) return -1;
        memcpy(out->v + out->n, hit, sizeof(int32_t) * (size_t)nh);
        out->n += (size_t)nh;
        return 0;
    }
    size_t start_n = out->n;
    if (cp[i] == '\n') {
        int32_t id = vfind(t, p, m);
        if (id >= 0) {
            if (ivec_push(out, id)) return -1;
            goto done;
        }
    }
    {
        size_t n = e - i;
        if (ctx_syms(c, n)) return -1;
        int32_t *sym = c->sym;
        for (size_t k = 0; k < n; k++) {
            uint32_t ch = cp[i + k];
            uint8_t u[4];
            size_t l;
            if (ch == ' ') ch = 0x2581;
            if (ch < 0x80) { u[0] = (uint8_t)ch; l = 1; }
            else if (ch < 0x800) { u[0] = (uint8_t)(0xC0 | (ch >> 6)); u[1] = (uint8_t)(0x80 | (ch & 0x3F)); l = 2; }
            else if (ch < 0x10000) { u[0] = (uint8_t)(0xE0 | (ch >> 12)); u[1] = (uint8_t)(0x80 | ((ch >> 6) & 0x3F)); u[2] = (uint8_t)(0x80 | (ch & 0x3F)); l = 3; }
            else { u[0] = (uint8_t)(0xF0 | (ch >> 18)); u[1] = (uint8_t)(0x80 | ((ch >> 12) & 0x3F)); u[2] = (uint8_t)(0x80 | ((ch >> 6) & 0x3F)); u[3] = (uint8_t)(0x80 | (ch & 0x3F)); l = 4; }
            int32_t id = vfind(t, u, l);
            sym[k] = id >= 0 ? id : -(int32_t)ch - 2;
        }
        int ns;
        if (n <= 64) ns = bpe_small(t, sym, (int)n);
        else { ns = bpe_heap(c, t, (int)n, 0); if (ns < 0) return -1; }
        for (int k = 0; k < ns; k++) {
            int32_t id = sym[k];
            if (id >= 0) { if (ivec_push(out, id)) return -1; continue; }
            uint32_t ch = (uint32_t)(-id - 2);
            uint8_t u[4];
            size_t l;
            if (ch < 0x80) { u[0] = (uint8_t)ch; l = 1; }
            else if (ch < 0x800) { u[0] = (uint8_t)(0xC0 | (ch >> 6)); u[1] = (uint8_t)(0x80 | (ch & 0x3F)); l = 2; }
            else if (ch < 0x10000) { u[0] = (uint8_t)(0xE0 | (ch >> 12)); u[1] = (uint8_t)(0x80 | ((ch >> 6) & 0x3F)); u[2] = (uint8_t)(0x80 | (ch & 0x3F)); l = 3; }
            else { u[0] = (uint8_t)(0xF0 | (ch >> 18)); u[1] = (uint8_t)(0x80 | ((ch >> 12) & 0x3F)); u[2] = (uint8_t)(0x80 | ((ch >> 6) & 0x3F)); u[3] = (uint8_t)(0x80 | (ch & 0x3F)); l = 4; }
            for (size_t b = 0; b < l; b++) {
                int32_t bt = t->byte_id[u[b]];
                if (bt >= 0 && ivec_push(out, bt)) return -1;
            }
        }
    }
done:
    cache_add(c, h, p, m, out->v + start_n, (int)(out->n - start_n));
    return 0;
}

static int pt_gemma(ft_ctx *c, const ft_tok *t, size_t n) {
    const uint32_t *cp = c->cp;
    size_t i = 0;
    while (i < n) {
        size_t e = i;
        if (cp[i] == '\n') { while (e < n && cp[e] == '\n') e++; }
        else { while (e < n && cp[e] != '\n') e++; }
        if (gemma_run(c, t, i, e)) return -1;
        if (cp[e - 1] == '\n' && e < n && c->ck_on) {
            uint64_t abs_s = c->base_abs + c->off[e];
            if (abs_s >= c->last_ck + g_ck_gap) {
                uint64_t need = c->base_abs + c->off[e + 1];
                if (abs_s + c->ms > need) need = abs_s + c->ms;
                if (ckvec_push(c->ck, abs_s, need, c->out->n)) return -1;
                c->last_ck = abs_s;
            }
        }
        i = e;
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------ SentencePiece */
typedef struct { float ns; uint32_t a, m, b; } sent;
static inline int sent_lt(const sent *x, const sent *y) {
    if (x->ns != y->ns) return x->ns < y->ns;
    if (x->a != y->a) return x->a < y->a;
    if (x->m != y->m) return x->m < y->m;
    return x->b < y->b;
}
typedef struct { sent *v; size_t n, cap; } sheap;
static int sh_push(sheap *h, sent x) {
    if (h->n == h->cap) {
        size_t nc = h->cap ? h->cap * 2 : 1024;
        sent *p = (sent *)realloc(h->v, nc * sizeof(sent));
        if (!p) return -1;
        h->v = p;
        h->cap = nc;
    }
    size_t i = h->n++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!sent_lt(&x, &h->v[p])) break;
        h->v[i] = h->v[p];
        i = p;
    }
    h->v[i] = x;
    return 0;
}
static sent sh_pop(sheap *h) {
    sent top = h->v[0], x = h->v[--h->n];
    size_t i = 0, n = h->n;
    for (;;) {
        size_t l = 2 * i + 1;
        if (l >= n) break;
        if (l + 1 < n && sent_lt(&h->v[l + 1], &h->v[l])) l++;
        if (!sent_lt(&h->v[l], &x)) break;
        h->v[i] = h->v[l];
        i = l;
    }
    if (n) h->v[i] = x;
    return top;
}

/* kindi/spm.py _spm over cp[0..n) of the fragment buffer c->base (spaces already U+2581) */
static int joinable(const ft_tok *t, uint32_t a, uint32_t b);

/* merge the characters [lo, hi) as one part; hp is a heap whose storage is reused */
static int spm_part(ft_ctx *c, const ft_tok *t, size_t lo, size_t hi, sheap *hp) {
    int32_t *end = c->nx, *start = c->pv;
    const uint8_t *buf = c->base;
    const uint32_t *off = c->off;
#define SPAN(a, b) vlookup_span(t, buf + off[a], (size_t)off[b] - (size_t)off[a])
    hp->n = 0;
    for (size_t a = lo; a + 1 < hi; a++) {
        int32_t id = vlookup_span(t, buf + off[a], (size_t)off[a + 2] - (size_t)off[a]);
        if (id >= 0) {
            sent x = {-t->scores[id], (uint32_t)a, (uint32_t)(a + 1), (uint32_t)(a + 2)};
            if (sh_push(hp, x)) return -1;
        }
    }
    while (hp->n) {
        sent e = sh_pop(hp);
        uint32_t a = e.a, m = e.m, b = e.b;
        if (end[a] != (int32_t)m || end[m] != (int32_t)b) continue;
        end[a] = (int32_t)b;
        end[m] = -1;
        start[b] = (int32_t)a;
        if (a > lo) {
            int32_t left = start[a];
            int32_t id = SPAN((uint32_t)left, b);
            if (id >= 0) {
                sent x = {-t->scores[id], (uint32_t)left, a, b};
                if (sh_push(hp, x)) return -1;
            }
        }
        if (b < hi) {
            int32_t right = end[b];
            int32_t id = SPAN(a, (uint32_t)right);
            if (id >= 0) {
                sent x = {-t->scores[id], a, b, (uint32_t)right};
                if (sh_push(hp, x)) return -1;
            }
        }
    }
    size_t a = lo;
    while (a < hi) {
        size_t b = (size_t)end[a];
        int32_t id = SPAN(a, b);
        if (id >= 0) {
            if (ivec_push(c->out, id)) return -1;
        } else {
            for (uint32_t k = off[a]; k < off[b]; k++) {
                int32_t bt = t->byte_id[buf[k]];
                if (bt < 0) return -1; /* Python raises KeyError: let it */
                if (ivec_push(c->out, bt)) return -1;
            }
        }
        a = b;
    }
#undef SPAN
    return 0;
}

/* Two neighbouring characters that no vocabulary piece contains side by side can never end up in one piece, so no
 * merge crosses between them. The text splits there into parts; inside a part the pops happen in the same relative
 * order as in the whole text (the order is by score, then position), so each part merges alone with the same result,
 * with a small heap instead of one over the whole text. */
static int spm_fragment(ft_ctx *c, const ft_tok *t, size_t n) {
    if (!n) return 0;
    if (ctx_syms(c, n + 1)) return -1;
    int32_t *end = c->nx, *start = c->pv;
    for (size_t a = 0; a < n; a++) end[a] = (int32_t)(a + 1);
    for (size_t b = 0; b <= n; b++) start[b] = (int32_t)b - 1;
    sheap hp = {0, 0, 0};
    const uint32_t *cp = c->cp;
    size_t lo = 0;
    int rc = 0;
    for (size_t i = 1; i <= n && !rc; i++) {
        if (i == n || !joinable(t, cp[i - 1], cp[i])) {
            if (i - lo == 1) {
                /* one character: a vocabulary piece or its bytes */
                const uint8_t *buf = c->base;
                const uint32_t *off = c->off;
                int32_t id = vlookup_span(t, buf + off[lo], (size_t)off[i] - (size_t)off[lo]);
                if (id >= 0) rc = ivec_push(c->out, id);
                else for (uint32_t k = off[lo]; k < off[i] && !rc; k++) {
                    int32_t bt = t->byte_id[buf[k]];
                    if (bt < 0) { rc = -1; break; }
                    rc = ivec_push(c->out, bt);
                }
            } else {
                rc = spm_part(c, t, lo, i, &hp);
            }
            lo = i;
        }
    }
    free(hp.v);
    return rc;
}

/* ------------------------------------------------------------------------------------------ driver */
typedef struct { uint64_t s, e, need; int kind; int32_t id; } reg;
typedef struct { reg r; ivec ids; ckvec ck; int err; } task;

static int joinable(const ft_tok *t, uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 32) | b | (1ull << 63);
    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 20 & t->jmask;
    while (t->jtab[h]) {
        if (t->jtab[h] == key) return 1;
        h = (h + 1) & t->jmask;
    }
    return 0;
}

static int utf8_cp_at(const uint8_t *text, size_t j, size_t e, uint32_t *ch) {
    return utf8_decode_one(text + j, e - j, ch);
}

/* the first checkpoint at or after `from` inside [from, seg_e), or seg_e; *need is the byte the decision reads to */
static size_t find_safe(const ft_tok *t, const uint8_t *text, size_t from, size_t seg_e, uint64_t *need) {
    size_t q = from;
    while (q < seg_e) {
        const uint8_t *nl = (const uint8_t *)memchr(text + q, '\n', seg_e - q);
        if (!nl) return seg_e;
        size_t S = (size_t)(nl - text) + 1;
        if (S >= seg_e) return seg_e;
        if (t->family == FAM_GEMMA) {
            if (text[S] != '\n') { *need = S + 1; return S; }
            q = S;
            continue;
        }
        if (t->family == FAM_SPM) {
            uint32_t ch;
            int l = utf8_cp_at(text, S, seg_e, &ch);
            if (l && !joinable(t, '\n', ch == ' ' ? 0x2581u : ch)) { *need = S + (size_t)l; return S; }
            q = S;
            continue;
        }
        size_t j = S;
        while (j < seg_e && (text[j] == ' ' || text[j] == '\t')) j++;
        if (j >= seg_e) return seg_e;
        uint32_t ch;
        int l = utf8_cp_at(text, j, seg_e, &ch);
        if (!l || ch == '/' || (F(ch) & (F_PYSP | F_WSA | F_WSB))) { q = S; continue; }
        *need = j + (size_t)l;
        return S;
    }
    return seg_e;
}

static int run_plain(ft_tok *t, ft_ctx *c, const uint8_t *text, task *tk, int want_ck, int first) {
    uint64_t s = tk->r.s, e = tk->r.e;
    c->out = &tk->ids;
    c->ck = &tk->ck;
    c->err = 0;
    c->ms = (uint64_t)t->max_special;
    long n;
    if (t->family == FAM_SPM) {
        size_t len = (size_t)(e - s), extra = t->space_prefix && first ? 3 : 0;
        size_t need = len * 3 + extra + 8;
        if (need > c->tmp_cap) {
            uint8_t *p = (uint8_t *)realloc(c->tmp, need);
            if (!p) return -1;
            c->tmp = p;
            c->tmp_cap = need;
        }
        size_t m = 0;
        if (t->space_prefix && first) { c->tmp[m++] = 0xE2; c->tmp[m++] = 0x96; c->tmp[m++] = 0x81; }
        for (size_t k = 0; k < len; k++) {
            uint8_t b = text[s + k];
            if (b == ' ') { c->tmp[m++] = 0xE2; c->tmp[m++] = 0x96; c->tmp[m++] = 0x81; }
            else c->tmp[m++] = b;
        }
        c->base = c->tmp;
        c->base_abs = 0;
        c->ck_on = 0;
        n = decode_region(c, c->tmp, m);
        if (n < 0) return -1;
        c->nchars = (size_t)n;
        return spm_fragment(c, t, (size_t)n);
    }
    c->base = text + s;
    c->base_abs = s;
    c->ck_on = want_ck;
    c->last_ck = s;
    n = decode_region(c, text + s, (size_t)(e - s));
    if (n < 0) return -1;
    c->nchars = (size_t)n;
    if (!n) return 0;
    int rc;
    switch (t->family) {
    case FAM_QWEN35: rc = pt_qwen35(c, t, (size_t)n); break;
    case FAM_P3: rc = t->digit_split ? pt_minicpm(c, t, (size_t)n) : pt_p3(c, t, 0, (size_t)n, t->ndig); break;
    case FAM_DSV41: rc = ds_split(c, t, 0, 0, (size_t)n); break;
    case FAM_GPT4O: rc = pt_cased(c, t, (size_t)n, 0); break;
    case FAM_PIXTRAL: rc = pt_cased(c, t, (size_t)n, 1); break;
    case FAM_GEMMA: rc = pt_gemma(c, t, (size_t)n); break;
    default: rc = -1;
    }
    if (rc == 0 && c->err) rc = c->err;
    return rc;
}

typedef struct {
    ft_tok *t;
    const uint8_t *text;
    task *tasks;
    size_t ntasks, next;
    ft_mutex_t mu;
    int want_ck, err, no_prefix;
} pool;

static void pool_work(pool *pl) {
    ft_ctx *c = ctx_get(pl->t);
    if (!c) { ft_mutex_lock(&pl->mu); pl->err = -2; ft_mutex_unlock(&pl->mu); return; }
    for (;;) {
        ft_mutex_lock(&pl->mu);
        size_t i = pl->next < pl->ntasks && !pl->err ? pl->next++ : (size_t)-1;
        ft_mutex_unlock(&pl->mu);
        if (i == (size_t)-1) break;
        task *tk = &pl->tasks[i];
        if (tk->r.kind == 0) {
            if (run_plain(pl->t, c, pl->text, tk, pl->want_ck, tk->r.need == 0 && !(pl->no_prefix && tk->r.s == 0))) {
                tk->err = 1;
                ft_mutex_lock(&pl->mu);
                pl->err = -1;
                ft_mutex_unlock(&pl->mu);
            }
        }
    }
    ctx_put(pl->t, c);
}
static FT_THREAD_RET pool_thread(void *arg) {
    pool_work((pool *)arg);
    return FT_THREAD_OK;
}

typedef struct { int32_t *ids; int64_t n; ckpt *ck; int64_t nck; } ft_result;

FT_EXPORT void ft_result_free(ft_result *r) {
    free(r->ids);
    free(r->ck);
    r->ids = NULL;
    r->ck = NULL;
    r->n = r->nck = 0;
}

/* Encode text. bos < 0: none. special: split on the special tokens first. nthreads <= 0: the tokenizer's default.
 * Returns 0, or a negative code: the caller falls back to the Python tokenizer. */
#define CK_INTERNAL (1ull << 63) /* the checkpoint is inside a SentencePiece fragment: no prefix space after it */
FT_EXPORT int ft_encode(ft_tok *t, const uint8_t *text, int64_t len64, int32_t bos, int flags, int nthreads,
                        int want_ck, ft_result *res) {
    size_t len = (size_t)len64;
    int special = flags & 1, no_prefix = (flags & 2) != 0;
    memset(res, 0, sizeof(*res));
    int rc = 0;
    reg *regs = NULL;
    size_t nreg = 0, capreg = 0;
    task *tasks = NULL;
#define PUSHREG(S, E, NEED, KIND, ID)                                                                              \
    do {                                                                                                          \
        if (nreg == capreg) {                                                                                     \
            capreg = capreg ? capreg * 2 : 64;                                                                    \
            reg *np = (reg *)realloc(regs, capreg * sizeof(reg));                                                 \
            if (!np) { rc = -2; goto fail; }                                                                      \
            regs = np;                                                                                            \
        }                                                                                                         \
        regs[nreg].s = (S); regs[nreg].e = (E); regs[nreg].need = (NEED); regs[nreg].kind = (KIND);               \
        regs[nreg].id = (ID);                                                                                     \
        nreg++;                                                                                                   \
    } while (0)
    int nt = nthreads > 0 ? nthreads : t->threads;
    /* 1: special-token segments */
    size_t pos = 0, seg_start = 0;
    size_t nseg_start = 0;
    (void)nseg_start;
    /* plain segments: [a, b) pairs and specials */
    typedef struct { size_t a, b; int32_t id; int kind; } segment;
    segment *segs = NULL;
    size_t nseg = 0, capseg = 0;
#define PUSHSEG(A, B, KIND, ID)                                                                                    \
    do {                                                                                                          \
        if (nseg == capseg) {                                                                                     \
            capseg = capseg ? capseg * 2 : 64;                                                                    \
            segment *np = (segment *)realloc(segs, capseg * sizeof(segment));                                     \
            if (!np) { rc = -2; goto fail; }                                                                      \
            segs = np;                                                                                            \
        }                                                                                                         \
        segs[nseg].a = (A); segs[nseg].b = (B); segs[nseg].kind = (KIND); segs[nseg].id = (ID);                   \
        nseg++;                                                                                                   \
    } while (0)
    if (special && t->n_first) {
        while (pos < len) {
            size_t k = find_set(text + pos, len - pos, t->first_set, t->n_first, t->first_list);
            if (k >= len - pos) break;
            size_t p = pos + k;
            int32_t node = 0, best = -1;
            size_t bl = 0, q = p;
            while (q < len) {
                int32_t c = t->trie[node].child, f = -1;
                while (c >= 0) { if (t->trie[c].ch == text[q]) { f = c; break; } c = t->trie[c].sib; }
                if (f < 0) break;
                node = f;
                q++;
                if (t->trie[node].tid >= 0) { best = t->trie[node].tid; bl = q - p; }
            }
            if (best >= 0) {
                if (p > seg_start) PUSHSEG(seg_start, p, 0, 0);
                PUSHSEG(p, p + bl, 1, best);
                pos = seg_start = p + bl;
            } else {
                pos = p + 1;
            }
        }
    }
    if (seg_start < len || (len == 0 && t->family == FAM_SPM)) PUSHSEG(seg_start, len, 0, 0); /* SPM: the prefix space of "" */
    /* 2: regions */
    size_t plain_total = 0;
    for (size_t i = 0; i < nseg; i++) if (segs[i].kind == 0) plain_total += segs[i].b - segs[i].a;
    int par = nt > 1 && plain_total >= t->par_min;
    size_t target = t->family == FAM_SPM ? g_spm_target : (1u << 20);
    if (par) {
        target = plain_total / ((size_t)nt * 8);
        if (target < g_min_target) target = g_min_target;
        if (target > (1u << 20)) target = 1u << 20;
        if (t->family == FAM_SPM && target > g_spm_target) target = g_spm_target;
    }
    for (size_t i = 0; i < nseg; i++) {
        if (segs[i].kind == 1) { PUSHREG(segs[i].a, segs[i].b, 0, 1, segs[i].id); continue; }
        size_t a = segs[i].a, b = segs[i].b, cur = a;
        uint64_t need = 0;
        while (b - cur > target + target / 2) {
            uint64_t nd = 0;
            size_t S = find_safe(t, text, cur + target, b, &nd);
            if (S >= b) break;
            PUSHREG(cur, S, need, 0, 0);
            cur = S;
            need = nd;
        }
        PUSHREG(cur, b, need, 0, 0);
    }
    /* 3: run */
    tasks = (task *)calloc(nreg ? nreg : 1, sizeof(task));
    if (!tasks) { rc = -2; goto fail; }
    for (size_t i = 0; i < nreg; i++) {
        tasks[i].r = regs[i];
        if (regs[i].kind == 0) {
            size_t cap = (size_t)(regs[i].e - regs[i].s) / 3 + 16;
            if (ivec_reserve(&tasks[i].ids, cap)) { rc = -2; goto fail; }
        }
    }
    {
        pool pl;
        pl.t = t; pl.text = text; pl.tasks = tasks; pl.ntasks = nreg; pl.next = 0; pl.want_ck = want_ck; pl.err = 0;
        pl.no_prefix = no_prefix;
        ft_mutex_init(&pl.mu);
        int nw = par ? (nt < (int)nreg ? nt : (int)nreg) : 1;
        ft_thread_t th[64];
        int started = 0;
        if (nw > 64) nw = 64;
        for (int w = 1; w < nw; w++) {
            if (ft_thread_start(&th[started], pool_thread, &pl) == 0) started++;
        }
        pool_work(&pl);
        for (int w = 0; w < started; w++) ft_thread_join(th[w]);
        ft_mutex_destroy(&pl.mu);
        if (pl.err) { rc = pl.err; goto fail; }
    }
    /* 4: assemble */
    {
        size_t total = bos >= 0 ? 1 : 0, nck = 0;
        for (size_t i = 0; i < nreg; i++) {
            total += tasks[i].r.kind == 1 ? 1 : tasks[i].ids.n;
            nck += tasks[i].ck.n + 1;
        }
        res->ids = (int32_t *)malloc(sizeof(int32_t) * (total ? total : 1));
        res->ck = want_ck ? (ckpt *)malloc(sizeof(ckpt) * (nck ? nck : 1)) : NULL;
        if (!res->ids || (want_ck && !res->ck)) { rc = -2; goto fail; }
        size_t w = 0;
        if (bos >= 0) res->ids[w++] = bos;
        for (size_t i = 0; i < nreg; i++) {
            task *tk = &tasks[i];
            if (want_ck && tk->r.kind == 0 && tk->r.s > 0 && tk->r.need) {
                uint64_t need = tk->r.need;
                if (tk->r.s + (uint64_t)t->max_special > need) need = tk->r.s + (uint64_t)t->max_special;
                res->ck[res->nck].off = tk->r.s; res->ck[res->nck].need = need;
                res->ck[res->nck].count = w | (t->family == FAM_SPM ? CK_INTERNAL : 0);
                res->nck++;
            }
            if (tk->r.kind == 1) {
                res->ids[w++] = tk->r.id;
                if (want_ck && tk->r.e < len) {
                    res->ck[res->nck].off = tk->r.e;
                    res->ck[res->nck].need = tk->r.e + (uint64_t)t->max_special;
                    res->ck[res->nck].count = w;
                    res->nck++;
                }
                continue;
            }
            for (size_t k = 0; k < tk->ck.n; k++) {
                res->ck[res->nck] = tk->ck.v[k];
                res->ck[res->nck].count += w;
                res->nck++;
            }
            if (tk->ids.n) memcpy(res->ids + w, tk->ids.v, sizeof(int32_t) * tk->ids.n);
            w += tk->ids.n;
        }
        res->n = (int64_t)w;
    }
    for (size_t i = 0; i < nreg; i++) { free(tasks[i].ids.v); free(tasks[i].ck.v); }
    free(tasks); free(regs); free(segs);
    return 0;
fail:
    if (tasks) for (size_t i = 0; i < nreg; i++) { free(tasks[i].ids.v); free(tasks[i].ck.v); }
    free(tasks); free(regs); free(segs);
    ft_result_free(res);
    return rc ? rc : -1;
#undef PUSHREG
#undef PUSHSEG
}

FT_EXPORT int64_t ft_common_prefix(const uint8_t *a, int64_t an, const uint8_t *b, int64_t bn) {
    size_t n = (size_t)(an < bn ? an : bn), i = 0;
    while (i + 8 <= n) {
        uint64_t x, y;
        memcpy(&x, a + i, 8);
        memcpy(&y, b + i, 8);
        if (x != y) break;
        i += 8;
    }
    while (i < n && a[i] == b[i]) i++;
    return (int64_t)i;
}

FT_EXPORT void ft_stats(ft_tok *t, uint64_t *pieces, uint64_t *hits) {
    uint64_t p = 0, h = 0;
    ft_mutex_lock(&t->lock);
    for (ft_ctx *c = t->free_ctx; c; c = c->next_free) { p += c->stat_pieces; h += c->stat_hits; }
    ft_mutex_unlock(&t->lock);
    *pieces = p;
    *hits = h;
}

FT_EXPORT const char *ft_isa_name(void) {
    simd_pick();
    return g_simd == 2 ? "avx2" : (g_simd == 1 ? (
#if defined(FT_NEON)
        "neon"
#else
        "sse2"
#endif
        ) : "scalar");
}
