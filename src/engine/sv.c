// Blockwise statevector engine for CCS core circuits (Phase 2), after Methods F of arXiv:2612.17283.
//
// State: N = 2^q amplitudes in blocks of 32 (the 5 lowest qubits). Storage is either complex float32
// (mode 0, 8 bytes/amp) or INT8 real/imag with one float32 scale per block (mode 1, 2.125 bytes/amp).
// A program is a list of ops. Ops are grouped into passes; each pass sweeps the state once in tiles of
// 32 * 2^|H| amplitudes, where H holds at most HB "high" qubits touched by non-diagonal gates in the
// group. Diagonal ops (ZZ phases, Z rotations, controlled ancilla blocks) work on any qubit, because
// every amplitude's full index is known inside a tile. Threads split the tiles (pthreads).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <Accelerate/Accelerate.h>

#define LB 5            // low bits per block
#define HBMAX 14        // max high bits per pass (runtime setting sv_set_hb)
static int HB = 6;
void sv_set_hb(int h) { HB = h < 0 ? 0 : (h > HBMAX ? HBMAX : h); }
static int LC = 10;      // contiguous low bits always local in a tile (>= LB)
void sv_set_lc(int c) { LC = c < LB ? LB : (c > 20 ? 20 : c); }
#define MAXG 4096        // max ops per pass

typedef struct { int type, a, b, k; double p[64]; } op_t;
// type 0: 1q unitary on a: p = re00 im00 re01 im01 re10 im10 re11 im11
// type 1: exp(-i g Za Zb), p[0] = g
// type 2: exp(-i t Za),    p[0] = t
// type 3: controlled block on low bits 0..k-1 (k <= 2): if bit a == 0 apply E0 else E1 (dim 2^k each),
//         p = E0 (re,im row-major) then E1
// type 4: Z on a (sign flip)

typedef struct {
    int q, mode, nthreads;
    uint64_t N;
    float *fp;      // mode 0: 2N floats
    int8_t *i8;     // mode 1: 2N int8
    float *sc;      // mode 1: N/32 scales
} sv_t;

static int is_diag(const op_t *o) { return o->type != 0; }

sv_t *sv_create(int q, int mode, int nthreads) {
    if (q < LB) return NULL;
    sv_t *s = calloc(1, sizeof(sv_t));
    s->q = q; s->mode = mode; s->nthreads = nthreads > 0 ? nthreads : 1;
    s->N = 1ULL << q;
    if (mode == 0) s->fp = calloc(2 * s->N, sizeof(float));
    else { s->i8 = calloc(2 * s->N, 1); s->sc = calloc(s->N >> LB, sizeof(float)); }
    if ((mode == 0 && !s->fp) || (mode == 1 && (!s->i8 || !s->sc))) { free(s->fp); free(s->i8); free(s->sc); free(s); return NULL; }
    return s;
}

void sv_free(sv_t *s) { if (!s) return; free(s->fp); free(s->i8); free(s->sc); free(s); }

void sv_reset(sv_t *s) {
    if (s->mode == 0) { memset(s->fp, 0, 2 * s->N * sizeof(float)); s->fp[0] = 1.0f; }
    else { memset(s->i8, 0, 2 * s->N); memset(s->sc, 0, (s->N >> LB) * sizeof(float)); s->i8[0] = 127; s->sc[0] = 1.0f / 127; }
}

// ---------------------------------------------------------------- pass execution
typedef struct {
    sv_t *s; const op_t *ops; int nops;
    int nh, lc; int hb[HBMAX];          // high qubits in this pass
    int nother; int other[64];   // remaining bits (tile index bits)
    uint64_t t0, t1;             // tile range
    uint64_t *next; uint64_t chunk;  // shared work counter (dynamic scheduling)
} job_t;

static inline uint64_t deposit(uint64_t t, const int *bits, int nb) {
    uint64_t g = 0;
    for (int i = 0; i < nb; i++) g |= ((t >> i) & 1ULL) << bits[i];
    return g;
}

static void load_block(sv_t *s, uint64_t blk, float *dst) {
    if (s->mode == 0) { memcpy(dst, s->fp + 2 * (blk << LB), 64 * sizeof(float)); return; }
    float c = s->sc[blk]; const int8_t *src = s->i8 + 2 * (blk << LB);
    for (int i = 0; i < 64; i++) dst[i] = c * (float)src[i];
}

static void store_block(sv_t *s, uint64_t blk, const float *src) {
    if (s->mode == 0) { memcpy(s->fp + 2 * (blk << LB), src, 64 * sizeof(float)); return; }
    float m = 0;
    for (int i = 0; i < 64; i++) { float v = fabsf(src[i]); if (v > m) m = v; }
    int8_t *dst = s->i8 + 2 * (blk << LB);
    if (m == 0) { memset(dst, 0, 64); s->sc[blk] = 0; return; }
    float c = m / 127.0f, inv = 127.0f / m;
    for (int i = 0; i < 64; i++) dst[i] = (int8_t)lrintf(src[i] * inv);
    s->sc[blk] = c;
}

// Tile buffers are split into real and imaginary arrays so the loops vectorize. A run of consecutive
// diagonal ops (ZZ phases, Z rotations, Z) is fused: their angles are summed per amplitude, then one
// vectorized sin/cos (Accelerate vvsincosf) applies the total phase. Z is exp(-i pi/2 Z) up to a global
// phase, which does not change any expectation value.
static void flush_phase(float *re, float *im, float *th, float *sn, float *cs, int T) {
    vvsincosf(sn, cs, th, &T);
    for (int l = 0; l < T; l++) {
        float xr = re[l], xi = im[l];
        re[l] = cs[l] * xr + sn[l] * xi;   // exp(-i th) = cos th - i sin th
        im[l] = cs[l] * xi - sn[l] * xr;
    }
}

// 1q gate on a low local bit (m = 1, 2, 4, 8): work in 16-amplitude chunks with lane coefficient
// tables, so the loop has a fixed shape the compiler vectorizes.
static inline void gate_low(float *restrict re, float *restrict im, int T, int m, const double *p) {
    float Ar[16], Ai[16], Br[16], Bi[16];
    for (int j = 0; j < 16; j++) {
        int bit = (j & m) != 0;
        Ar[j] = bit ? p[6] : p[0]; Ai[j] = bit ? p[7] : p[1];   // diagonal entry
        Br[j] = bit ? p[4] : p[2]; Bi[j] = bit ? p[5] : p[3];   // off-diagonal entry
    }
    for (int base = 0; base < T; base += 16) {
        float r[16], i[16], nr[16], ni[16];
        for (int j = 0; j < 16; j++) { r[j] = re[base + j]; i[j] = im[base + j]; }
        for (int j = 0; j < 16; j++) {
            int q2 = j ^ m;
            nr[j] = Ar[j] * r[j] - Ai[j] * i[j] + Br[j] * r[q2] - Bi[j] * i[q2];
            ni[j] = Ar[j] * i[j] + Ai[j] * r[j] + Br[j] * i[q2] + Bi[j] * r[q2];
        }
        for (int j = 0; j < 16; j++) { re[base + j] = nr[j]; im[base + j] = ni[j]; }
    }
}
#define GATE_LOW(M) case M: gate_low(re, im, T, M, o->p); break;

// add ang * (+1 if bit a xor bit b == 0 else -1) to th; la/lb local positions or -1 (then ca/cb constant)
static inline void acc_phase(float *restrict th, int T, float ang, int la, int lb, int ca, int cb) {
    if (la >= 0 && lb >= 0) {
        for (int l = 0; l < T; l++) th[l] += ang * (float)(1 - 2 * (((l >> la) ^ (l >> lb)) & 1));
    } else if (la >= 0 || lb >= 0) {
        int lx = la >= 0 ? la : lb; float sgn = (ca ^ cb) ? -ang : ang;
        for (int l = 0; l < T; l++) th[l] += sgn * (float)(1 - 2 * ((l >> lx) & 1));
    } else {
        float v = (ca ^ cb) ? -ang : ang;
        for (int l = 0; l < T; l++) th[l] += v;
    }
}

static void *run_tiles(void *arg) {
    job_t *J = arg; sv_t *s = J->s;
    int lc = J->lc, nl = lc + J->nh, T = 1 << nl, nsub = 1 << (lc - LB);
    float *re = malloc(T * sizeof(float)), *im = malloc(T * sizeof(float));
    float *th = malloc(T * sizeof(float)), *sn = malloc(T * sizeof(float)), *cs = malloc(T * sizeof(float));
    float blk[64];
    uint64_t *off = malloc(T * sizeof(uint64_t));
    for (int l = 0; l < T; l++) {
        uint64_t g = l & ((1 << lc) - 1);
        for (int i = 0; i < J->nh; i++) g |= ((uint64_t)((l >> (lc + i)) & 1)) << J->hb[i];
        off[l] = g;
    }
    int lpos[64];
    for (int i = 0; i < 64; i++) lpos[i] = -1;
    for (int i = 0; i < lc; i++) lpos[i] = i;
    for (int i = 0; i < J->nh; i++) lpos[J->hb[i]] = lc + i;
    for (;;) {
      uint64_t c0 = __atomic_fetch_add(J->next, J->chunk, __ATOMIC_RELAXED);
      if (c0 >= J->t1) break;
      uint64_t c1 = c0 + J->chunk < J->t1 ? c0 + J->chunk : J->t1;
      for (uint64_t t = c0; t < c1; t++) {
        uint64_t base = deposit(t, J->other, J->nother);
        for (int hblk = 0; hblk < (1 << J->nh); hblk++) {
          for (int sub = 0; sub < nsub; sub++) {
            int l0 = (hblk << lc) + (sub << LB);
            load_block(s, ((base | off[hblk << lc]) >> LB) + sub, blk);
            for (int i = 0; i < 32; i++) { re[l0 + i] = blk[2*i]; im[l0 + i] = blk[2*i+1]; }
          }
        }
        int pending = 0;
        for (int k = 0; k < J->nops; k++) {
            const op_t *o = &J->ops[k];
            if (o->type == 1 || o->type == 2 || o->type == 4) {
                if (!pending) { memset(th, 0, T * sizeof(float)); pending = 1; }
                float ang = o->type == 4 ? (float)M_PI_2 : (float)o->p[0];
                int a = o->a, b = o->type == 1 ? o->b : -1;
                int la = lpos[a], lb = b >= 0 ? lpos[b] : -1;
                int ca = la < 0 ? (int)((base >> a) & 1) : 0;
                int cb = (b >= 0 && lb < 0) ? (int)((base >> b) & 1) : 0;
                acc_phase(th, T, ang, la, lb, ca, cb);
                continue;
            }
            if (pending) { flush_phase(re, im, th, sn, cs, T); pending = 0; }
            if (o->type == 0) {
                int m = 1 << lpos[o->a];
                if (m <= 8) { switch (m) { GATE_LOW(1) GATE_LOW(2) GATE_LOW(4) GATE_LOW(8) } continue; }
                float a0 = o->p[0], a1 = o->p[1], b0 = o->p[2], b1 = o->p[3];
                float c0 = o->p[4], c1 = o->p[5], d0 = o->p[6], d1 = o->p[7];
                for (int blk0 = 0; blk0 < T; blk0 += 2 * m) {
                    float *xr = re + blk0, *xi = im + blk0, *yr = re + blk0 + m, *yi = im + blk0 + m;
                    for (int j = 0; j < m; j++) {
                        float pr = xr[j], pi = xi[j], qr = yr[j], qi = yi[j];
                        xr[j] = a0 * pr - a1 * pi + b0 * qr - b1 * qi;  xi[j] = a0 * pi + a1 * pr + b0 * qi + b1 * qr;
                        yr[j] = c0 * pr - c1 * pi + d0 * qr - d1 * qi;  yi[j] = c0 * pi + c1 * pr + d0 * qi + d1 * qr;
                    }
                }
            } else if (o->type == 3) {
                int d = 1 << o->k;
                int la = lpos[o->a];
                int ca = la < 0 ? (int)((base >> o->a) & 1) : 0;
                for (int l = 0; l < T; l += d) {          // ancillas occupy local bits 0..k-1
                    int za = la >= 0 ? (l >> la) & 1 : ca;
                    const double *E = o->p + za * 2 * d * d;
                    float inr[4], ini[4];
                    for (int j = 0; j < d; j++) { inr[j] = re[l + j]; ini[j] = im[l + j]; }
                    for (int i2 = 0; i2 < d; i2++) {
                        float r = 0, m2 = 0;
                        for (int j = 0; j < d; j++) {
                            float er = E[2*(i2*d+j)], ei = E[2*(i2*d+j)+1];
                            r += er * inr[j] - ei * ini[j]; m2 += er * ini[j] + ei * inr[j];
                        }
                        re[l + i2] = r; im[l + i2] = m2;
                    }
                }
            }
        }
        if (pending) flush_phase(re, im, th, sn, cs, T);
        for (int hblk = 0; hblk < (1 << J->nh); hblk++) {
          for (int sub = 0; sub < nsub; sub++) {
            int l0 = (hblk << lc) + (sub << LB);
            for (int i = 0; i < 32; i++) { blk[2*i] = re[l0 + i]; blk[2*i+1] = im[l0 + i]; }
            store_block(s, ((base | off[hblk << lc]) >> LB) + sub, blk);
          }
        }
      }
    }
    free(re); free(im); free(th); free(sn); free(cs); free(off);
    return NULL;
}

static void run_pass(sv_t *s, const op_t *ops, int nops, const int *hb, int nh, int lc) {
    job_t base = {0};
    base.s = s; base.ops = ops; base.nops = nops; base.nh = nh; base.lc = lc;
    for (int i = 0; i < nh; i++) base.hb[i] = hb[i];
    int used[64] = {0};
    for (int i = 0; i < lc; i++) used[i] = 1;
    for (int i = 0; i < nh; i++) used[hb[i]] = 1;
    for (int i = 0; i < s->q; i++) if (!used[i]) base.other[base.nother++] = i;
    uint64_t ntiles = 1ULL << base.nother;
    int nt = s->nthreads; if ((uint64_t)nt > ntiles) nt = (int)ntiles;
    pthread_t th[64]; job_t jobs[64];
    uint64_t next = 0;
    uint64_t chunk = ntiles / (8 * (uint64_t)nt); if (chunk < 1) chunk = 1;
    for (int i = 0; i < nt; i++) {
        jobs[i] = base;
        jobs[i].t0 = 0; jobs[i].t1 = ntiles; jobs[i].next = &next; jobs[i].chunk = chunk;
        pthread_create(&th[i], NULL, run_tiles, &jobs[i]);
    }
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
}

// Group ops into passes and run them. Returns the number of passes.
int sv_run(sv_t *s, const op_t *ops, int nops) {
    int start = 0, passes = 0;
    int lc = LC < s->q ? LC : s->q;
    while (start < nops) {
        int hb[HBMAX], nh = 0, end = start;
        while (end < nops && end - start < MAXG) {
            const op_t *o = &ops[end];
            if (!is_diag(o) && o->a >= lc) {
                int found = 0;
                for (int i = 0; i < nh; i++) if (hb[i] == o->a) found = 1;
                if (!found) { if (nh == HB || lc + nh >= s->q) break; hb[nh++] = o->a; }
            }
            end++;
        }
        run_pass(s, ops + start, end - start, hb, nh, lc);
        passes++; start = end;
    }
    return passes;
}

// <Z_p> (unnormalized, accumulated in double)
typedef struct { sv_t *s; int p; uint64_t b0, b1; double acc, nrm; } ez_t;
static void *ez_run(void *arg) {
    ez_t *E = arg; sv_t *s = E->s; float buf[64];
    double acc = 0, nrm = 0;
    for (uint64_t blk = E->b0; blk < E->b1; blk++) {
        load_block(s, blk, buf);
        for (int i = 0; i < 32; i++) {
            uint64_t g = (blk << LB) | i;
            double w = (double)buf[2*i] * buf[2*i] + (double)buf[2*i+1] * buf[2*i+1];
            acc += ((g >> E->p) & 1) ? -w : w; nrm += w;
        }
    }
    E->acc = acc; E->nrm = nrm; return NULL;
}

double sv_expect_z(sv_t *s, int p, double *norm) {
    uint64_t nb = s->N >> LB; int nt = s->nthreads; if ((uint64_t)nt > nb) nt = (int)nb;
    pthread_t th[64]; ez_t E[64];
    for (int i = 0; i < nt; i++) { E[i] = (ez_t){s, p, nb * i / nt, nb * (i + 1) / nt, 0, 0}; pthread_create(&th[i], NULL, ez_run, &E[i]); }
    double acc = 0, nrm = 0;
    for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); acc += E[i].acc; nrm += E[i].nrm; }
    if (norm) *norm = nrm;
    return acc;
}

int sv_op_size(void) { return (int)sizeof(op_t); }
