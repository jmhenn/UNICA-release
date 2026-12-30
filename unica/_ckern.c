/* The Taylor recurrence of unica/kernel.py (_loop), column by column, in fixed-point numbers of L limbs.
   Same recurrence, same truncation test as the
   Python code.  Differences: (1) compiled; (2) one column at a time, only the rows of its support, each column
   stops on its own; (3) the terms shrink like rho^k, so leading limbs are dropped as they become zero.
   Number: stride L+1, word 0 = sign (0 +, 1 -, 2 zero), then L limbs of the magnitude, value = m 2^-F.
   Compiled on first use by unica/compiled.py. */
#include <gmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __x86_64__
#include <x86intrin.h>
#else
static inline unsigned char _addcarry_u64(unsigned char c, uint64_t a, uint64_t b, unsigned long long *r)
{ unsigned __int128 t = (unsigned __int128)a + b + c; *r = (uint64_t)t; return (unsigned char)(t >> 64); }
static inline unsigned char _subborrow_u64(unsigned char c, uint64_t a, uint64_t b, unsigned long long *r)
{ unsigned __int128 t = (unsigned __int128)a - b - c; *r = (uint64_t)t; return (unsigned char)((t >> 64) & 1); }
#endif
typedef uint64_t u64; typedef unsigned __int128 u128;
#define AI static inline __attribute__((always_inline))
typedef struct {
  int n, m, ns, L, head, npol, nm, ng, real, taper, kcap; double prec;
  const int *nzp, *nzl; const u64 *gr, *gi;          /* coefficients of the states */
  const int *up, *prev, *pole, *order;               /* states: chain above, previous order */
  const u64 *ar, *ai, *br, *bi, *wr, *wi;            /* per pole */
  const int *op, *oi, *ok; const u64 *vr, *vi;       /* outputs: row, 1 if with a coefficient */
  const double *ref;                                 /* n x m: log2 of the largest term minus units */
  const uint8_t *sup; const double *start;           /* n x m support; log2 of the unit entry in units */
  const u64 *x0r, *x0i;                              /* n x m initial columns, or NULL: the unit matrix (m = n) */
  const int *grp; const u64 *mr, *mi;                /* weights [m][g][k] */
  double *order_out, *tlast; u64 *Sp, *Sm, *M; long *ops;
} Job;

AI void mulk(u64 *r, const u64 *x, const u64 *y, const int L) {
  if (L >= 6) { mpn_mul_n((mp_ptr)r, (mp_srcptr)x, (mp_srcptr)y, L); return; }
  u64 c = 0;
  for (int i = 0; i < L; i++) { u128 t = (u128)x[i] * y[0] + c; r[i] = (u64)t; c = t >> 64; }
  r[L] = c;
  for (int j = 1; j < L; j++) { c = 0;
    for (int i = 0; i < L; i++) { u128 t = (u128)x[i] * y[j] + r[i + j] + c; r[i + j] = (u64)t; c = t >> 64; }
    r[j + L] = c; }
}
AI void addn(u64 *a, const u64 *b, const int n, int neg) {
  unsigned char c = 0;
  if (!neg) for (int i = 0; i < n; i++) c = _addcarry_u64(c, a[i], b[i], (unsigned long long *)a + i);
  else for (int i = 0; i < n; i++) c = _subborrow_u64(c, a[i], b[i], (unsigned long long *)a + i);
}
/* acc (2L limbs, two's complement) += or -= c*y ; c points to its sign word, limbs from 1+s */
AI void mac(u64 *acc, const u64 *c, int s, const u64 *y, const int L, int neg) {
  if ((c[0] | y[0]) & 2) return;
  u64 t[2 * L]; mulk(t, c + 1 + s, y + 1, L); addn(acc, t, 2 * L, (int)(c[0] ^ y[0]) ^ neg);
}
/* y = round(acc 2^-F); returns 1 on overflow */
AI int rnd(u64 *y, u64 *acc, const int L, int F) {
  int neg = acc[2 * L - 1] >> 63; const int N = 2 * L;
  if (neg) { unsigned char c = 1; for (int i = 0; i < N; i++) c = _addcarry_u64(c, ~acc[i], 0, (unsigned long long *)acc + i); }
  int q = (F - 1) >> 6; unsigned char c = _addcarry_u64(0, acc[q], (u64)1 << ((F - 1) & 63), (unsigned long long *)acc + q);
  for (int i = q + 1; c && i < N; i++) c = _addcarry_u64(c, acc[i], 0, (unsigned long long *)acc + i);
  q = F >> 6; int b = F & 63; u64 nz = 0;
  for (int i = 0; i < L; i++) { u64 lo = acc[q + i], hi = q + i + 1 < N ? acc[q + i + 1] : 0; y[1 + i] = b ? (lo >> b) | (hi << (64 - b)) : lo; nz |= y[1 + i]; }
  u64 over = 0; if (q + L < N) { over = b ? acc[q + L] >> b : acc[q + L]; for (int i = q + L + 1; i < N; i++) over |= acc[i]; }
  y[0] = nz ? neg : 2; return over != 0;
}
AI int blen(const u64 *y, int L) { if (y[0] & 2) return 0; for (int i = L; i > 0; i--) if (y[i]) return 64 * i - __builtin_clzll(y[i]); return 0; }

typedef struct { int k, nact, nst, s, small, L; double prev, t; int *rows, *sts; u64 *Yr, *Yi, *Zr, *Zi, *Zpr, *Zpi, *wk; int *np, *nl, *ng_; long ops; } Col;

/* the orders k -> k+1 at L limbs, until the truncation (returns 1), until a limb can be dropped (0), or an error (<0) */
AI int stage(const Job *J, int j, Col *C, const int L) {
  const int n = J->n, L0 = J->L, s = L0 - L, F0 = 64 * L0 - J->head - 1, F = 64 * L - J->head - 1, st0 = L0 + 1, st = L + 1, real = J->real, nact = C->nact;
  const int N = 2 * L; int over = 0; long ops = 0;
  u64 *Yr = C->Yr, *Yi = C->Yi, *Zr = C->Zr, *Zi = C->Zi, *Zpr = C->Zpr, *Zpi = C->Zpi, *wk = C->wk;
  u64 *acr = calloc((size_t)n * N, 8), *aci = calloc((size_t)n * N, 8);
  int ret = -9;
  for (;;) {
    int k1 = C->k + 1;
    for (int p = 0; p < J->npol; p++) for (int c = 0; c < (real ? 1 : 2); c++) {
      const u64 *w = (c ? J->wi : J->wr) + (size_t)p * st0; u64 *o = wk + (2 * p + c) * st; o[0] = w[0];
      if (!(w[0] & 2)) mpn_divrem_1((mp_ptr)o + 1, 0, (mp_srcptr)w + 1 + s, L, k1); }
    for (int x = 0; x < C->nst; x++) {
      int q = C->sts[x]; u64 ar[N], ai[N]; memset(ar, 0, 8 * N); if (!real) memset(ai, 0, 8 * N);
      for (int z = C->np[x]; z < C->np[x + 1]; z++) {
        const u64 *g = J->gr + (size_t)C->ng_[z] * st0; int l = C->nl[z];
        mac(ar, g, s, Yr + l * st, L, 0); ops++;
        if (!real) { mac(ai, g, s, Yi + l * st, L, 0); ops++;
          if (J->gi) { const u64 *h = J->gi + (size_t)C->ng_[z] * st0; if (!(h[0] & 2)) { mac(ar, h, s, Yi + l * st, L, 1); mac(ai, h, s, Yr + l * st, L, 0); ops += 2; } } } }
      int pv = J->prev[q], u = J->up[q];
      for (int c = 0; c < 2; c++) {
        int o = c ? u : pv; if (o < 0) continue;
        const u64 *cr, *ci, *zr, *zi;
        if (c) { int p = J->pole[u]; cr = J->ar + (size_t)p * st0; ci = J->ai + (size_t)p * st0; zr = Zr + (size_t)u * st; zi = Zi + (size_t)u * st; }
        else { int p = J->pole[q]; cr = J->br + (size_t)p * st0; ci = J->bi + (size_t)p * st0; zr = Zpr + (size_t)pv * st; zi = Zpi + (size_t)pv * st; }
        mac(ar, cr, s, zr, L, 0); ops++;
        if (!real) { mac(ar, ci, s, zi, L, 1); mac(ai, cr, s, zi, L, 0); mac(ai, ci, s, zr, L, 0); ops += 3; } }
      over |= rnd(Zr + (size_t)q * st, ar, L, F); if (!real) over |= rnd(Zi + (size_t)q * st, ai, L, F);
    }
    for (int x = 0; x < nact; x++) { memset(acr + (size_t)C->rows[x] * N, 0, 8 * N); if (!real) memset(aci + (size_t)C->rows[x] * N, 0, 8 * N); }
    for (int x = 0; x < C->nst; x++) {
      int q = C->sts[x]; if (J->op[q] == J->op[q + 1]) continue;
      const u64 *wr = wk + 2 * J->pole[q] * st, *wi = wr + st, *zr = Zr + (size_t)q * st, *zi = Zi + (size_t)q * st;
      u64 xr[st], xi[st];
      if (J->ok[J->op[q]]) {
        u64 a[N], b[N]; memset(a, 0, 8 * N); mac(a, wr, 0, zr, L, 0); ops++;
        if (!real) { memset(b, 0, 8 * N); mac(a, wi, 0, zi, L, 1); mac(b, wr, 0, zi, L, 0); mac(b, wi, 0, zr, L, 0); over |= rnd(xi, b, L, F); ops += 3; }
        over |= rnd(xr, a, L, F);
        for (int z = J->op[q]; z < J->op[q + 1]; z++) {
          u64 *r = acr + (size_t)J->oi[z] * N, *im = aci + (size_t)J->oi[z] * N; const u64 *v = J->vr + (size_t)z * st0;
          mac(r, v, s, xr, L, 0); ops++;
          if (!real) { mac(im, v, s, xi, L, 0); ops++; const u64 *vi = J->vi + (size_t)z * st0; if (!(vi[0] & 2)) { mac(r, vi, s, xi, L, 1); mac(im, vi, s, xr, L, 0); ops += 2; } } }
      } else {
        u64 *r = acr + (size_t)J->oi[J->op[q]] * N, *im = aci + (size_t)J->oi[J->op[q]] * N; mac(r, wr, 0, zr, L, 0); ops++;
        if (!real) { mac(r, wi, 0, zi, L, 1); mac(im, wr, 0, zi, L, 0); mac(im, wi, 0, zr, L, 0); ops += 3; } }
    }
    int k = ++C->k, my = 0, chk = k % 4 == 0; double t = -INFINITY;
    for (int x = 0; x < nact; x++) {
      int i = C->rows[x];
      for (int c = 0; c < (real ? 1 : 2); c++) {
        u64 *y = (c ? Yi : Yr) + (size_t)i * st; over |= rnd(y, (c ? aci : acr) + (size_t)i * N, L, F);
        if (y[0] & 2) continue;
        for (int d = 0; d < 2; d++) {                          /* S(1), S(-1) */
          u64 *S = (d ? J->Sm : J->Sp) + (((size_t)c * n + i) * J->m + j) * L0; int neg = (int)y[0] ^ (d & k); unsigned char cy = 0; int m = 0;
          if (!neg) { for (; m < L; m++) cy = _addcarry_u64(cy, S[m], y[1 + m], (unsigned long long *)S + m); for (; cy && m < L0; m++) cy = _addcarry_u64(cy, S[m], 0, (unsigned long long *)S + m); }
          else { for (; m < L; m++) cy = _subborrow_u64(cy, S[m], y[1 + m], (unsigned long long *)S + m); for (; cy && m < L0; m++) cy = _subborrow_u64(cy, S[m], 0, (unsigned long long *)S + m); } }
        if (chk) { int b = blen(y, L); if (b > my) my = b; double v = b - F0 - J->ref[(size_t)i * J->m + j]; if (v > t) t = v; } }
      if (J->nm) for (int m = 0; m < J->nm; m++) {
        size_t w = (((size_t)m * J->ng + J->grp[i]) * (J->kcap + 8) + k) * st0; const u64 *mr = J->mr + w, *mi = J->mi + w, *yr = Yr + (size_t)i * st, *yi = Yi + (size_t)i * st;
        for (int c = 0; c < 4; c++) {                          /* c: rr, ii, ri, ir */
          const u64 *a = c & 1 ? mi : mr, *y = (c == 1 || c == 2) ? yi : yr; if (real && y == yi) continue;
          if ((a[0] | y[0]) & 2) continue;
          u64 p[N]; mulk(p, a + 1 + s, y + 1, L); ops++;
          u64 *A = J->M + ((((size_t)2 * m + (c >> 1)) * n + i) * J->m + j) * 2 * L0 + s; int neg = (int)(a[0] ^ y[0]) ^ (c == 1), lim = 2 * L0 - s, e = 0; unsigned char cy = 0;
          if (!neg) { for (; e < N; e++) cy = _addcarry_u64(cy, A[e], p[e], (unsigned long long *)A + e); for (; cy && e < lim; e++) cy = _addcarry_u64(cy, A[e], 0, (unsigned long long *)A + e); }
          else { for (; e < N; e++) cy = _subborrow_u64(cy, A[e], p[e], (unsigned long long *)A + e); for (; cy && e < lim; e++) cy = _subborrow_u64(cy, A[e], 0, (unsigned long long *)A + e); } } }
    }
    { u64 *t1 = Zr; Zr = Zpr; Zpr = t1; t1 = Zi; Zi = Zpi; Zpi = t1; }
    if (over) { ret = -1; break; }
    if (chk) {
      if (t < -J->prec - 6 && C->prev < -0.8 * J->prec) { C->t = t; ret = 1; break; }
      C->prev = t;
      if (k >= J->kcap) { ret = -2; break; }
      if (J->taper && L > 1) {
        for (int x = 0; x < C->nst; x++) { int q = C->sts[x], b = blen(Zpr + (size_t)q * st, L); if (b > my) my = b; if (!real) { b = blen(Zpi + (size_t)q * st, L); if (b > my) my = b; } }
        if (my + J->head + 13 <= 64 * (L - 1)) { ret = 0; break; } } }
  }
  C->Zr = Zr; C->Zi = Zi; C->Zpr = Zpr; C->Zpi = Zpi; C->ops += ops;
  free(acr); free(aci); return ret;
}
static void squeeze(u64 *y, size_t cnt, int L) { for (size_t i = 0; i < cnt; i++) memmove(y + i * L, y + i * (L + 1), 8 * L); } /* L+1 -> L words per number */
#define S1(l) __attribute__((noinline)) static int stage_##l(const Job *J, int j, Col *C) { return stage(J, j, C, l); }
S1(1) S1(2) S1(3) S1(4) S1(5) S1(6) S1(7) S1(8) S1(9) S1(10) S1(11) S1(12)
__attribute__((noinline)) static int stage_n(const Job *J, int j, Col *C, int L) { return stage(J, j, C, L); }
static int (*const ST[])(const Job *, int, Col *) = {0, stage_1, stage_2, stage_3, stage_4, stage_5, stage_6, stage_7, stage_8, stage_9, stage_10, stage_11, stage_12};

static int column(const Job *J, int j) {
  int n = J->n, ns = J->ns, L = J->L, st = L + 1, rc = 0; Col C; memset(&C, 0, sizeof C);
  C.rows = malloc(4 * (n + 1)); C.sts = malloc(4 * (ns + 1)); C.np = malloc(4 * (ns + 2)); C.nl = malloc(4 * (J->nzp[ns] + 1)); C.ng_ = malloc(4 * (J->nzp[ns] + 1));
  for (int i = 0; i < n; i++) if (J->sup[(size_t)i * J->m + j]) C.rows[C.nact++] = i;
  char *act = calloc(ns + 1, 1); int z = 0; C.np[0] = 0;
  for (int x = 0; x < ns; x++) { int q = J->order[x], a = (J->up[q] >= 0 && act[J->up[q]]);
    for (int y = J->nzp[q]; y < J->nzp[q + 1]; y++) if (J->sup[(size_t)J->nzl[y] * J->m + j]) { C.nl[z] = J->nzl[y]; C.ng_[z++] = y; a = 1; }
    if (a) { act[q] = 1; C.sts[C.nst++] = q; C.np[C.nst] = z; } }
  u64 *buf[6]; size_t cnt[6] = {n, n, ns, ns, ns, ns};
  for (int i = 0; i < 6; i++) { buf[i] = calloc(cnt[i] * st + 1, 8); for (size_t x = 0; x < cnt[i]; x++) buf[i][x * st] = 2; }
  C.wk = calloc((size_t)2 * J->npol * st + 1, 8); C.Yr = buf[0]; C.Yi = buf[1]; C.Zr = buf[2]; C.Zi = buf[3]; C.Zpr = buf[4]; C.Zpi = buf[5];
  if (J->x0r) {
    for (int i = 0; i < n; i++) for (int c = 0; c < (J->real ? 1 : 2); c++) {
      const u64 *x = (c ? J->x0i : J->x0r) + ((size_t)i * J->m + j) * st; memcpy((c ? C.Yi : C.Yr) + (size_t)i * st, x, 8 * st);
      if (!(x[0] & 2)) for (int d = 0; d < 2; d++) addn((d ? J->Sm : J->Sp) + (((size_t)c * n + i) * J->m + j) * L, x + 1, L, (int)x[0]); }
  } else {
  int F0 = 64 * L - J->head - 1, b = F0 + (int)J->start[j]; u64 *y = C.Yr + (size_t)j * st; y[0] = 0; y[1 + b / 64] = (u64)1 << (b % 64);
  for (int d = 0; d < 2; d++) memcpy((d ? J->Sm : J->Sp) + ((size_t)j * n + j) * L, y + 1, 8 * L);
  for (int m = 0; m < J->nm; m++) for (int c = 0; c < 2; c++) { size_t w = (((size_t)m * J->ng + J->grp[j]) * (J->kcap + 8)) * st; const u64 *a = (c ? J->mi : J->mr) + w;
      if (a[0] & 2) continue; u64 p[2 * L]; mpn_mul_n((mp_ptr)p, (mp_srcptr)a + 1, (mp_srcptr)y + 1, L); addn(J->M + ((((size_t)2 * m + c) * n + j) * n + j) * 2 * L, p, 2 * L, (int)a[0]); }
  }
  C.prev = INFINITY; C.t = -1000;
  if (C.nst) for (;;) {
    rc = L <= 12 ? ST[L](J, j, &C) : stage_n(J, j, &C, L);
    if (rc) break;
    squeeze(C.Yr, n, L); squeeze(C.Yi, n, L); squeeze(C.Zpr, ns, L); squeeze(C.Zpi, ns, L);
    for (int x = 0; x < ns; x++) C.Zr[(size_t)x * L] = C.Zi[(size_t)x * L] = 2;
    L--; }
  J->order_out[j] = C.k; J->tlast[j] = C.t < -1000 ? -1000 : C.t; J->ops[j] = C.ops;
  for (int i = 0; i < 6; i++) free(buf[i]);
  free(C.wk); free(C.rows); free(C.sts); free(C.np); free(C.nl); free(C.ng_); free(act);
  return rc < 0 ? rc : 0;
}
int unica_series(const Job *J, int threads) { int bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(min : bad)
  for (int j = 0; j < J->m; j++) { int r = column(J, j); if (r < bad) bad = r; }
  return bad; }
