/* The series of unica/local.py at a singular point:  y = v^x sum_(l, k) y[l][k] log(v)^l v^k,  column by column.
   Floating-point numbers of L limbs: word 0 the sign (0 +, 1 -, 2 zero), word 1 the exponent e, then the limbs m with
   the top one not zero; the value is (m / 2^(64 L)) 2^(64 e).  A sum is accumulated in L + 3 limbs below its largest
   term.  Compiled on first use by unica/compiled.py. */
#include <gmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef uint64_t u64; typedef unsigned __int128 u128;
#define AI static inline __attribute__((always_inline))
typedef struct {
  int n, m, nl, L, kmax, m0, ns, np, nb, cplx, force; double prec;
  const int *s;                                      /* row i is stored at the orders M + s_i */
  const int *zp, *zl; const u64 *zr, *zi;            /* states: input rows and coefficients */
  const int *up, *pole, *S;                          /* state above, pole (-1: polynomial part), largest s_i it feeds */
  const u64 *ir, *ii, *mr, *mi, *cr, *ci, *hr, *hi;  /* per pole 1/d, the factor of the previous order -h; centre c; h */
  const int *op, *oq, *ok; const u64 *vr, *vi;       /* per row: states and coefficients (ok 0: coefficient 1) */
  const int *wp, *wj, *wd; const u64 *ar, *ai;       /* per row: terms of the pole at the centre, row j at the order M - wd */
  const int *bp, *bi; const int64_t *bn, *bd;        /* blocks; size 1: x + s - D = bn / bd */
  const int *tp; const u64 *tr, *ti;                 /* larger blocks: offset per order and the inverse matrices */
  const u64 *y0r, *y0i;                              /* the orders M < m0: [M][l][i][j] */
  u64 *or_, *oi_; double *big; int *order; long *ops;
} Local;
typedef struct { const u64 *a, *b; int neg; } Term;

AI void mulk(u64 *r, const u64 *x, const u64 *y, const int L) {
  if (L >= 6) { mpn_mul_n((mp_ptr)r, (mp_srcptr)x, (mp_srcptr)y, L); return; }
  u64 c = 0;
  for (int i = 0; i < L; i++) { u128 t = (u128)x[i] * y[0] + c; r[i] = (u64)t; c = t >> 64; }
  r[L] = c;
  for (int j = 1; j < L; j++) { c = 0;
    for (int i = 0; i < L; i++) { u128 t = (u128)x[i] * y[j] + r[i + j] + c; r[i + j] = (u64)t; c = t >> 64; }
    r[j + L] = c; }
}
AI void put(u64 *out, u64 *acc, int W, int64_t E, int L) {      /* acc[W-2] has the weight 2^(64 (E-1)) */
  int neg = acc[W - 1] >> 63; if (neg) mpn_neg((mp_ptr)acc, (mp_srcptr)acc, W);
  int t = W - 1; while (t >= 0 && !acc[t]) t--;
  if (t < 0) { out[0] = 2; return; }
  out[0] = neg; out[1] = (u64)(E + (t - (W - 2)));
  for (int i = 0; i < L; i++) { int q = t - L + 1 + i; out[2 + i] = q >= 0 ? acc[q] : 0; }
}
/* out = sum of a b (b = NULL: 1); returns the exponent of the largest term */
AI int64_t sum(u64 *out, const Term *t, int nt, const int L) {
  int64_t E = INT64_MIN;
  for (int i = 0; i < nt; i++) { int64_t e = (int64_t)t[i].a[1] + (t[i].b ? (int64_t)t[i].b[1] : 0); if (e > E) E = e; }
  if (!nt) { out[0] = 2; return E; }
  const int W = L + 3; u64 acc[W]; memset(acc, 0, 8 * W);
  for (int i = 0; i < nt; i++) {
    u64 q[2 * L]; const u64 *p; int len, neg = t[i].neg ^ (int)t[i].a[0]; int64_t e = (int64_t)t[i].a[1];
    if (t[i].b) { mulk(q, t[i].a + 2, t[i].b + 2, L); p = q; len = 2 * L; neg ^= (int)t[i].b[0]; e += (int64_t)t[i].b[1]; }
    else { p = t[i].a + 2; len = L; }
    int64_t off = (W - 1) - (E - e) - len;                        /* limb j of p goes to acc[j + off] */
    if (off + len <= 0) continue;
    int a = off < 0 ? (int)-off : 0, o = (int)(a + off), c = len - a;
    if (neg) { u64 b = mpn_sub_n((mp_ptr)acc + o, (mp_srcptr)acc + o, (mp_srcptr)p + a, c); if (o + c < W) mpn_sub_1((mp_ptr)acc + o + c, (mp_srcptr)acc + o + c, W - o - c, b); }
    else { u64 b = mpn_add_n((mp_ptr)acc + o, (mp_srcptr)acc + o, (mp_srcptr)p + a, c); if (o + c < W) mpn_add_1((mp_ptr)acc + o + c, (mp_srcptr)acc + o + c, W - o - c, b); }
  }
  put(out, acc, W, E, L); return E;
}
AI void ratio(u64 *y, int64_t num, int64_t den, const int L) {    /* y *= num / den */
  if (y[0] & 2) return;
  u64 t[L + 2]; t[0] = 0; memcpy(t + 1, y + 2, 8 * L);
  u64 an = num < 0 ? -(u64)num : (u64)num, ad = den < 0 ? -(u64)den : (u64)den;
  t[L + 1] = mpn_mul_1((mp_ptr)t, (mp_srcptr)t, L + 1, an); mpn_divrem_1((mp_ptr)t, 0, (mp_srcptr)t, L + 2, ad);
  int k = L + 1; while (k >= 0 && !t[k]) k--;
  if (k < 0) { y[0] = 2; return; }
  y[0] ^= (num < 0) ^ (den < 0); y[1] = (u64)((int64_t)y[1] + k - L);
  for (int i = 0; i < L; i++) { int q = k - L + 1 + i; y[2 + i] = q >= 0 ? t[q] : 0; }
}
AI double lg(const u64 *y, int L) { return y[0] & 2 ? -INFINITY : 64.0 * ((double)(int64_t)y[1] - 1) + log2((double)y[1 + L]); }

/* real and imaginary part of a product: at most two terms each */
#define PUSH(R, x, y, ng) do { if (!(((x)[0] | (y)[0]) & 2)) { R[n##R].a = (x); R[n##R].b = (y); R[n##R++].neg = (ng); } } while (0)
#define ONE(R, x) do { if (!((x)[0] & 2)) { R[n##R].a = (x); R[n##R].b = 0; R[n##R++].neg = 0; } } while (0)
#define CMUL(xr, xi, yr, yi) do { PUSH(tr, xr, yr, 0); if (cx) { PUSH(tr, xi, yi, 1); PUSH(ti, xr, yi, 0); PUSH(ti, xi, yr, 0); } } while (0)

AI int column(const Local *J, int j, const int L) {
  const int n = J->n, nl = J->nl, ns = J->ns, st = L + 2, cx = J->cplx; int smax = 0, rc = -2, most = 8; long ops = 0;
  for (int i = 0; i < n; i++) if (J->s[i] > smax) smax = J->s[i];
  const int R = smax + 2; const size_t ny = (size_t)J->kmax * nl * n, nz = (size_t)R * nl * (ns + 1);
  u64 *Yr = malloc(8 * ny * st), *Yi = cx ? malloc(8 * ny * st) : 0, *Zr = malloc(8 * nz * st), *Zi = cx ? malloc(8 * nz * st) : 0;
  for (size_t x = 0; x < ny; x++) { Yr[x * st] = 2; if (cx) Yi[x * st] = 2; }
  for (size_t x = 0; x < nz; x++) { Zr[x * st] = 2; if (cx) Zi[x * st] = 2; }
  for (int q = 0; q < ns; q++) if (J->zp[q + 1] - J->zp[q] > most) most = J->zp[q + 1] - J->zp[q];
  for (int i = 0; i < n; i++) { int c = J->op[i + 1] - J->op[i] + J->wp[i + 1] - J->wp[i]; if (c > most) most = c; }
  if (n > most) most = n;
  if (J->kmax > most) most = J->kmax;
  Term *tr = malloc(sizeof(Term) * (4 * most + 16)), *ti = malloc(sizeof(Term) * (4 * most + 16)); int ntr, nti;
  double *top = malloc(8 * n), *big = malloc(8 * n); for (int i = 0; i < n; i++) top[i] = big[i] = -INFINITY;
  u64 *xr = malloc(8 * n * st), *xi = malloc(8 * n * st), *small = calloc((size_t)(nl + 1) * st, 8);
  for (int l = 0; l <= nl; l++) { small[l * st] = l ? 0 : 2; small[l * st + 1] = 1; small[l * st + 1 + L] = l; }
#define YR(M, l, i) (Yr + (((size_t)(M) * nl + (l)) * n + (i)) * st)
#define YI(M, l, i) (Yi + (((size_t)(M) * nl + (l)) * n + (i)) * st)
#define ZR(k, l, q) (Zr + (((size_t)((k) % R) * nl + (l)) * ns + (q)) * st)
#define ZI(k, l, q) (Zi + (((size_t)((k) % R) * nl + (l)) * ns + (q)) * st)
  int quiet = 0, M;
  for (M = 0; M < J->kmax; M++) {
    for (int l = 0; l < nl; l++) for (int q = 0; q < ns; q++) {
      int k = M + J->S[q] - 1, p = J->pole[q], u = J->up[q]; if (k < 0) continue;
      ntr = nti = 0;
      for (int z = J->zp[q]; z < J->zp[q + 1]; z++) { int r = J->zl[z], g = k - J->s[r]; if (g < 0) continue;
        const u64 *a = YR(g, l, r), *c = J->zr + (size_t)z * st;
        if (!cx) PUSH(tr, c, a, 0); else CMUL(c, J->zi + (size_t)z * st, a, YI(g, l, r)); }
      u64 *or = ZR(k, l, q), *oi = cx ? ZI(k, l, q) : 0;
      if (p >= 0) {
        if (u >= 0) { ONE(tr, ZR(k, l, u)); if (cx) ONE(ti, ZI(k, l, u)); }
        if (k > 0) CMUL(J->mr, J->mi, ZR(k - 1, l, q), ZI(k - 1, l, q));
        if (!ntr && !nti) { or[0] = 2; if (cx) oi[0] = 2; continue; }
        u64 ar[st], ai[st]; sum(ar, tr, ntr, L); ops += ntr + nti; if (cx) sum(ai, ti, nti, L);
        ntr = nti = 0; CMUL(J->ir + (size_t)p * st, J->ii + (size_t)p * st, ar, ai);
        sum(or, tr, ntr, L); if (cx) sum(oi, ti, nti, L); ops += ntr + nti;
      } else {
        if (u >= 0) { CMUL(J->cr, J->ci, ZR(k, l, u), ZI(k, l, u)); if (k > 0) CMUL(J->hr, J->hi, ZR(k - 1, l, u), ZI(k - 1, l, u)); }
        sum(or, tr, ntr, L); if (cx) sum(oi, ti, nti, L); ops += ntr + nti; }
    }
    if (M < J->m0) {
      for (int l = 0; l < nl; l++) for (int i = 0; i < n; i++) { size_t w = ((((size_t)M * nl + l) * n + i) * J->m + j) * st;
        memcpy(YR(M, l, i), J->y0r + w, 8 * st); if (cx) memcpy(YI(M, l, i), J->y0i + w, 8 * st); }
    } else for (int l = nl - 1; l >= 0; l--) for (int b = 0; b < J->nb; b++) {
      int b0 = J->bp[b], sz = J->bp[b + 1] - b0, any = 0;
      for (int a = 0; a < sz; a++) {
        int i = J->bi[b0 + a], k = M + J->s[i] - 1; ntr = nti = 0;
        if (k >= 0) {                                             /* h (sum of the states) = -(-h) */
          Term *hold = tr; (void)hold;
          for (int o = J->op[i]; o < J->op[i + 1]; o++) { int q = J->oq[o]; const u64 *a = ZR(k, l, q), *c = J->vr + (size_t)o * st;
            if (J->ok[o]) { if (!cx) PUSH(tr, c, a, 0); else CMUL(c, J->vi + (size_t)o * st, a, ZI(k, l, q)); }
            else { ONE(tr, a); if (cx) ONE(ti, ZI(k, l, q)); } } }
        u64 gr[st], gi[st]; gr[0] = gi[0] = 2;
        if (ntr) sum(gr, tr, ntr, L);
        if (nti) sum(gi, ti, nti, L);
        ops += ntr + nti; ntr = nti = 0;
        CMUL(J->hr, J->hi, gr, gi);
        for (int w = J->wp[i]; w < J->wp[i + 1]; w++) { int g = M - J->wd[w]; if (g < 0) continue;
          const u64 *a = YR(g, l, J->wj[w]), *c = J->ar + (size_t)w * st;
          if (!cx) PUSH(tr, c, a, 0); else CMUL(c, J->ai + (size_t)w * st, a, YI(g, l, J->wj[w])); }
        if (l + 1 < nl) { const u64 *a = YR(M, l + 1, i), *c = small + (l + 1) * st;
          if (!((a[0]) & 2)) { tr[ntr].a = a; tr[ntr].b = c; tr[ntr++].neg = 1; }
          if (cx) { a = YI(M, l + 1, i); if (!(a[0] & 2)) { ti[nti].a = a; ti[nti].b = c; ti[nti++].neg = 1; } } }
        ops += ntr + nti; xr[a * st] = xi[a * st] = 2;
        if (ntr) { sum(xr + a * st, tr, ntr, L); any = 1; }
        if (nti && !J->force) { sum(xi + a * st, ti, nti, L); any = 1; }
      }
      if (!any) continue;
      if (sz == 1) { int i = J->bi[b0]; int64_t num = J->bn[b] + J->bd[b] * (int64_t)M;
        ratio(xr, J->bd[b], num, L); memcpy(YR(M, l, i), xr, 8 * st); if (cx) { ratio(xi, J->bd[b], num, L); memcpy(YI(M, l, i), xi, 8 * st); }
      } else for (int a = 0; a < sz; a++) { ntr = nti = 0; int i = J->bi[b0 + a];
        for (int c = 0; c < sz; c++) { size_t w = ((size_t)J->tp[b] + (size_t)(M - J->m0) * sz * sz + a * sz + c) * st;
          CMUL(J->tr + w, J->ti + w, xr + c * st, xi + c * st); }
        ops += ntr + nti; sum(YR(M, l, i), tr, ntr, L); if (cx) { if (J->force) YI(M, l, i)[0] = 2; else sum(YI(M, l, i), ti, nti, L); } }
    }
    double worst = -INFINITY;
    for (int i = 0; i < n; i++) { double t = -INFINITY;
      for (int l = 0; l < nl; l++) { double a = lg(YR(M, l, i), L); if (a > t) t = a; if (cx) { a = lg(YI(M, l, i), L); if (a > t) t = a; } if (!l && t > big[i]) big[i] = t; }
      if (t > top[i]) top[i] = t;
      if (t - top[i] > worst) worst = t - top[i]; }
    quiet = worst < -J->prec ? quiet + 1 : 0;
    if (quiet > smax + 3 && M > J->m0 + smax + 3) { M++; rc = 0; break; }
  }
  for (int i = 0; i < n; i++) {
    ntr = nti = 0;
    for (int k = 0; k < M; k++) { ONE(tr, YR(k, 0, i)); if (cx) ONE(ti, YI(k, 0, i)); }
    size_t w = ((size_t)i * J->m + j) * st; sum(J->or_ + w, tr, ntr, L); J->oi_[w] = 2; if (cx) sum(J->oi_ + w, ti, nti, L);
    J->big[(size_t)i * J->m + j] = big[i]; }
  J->order[j] = M; J->ops[j] = ops;
  free(Yr); free(Yi); free(Zr); free(Zi); free(tr); free(ti); free(top); free(big); free(xr); free(xi); free(small);
  return rc;
}
#define C1(l) __attribute__((noinline)) static int column_##l(const Local *J, int j) { return column(J, j, l); }
C1(2) C1(3) C1(4) C1(5) C1(6) C1(7) C1(8) C1(9)
__attribute__((noinline)) static int column_n(const Local *J, int j) { return column(J, j, J->L); }
static int (*const CO[])(const Local *, int) = {0, column_n, column_2, column_3, column_4, column_5, column_6, column_7, column_8, column_9};
int unica_local(const Local *J, int threads) { int bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(min : bad)
  for (int j = 0; j < J->m; j++) { int r = J->L <= 9 ? CO[J->L](J, j) : column_n(J, j); if (r < bad) bad = r; }
  return bad; }
