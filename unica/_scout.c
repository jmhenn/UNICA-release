/* Transport of Y' = A(t) Y in double precision, A(t) = sum_b C_b phi_b(t), explicit Runge-Kutta method of order 8 (the
   coefficients of DOP853 are passed in).  Real and imaginary parts are kept apart.  Used by unica.scout. */
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double complex C;

/* basis functions: the poles (pr, pi) with multiplicity mm, powers 1..mm of each, then np monomials (t/s)^k */
static void phi(C t, int npol, const double *pr, const double *pi, const int *mm, int np, double s, double *fr, double *fi) {
  int b = 0;
  for (int k = 0; k < npol; k++) {
    C u = 1 / (t - (pr[k] + I * pi[k])), v = 1;
    for (int m = 0; m < mm[k]; m++) { v *= u; fr[b] = creal(v); fi[b++] = cimag(v); }
  }
  C v = 1;
  for (int m = 0; m < np; m++) { fr[b] = creal(v); fi[b++] = cimag(v); v *= t / s; }
}

/* One straight piece (kind 0: t = a + (b-a) x) or circular piece (kind 1: t = b + (a-b) exp(i ang x)), 0 <= x <= 1.
   A is sparse: rows rp, columns ci, entry z = sum_{e in ep[z]..ep[z+1]} (er + i ei)[e] phi_{eb[e]}.
   hi[i]: number of leading columns in which row i of Y can differ from zero.  Returns the number of steps, -1 without memory. */
int unica_scout(int n, const int *rp, const int *ci, const int *hi, const int *ep, const int *eb, const double *er, const double *ei,
                int nb, int npol, const double *pr, const double *pi, const int *mm, int np, double s, int kind, const double *geo,
                double c, int ns, const double *Ab, const double *bw, const double *cw, double *Yr, double *Yi) {
  int nz = rp[n], steps = 0;
  size_t nn = (size_t)n * n;
  double *K = malloc((ns * 2 * nn + 4 * nn) * sizeof(double)), *w0 = malloc((2 * (size_t)nz + 2 * (size_t)nb + 1) * sizeof(double));
  if (!K || !w0) { free(K); free(w0); return -1; }
  double *Zr = K + ns * 2 * nn, *Zi = Zr + nn, *ar = w0, *ai = ar + nz, *fr = ai + nz, *fi = fr + nb;
  C a = geo[0] + I * geo[1], b = geo[2] + I * geo[3];
  double ang = geo[4], x = 0, len = kind ? cabs(a - b) * fabs(ang) : cabs(b - a);
  while (x < 1 - 1e-14) {
    C t = kind ? b + (a - b) * cexp(I * ang * x) : a + (b - a) * x;
    double d = 1e300;
    for (int k = 0; k < npol; k++) { double e = cabs(t - (pr[k] + I * pi[k])); if (e < d) d = e; }
    double h = c * d / len;
    if (x + h > 1 || 1 - x - h < 0.02 * h) h = 1 - x;
    steps++;
    for (int st = 0; st < ns; st++) {
      double xs = x + cw[st] * h;
      C ts = kind ? b + (a - b) * cexp(I * ang * xs) : a + (b - a) * xs, dt = kind ? I * ang * (ts - b) : (b - a);
      for (int i = 0; i < n; i++) {
        int w = hi[i];
        double *zr = Zr + (size_t)i * n, *zi = Zi + (size_t)i * n;
        memcpy(zr, Yr + (size_t)i * n, w * sizeof(double)); memcpy(zi, Yi + (size_t)i * n, w * sizeof(double));
        for (int j = 0; j < st; j++) {
          double q = h * Ab[st * ns + j];
          if (q == 0) continue;
          const double *kr = K + (size_t)j * 2 * nn + (size_t)i * n, *ki = kr + nn;
          for (int l = 0; l < w; l++) { zr[l] += q * kr[l]; zi[l] += q * ki[l]; }
        }
      }
      phi(ts, npol, pr, pi, mm, np, s, fr, fi);
      double dr = creal(dt), di = cimag(dt);
      for (int z = 0; z < nz; z++) {
        double u = 0, v = 0;
        for (int e = ep[z]; e < ep[z + 1]; e++) { int q = eb[e]; u += er[e] * fr[q] - ei[e] * fi[q]; v += er[e] * fi[q] + ei[e] * fr[q]; }
        ar[z] = u * dr - v * di; ai[z] = u * di + v * dr;
      }
      double *kr0 = K + (size_t)st * 2 * nn, *ki0 = kr0 + nn;
      for (int i = 0; i < n; i++) {
        double *kr = kr0 + (size_t)i * n, *ki = ki0 + (size_t)i * n;
        memset(kr, 0, n * sizeof(double)); memset(ki, 0, n * sizeof(double));
        for (int z = rp[i]; z < rp[i + 1]; z++) {
          int j = ci[z], w = hi[j];
          double u = ar[z], v = ai[z];
          const double *zr = Zr + (size_t)j * n, *zi = Zi + (size_t)j * n;
          for (int l = 0; l < w; l++) { kr[l] += u * zr[l] - v * zi[l]; ki[l] += u * zi[l] + v * zr[l]; }
        }
      }
    }
    for (int st = 0; st < ns; st++) {
      double q = h * bw[st];
      if (q == 0) continue;
      const double *kr0 = K + (size_t)st * 2 * nn, *ki0 = kr0 + nn;
      for (int i = 0; i < n; i++)
        for (size_t l = (size_t)i * n, m = l + hi[i]; l < m; l++) { Yr[l] += q * kr0[l]; Yi[l] += q * ki0[l]; }
    }
    x += h;
  }
  free(K); free(w0);
  return steps;
}
