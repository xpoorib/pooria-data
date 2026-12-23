/* Linear algebra delegated to BLAS/LAPACK (Fortran ABI, LP64 integers). */
#include "pd_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef PD_BLAS_PREFIX
#define PD_BLAS_PREFIX
#endif
#define PD_CAT2(a, b) a##b##_
#define PD_CAT(a, b) PD_CAT2(a, b)
#define F(name) PD_CAT(PD_BLAS_PREFIX, name)

/* Trailing size_t arguments are the hidden Fortran string lengths. */
void F(dgemm)(const char *, const char *, const int *, const int *, const int *, const double *,
              const double *, const int *, const double *, const int *, const double *, double *,
              const int *, size_t, size_t);
double F(dnrm2)(const int *, const double *, const int *);
void F(dgesv)(const int *, const int *, double *, const int *, int *, double *, const int *, int *);
void F(dgetrf)(const int *, const int *, double *, const int *, int *, int *);
void F(dpotrf)(const char *, const int *, double *, const int *, int *, size_t);
void F(dgeqrf)(const int *, const int *, double *, const int *, double *, double *, const int *, int *);
void F(dorgqr)(const int *, const int *, const int *, double *, const int *, const double *,
               double *, const int *, int *);
void F(dgesdd)(const char *, const int *, const int *, double *, const int *, double *, double *,
               const int *, double *, const int *, double *, const int *, int *, int *, size_t);
void F(dsyevd)(const char *, const char *, const int *, double *, const int *, double *, double *,
               const int *, int *, const int *, int *, size_t, size_t);
void F(dgeev)(const char *, const char *, const int *, double *, const int *, double *, double *,
              double *, const int *, double *, const int *, double *, const int *, int *, size_t,
              size_t);
void F(dgelsd)(const int *, const int *, const int *, double *, const int *, double *, const int *,
               double *, const double *, int *, double *, const int *, int *, int *);

/* Column-major f64 copy of a 1-D (as a column) or 2-D array. */
static pd_array *fortran(const pd_array *a) {
  if (a->ndim == 1) return pd_astype(a, PD_F64);
  pd_array *t = pd_transpose(a, NULL);
  if (!t) return NULL;
  pd_array *out = pd_astype(t, PD_F64);
  pd_free(t);
  return out;
}

/* Column-major data (rows x cols) back to a row-major array. */
static pd_array *from_fortran(const double *d, int64_t ld, int64_t rows, int64_t cols) {
  int64_t shape[2] = {rows, cols};
  pd_array *out = pd_new(PD_F64, 2, shape);
  if (!out) return NULL;
  double *o = pd_data(out);
  for (int64_t i = 0; i < rows; i++)
    for (int64_t j = 0; j < cols; j++) o[i * cols + j] = d[j * ld + i];
  return out;
}

static bool need_matrix(const pd_array *a, bool square) {
  if (a->ndim != 2) return pd_fail("expected a 2-D matrix"), false;
  if (square && a->shape[0] != a->shape[1]) return pd_fail("expected a square matrix"), false;
  for (int64_t i = 0; i < a->size; i++)
    if (!isfinite(pd_get_f(a, i))) return pd_fail("matrix contains NaN or infinity"), false;
  return true;
}

static int max1(int64_t n) { return n > 1 ? (int)n : 1; }

pd_array *pd_matmul(const pd_array *a, const pd_array *b) {
  if (a->ndim < 1 || a->ndim > 2 || b->ndim < 1 || b->ndim > 2)
    return pd_fail("matmul expects 1-D or 2-D arrays");
  int64_t m = a->ndim == 2 ? a->shape[0] : 1, k = a->shape[a->ndim - 1];
  int64_t k2 = b->shape[0], n = b->ndim == 2 ? b->shape[1] : 1;
  if (k != k2) return pd_fail("matmul shape mismatch (%lld vs %lld)", (long long)k, (long long)k2);
  int64_t shape[2];
  int nd = 0;
  if (a->ndim == 2) shape[nd++] = m;
  if (b->ndim == 2) shape[nd++] = n;
  pd_array *ca = pd_contig(a, PD_F64), *cb = pd_contig(b, PD_F64);
  pd_array *out = ca && cb ? pd_new(PD_F64, nd, shape) : NULL;
  if (out && out->size && k) {
    /* row-major C = A*B is column-major C' = B'*A' with no copies */
    int im = (int)m, in = (int)n, ik = (int)k;
    double one = 1, zero = 0;
    F(dgemm)("N", "N", &in, &im, &ik, &one, pd_data(cb), &in, pd_data(ca), &ik, &zero,
             pd_data(out), &in, 1, 1);
  }
  pd_free(ca), pd_free(cb);
  return out;
}

pd_array *pd_solve(const pd_array *a, const pd_array *b) {
  if (!need_matrix(a, true)) return NULL;
  if (b->ndim < 1 || b->ndim > 2 || b->shape[0] != a->shape[0])
    return pd_fail("right-hand side does not match the matrix");
  int n = (int)a->shape[0], nrhs = b->ndim == 2 ? (int)b->shape[1] : 1, info = 0, ld = max1(n);
  pd_array *fa = fortran(a), *fb = fortran(b), *out = NULL;
  int *piv = malloc(sizeof *piv * (size_t)ld);
  if (fa && fb && piv) {
    if (n && nrhs) F(dgesv)(&n, &nrhs, pd_data(fa), &ld, piv, pd_data(fb), &ld, &info);
    if (info) pd_fail("singular matrix");
    else if (b->ndim == 1) out = pd_view(fb);
    else out = from_fortran(pd_data(fb), ld, n, nrhs);
  }
  free(piv);
  pd_free(fa), pd_free(fb);
  return out;
}

pd_array *pd_inv(const pd_array *a) {
  if (!need_matrix(a, true)) return NULL;
  int64_t shape[2] = {a->shape[0], a->shape[0]};
  pd_array *id = pd_new(PD_F64, 2, shape);
  if (!id) return NULL;
  for (int64_t i = 0; i < shape[0]; i++) ((double *)pd_data(id))[i * shape[0] + i] = 1;
  pd_array *out = pd_solve(a, id);
  pd_free(id);
  return out;
}

int pd_det(const pd_array *a, double *out) {
  if (!need_matrix(a, true)) return -1;
  int n = (int)a->shape[0], info = 0, ld = max1(n);
  pd_array *fa = fortran(a);
  int *piv = malloc(sizeof *piv * (size_t)ld);
  int rc = -1;
  if (fa && piv) {
    if (n) F(dgetrf)(&n, &n, pd_data(fa), &ld, piv, &info);
    double det = 1;
    const double *d = pd_data(fa);
    for (int i = 0; i < n; i++) det *= piv[i] != i + 1 ? -d[i * n + i] : d[i * n + i];
    *out = det;
    rc = 0;
  }
  free(piv);
  pd_free(fa);
  return rc;
}

pd_array *pd_cholesky(const pd_array *a) {
  if (!need_matrix(a, true)) return NULL;
  int n = (int)a->shape[0], info = 0, ld = max1(n);
  pd_array *fa = fortran(a), *out = NULL;
  if (!fa) return NULL;
  if (n) F(dpotrf)("L", &n, pd_data(fa), &ld, &info, 1);
  if (info) pd_fail("matrix is not positive definite");
  else if ((out = from_fortran(pd_data(fa), ld, n, n)))
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) ((double *)pd_data(out))[i * n + j] = 0;
  pd_free(fa);
  return out;
}

int pd_qr(const pd_array *a, pd_array **q, pd_array **r) {
  if (!need_matrix(a, false)) return -1;
  int m = (int)a->shape[0], n = (int)a->shape[1], k = m < n ? m : n, info = 0, ld = max1(m);
  pd_array *fa = fortran(a);
  if (!fa) return -1;
  double *tau = calloc((size_t)max1(k), sizeof *tau);
  int lwork = max1(64 * (int64_t)max1(n > m ? n : m));
  double *work = malloc(sizeof *work * (size_t)lwork);
  *q = *r = NULL;
  if (tau && work) {
    if (k) F(dgeqrf)(&m, &n, pd_data(fa), &ld, tau, work, &lwork, &info);
    int64_t rs[2] = {k, n};
    *r = pd_new(PD_F64, 2, rs);
    if (*r)
      for (int i = 0; i < k; i++)
        for (int j = i; j < n; j++)
          ((double *)pd_data(*r))[(int64_t)i * n + j] = ((double *)pd_data(fa))[(int64_t)j * ld + i];
    if (k) F(dorgqr)(&m, &k, &k, pd_data(fa), &ld, tau, work, &lwork, &info);
    *q = from_fortran(pd_data(fa), ld, m, k);
  } else pd_fail("out of memory");
  free(tau), free(work);
  pd_free(fa);
  return *q && *r ? 0 : -1;
}

int pd_svd(const pd_array *a, pd_array **u, pd_array **s, pd_array **vt) {
  if (!need_matrix(a, false)) return -1;
  int m = (int)a->shape[0], n = (int)a->shape[1], k = m < n ? m : n, info = 0, ld = max1(m),
      ldvt = max1(k), lwork = -1;
  if (!k) return pd_fail("svd of an empty matrix"), -1;
  pd_array *fa = fortran(a);
  if (!fa) return -1;
  int64_t ks = k;
  *s = pd_new(PD_F64, 1, &ks);
  *u = *vt = NULL;
  double *um = malloc(sizeof *um * (size_t)m * (size_t)k);
  double *vm = malloc(sizeof *vm * (size_t)k * (size_t)n);
  int *iwork = malloc(sizeof *iwork * 8 * (size_t)k);
  double query = 0, *work = NULL;
  if (*s && um && vm && iwork) {
    F(dgesdd)("S", &m, &n, pd_data(fa), &ld, pd_data(*s), um, &ld, vm, &ldvt, &query, &lwork, iwork,
              &info, 1);
    lwork = (int)query;
    work = malloc(sizeof *work * (size_t)max1(lwork));
    if (work)
      F(dgesdd)("S", &m, &n, pd_data(fa), &ld, pd_data(*s), um, &ld, vm, &ldvt, work, &lwork,
                iwork, &info, 1);
    if (!work || info) pd_fail("svd did not converge");
    else {
      *u = from_fortran(um, ld, m, k);
      *vt = from_fortran(vm, ldvt, k, n);
    }
  } else pd_fail("out of memory");
  free(um), free(vm), free(iwork), free(work);
  pd_free(fa);
  if (*u && *vt) return 0;
  pd_free(*s), pd_free(*u), pd_free(*vt);
  return -1;
}

int pd_eigh(const pd_array *a, pd_array **w, pd_array **v) {
  if (!need_matrix(a, true)) return -1;
  int n = (int)a->shape[0], info = 0, ld = max1(n), lwork = -1, liwork = -1, iq = 0;
  double wq = 0;
  int64_t ns = n;
  pd_array *fa = fortran(a);
  *w = fa ? pd_new(PD_F64, 1, &ns) : NULL;
  *v = NULL;
  if (!*w) {
    pd_free(fa);
    return -1;
  }
  if (n) {
    F(dsyevd)("V", "L", &n, pd_data(fa), &ld, pd_data(*w), &wq, &lwork, &iq, &liwork, &info, 1, 1);
    lwork = (int)wq;
    liwork = iq;
    double *work = malloc(sizeof *work * (size_t)max1(lwork));
    int *iwork = malloc(sizeof *iwork * (size_t)max1(liwork));
    if (work && iwork)
      F(dsyevd)("V", "L", &n, pd_data(fa), &ld, pd_data(*w), work, &lwork, iwork, &liwork, &info,
                1, 1);
    else info = -1;
    free(work), free(iwork);
  }
  if (info) pd_fail("eigh did not converge");
  else *v = from_fortran(pd_data(fa), ld, n, n);
  pd_free(fa);
  if (*v) return 0;
  pd_free(*w);
  return -1;
}

int pd_eigvals(const pd_array *a, pd_array **re, pd_array **im) {
  if (!need_matrix(a, true)) return -1;
  int n = (int)a->shape[0], info = 0, ld = max1(n), one = 1, lwork = max1(8 * (int64_t)n);
  int64_t ns = n;
  pd_array *fa = fortran(a);
  *re = fa ? pd_new(PD_F64, 1, &ns) : NULL;
  *im = fa ? pd_new(PD_F64, 1, &ns) : NULL;
  double *work = malloc(sizeof *work * (size_t)lwork);
  double dummy = 0;
  if (*re && *im && work) {
    if (n)
      F(dgeev)("N", "N", &n, pd_data(fa), &ld, pd_data(*re), pd_data(*im), &dummy, &one, &dummy,
               &one, work, &lwork, &info, 1, 1);
    if (info) pd_fail("eigvals did not converge");
  } else info = -1;
  free(work);
  pd_free(fa);
  if (!info) return 0;
  pd_free(*re), pd_free(*im);
  return -1;
}

int pd_lstsq(const pd_array *a, const pd_array *b, pd_array **x, pd_array **s, int64_t *rank) {
  if (!need_matrix(a, false)) return -1;
  if (b->ndim < 1 || b->ndim > 2 || b->shape[0] != a->shape[0])
    return pd_fail("right-hand side does not match the matrix"), -1;
  int m = (int)a->shape[0], n = (int)a->shape[1], k = m < n ? m : n;
  int nrhs = b->ndim == 2 ? (int)b->shape[1] : 1, info = 0, irank = 0, lwork = -1;
  if (!k || !nrhs) return pd_fail("lstsq of an empty system"), -1;
  int ld = m, ldb = m > n ? m : n;
  pd_array *fa = fortran(a), *fb = fortran(b);
  int64_t ks = k;
  *s = pd_new(PD_F64, 1, &ks);
  *x = NULL;
  double *bm = calloc((size_t)ldb * (size_t)nrhs, sizeof *bm);
  double rcond = -1, wq = 0;
  int iq = 0;
  if (fa && fb && *s && bm) {
    for (int j = 0; j < nrhs; j++)
      memcpy(bm + (size_t)j * (size_t)ldb, (double *)pd_data(fb) + (size_t)j * (size_t)m,
             sizeof *bm * (size_t)m);
    F(dgelsd)(&m, &n, &nrhs, pd_data(fa), &ld, bm, &ldb, pd_data(*s), &rcond, &irank, &wq, &lwork,
              &iq, &info);
    lwork = (int)wq;
    double *work = malloc(sizeof *work * (size_t)max1(lwork));
    int *iwork = malloc(sizeof *iwork * (size_t)max1(iq));
    if (work && iwork)
      F(dgelsd)(&m, &n, &nrhs, pd_data(fa), &ld, bm, &ldb, pd_data(*s), &rcond, &irank, work,
                &lwork, iwork, &info);
    if (!work || !iwork || info) pd_fail("lstsq did not converge");
    else if (b->ndim == 1) {
      int64_t ns = n;
      *x = pd_new(PD_F64, 1, &ns);
      if (*x) memcpy(pd_data(*x), bm, sizeof *bm * (size_t)n);
    } else *x = from_fortran(bm, ldb, n, nrhs);
    free(work), free(iwork);
  }
  free(bm);
  pd_free(fa), pd_free(fb);
  if (*x) {
    *rank = irank;
    return 0;
  }
  pd_free(*s);
  return -1;
}

int pd_norm2(const pd_array *a, double *out) {
  pd_array *c = pd_contig(a, PD_F64);
  if (!c) return -1;
  int n = (int)c->size, inc = 1;
  *out = n ? F(dnrm2)(&n, pd_data(c), &inc) : 0;
  pd_free(c);
  return 0;
}
