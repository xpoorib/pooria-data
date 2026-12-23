/* Elementwise kernels, broadcasting, reductions, sorting.
 *
 * Unit-stride loops are written so the compiler can auto-vectorize them;
 * with --openmp they are also split across threads. Only elementwise
 * kernels are parallel, so results do not depend on the thread count. */
#include "pd_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#define PD_LOOP _Pragma("omp parallel for simd reduction(|:err) if(n > 100000)")
#else
#define PD_LOOP
#endif

typedef int (*kernel)(int64_t n, const void *a, int64_t sa, const void *b, int64_t sb, void *o);

#define BINK(NAME, T, R, ...)                                                          \
  static int NAME(int64_t n, const void *pa, int64_t sa, const void *pb, int64_t sb,   \
                  void *po) {                                                          \
    const T *a = pa, *b = pb;                                                          \
    R *o = po;                                                                         \
    int err = 0;                                                                       \
    if (sa == 1 && sb == 1) {                                                          \
      PD_LOOP for (int64_t i = 0; i < n; i++) { T x = a[i], y = b[i]; R r; __VA_ARGS__; o[i] = r; } \
    } else if (sa == 1 && sb == 0) {                                                   \
      T y = b[0];                                                                      \
      PD_LOOP for (int64_t i = 0; i < n; i++) { T x = a[i]; R r; __VA_ARGS__; o[i] = r; } \
    } else {                                                                           \
      for (int64_t i = 0; i < n; i++) { T x = a[i * sa], y = b[i * sb]; R r; __VA_ARGS__; o[i] = r; } \
    }                                                                                  \
    return err;                                                                        \
  }

#define FLOAT_OPS(S, T, FMOD, POW, ATAN2)                                \
  BINK(add_##S, T, T, r = x + y)                                         \
  BINK(sub_##S, T, T, r = x - y)                                         \
  BINK(mul_##S, T, T, r = x * y)                                         \
  BINK(div_##S, T, T, r = x / y)                                         \
  BINK(mod_##S, T, T, r = FMOD(x, y))                                    \
  BINK(pow_##S, T, T, r = POW(x, y))                                     \
  BINK(atan2_##S, T, T, r = ATAN2(x, y))                                 \
  BINK(min_##S, T, T, r = (x != x) ? x : (y != y) ? y : (y < x ? y : x)) \
  BINK(max_##S, T, T, r = (x != x) ? x : (y != y) ? y : (y > x ? y : x))
FLOAT_OPS(f64, double, fmod, pow, atan2)
FLOAT_OPS(f32, float, fmodf, powf, atan2f)

static int64_t ipow(int64_t base, int64_t exp, int *err) {
  int64_t r = 1;
  if (exp < 0) {
    *err |= 2;
    return 0;
  }
  while (exp > 0) {
    if ((exp & 1) && __builtin_mul_overflow(r, base, &r)) *err |= 1;
    exp >>= 1;
    if (exp && __builtin_mul_overflow(base, base, &base)) *err |= 1;
  }
  return r;
}

/* Integer arithmetic is checked, like POORIA's own Int operators. */
BINK(add_i64, int64_t, int64_t, err |= __builtin_add_overflow(x, y, &r))
BINK(sub_i64, int64_t, int64_t, err |= __builtin_sub_overflow(x, y, &r))
BINK(mul_i64, int64_t, int64_t, err |= __builtin_mul_overflow(x, y, &r))
BINK(mod_i64, int64_t, int64_t, if (y == 0) { err |= 4; r = 0; } else r = y == -1 ? 0 : x % y)
BINK(pow_i64, int64_t, int64_t, r = ipow(x, y, &err))
BINK(min_i64, int64_t, int64_t, r = y < x ? y : x)
BINK(max_i64, int64_t, int64_t, r = y > x ? y : x)

#define CMP_OPS(S, T)                \
  BINK(eq_##S, T, uint8_t, r = x == y) \
  BINK(ne_##S, T, uint8_t, r = x != y) \
  BINK(lt_##S, T, uint8_t, r = x < y)  \
  BINK(le_##S, T, uint8_t, r = x <= y) \
  BINK(gt_##S, T, uint8_t, r = x > y)  \
  BINK(ge_##S, T, uint8_t, r = x >= y)
CMP_OPS(bool, uint8_t)
CMP_OPS(i64, int64_t)
CMP_OPS(f32, float)
CMP_OPS(f64, double)

BINK(and_bool, uint8_t, uint8_t, r = x & y)
BINK(or_bool, uint8_t, uint8_t, r = x | y)
BINK(xor_bool, uint8_t, uint8_t, r = x ^ y)

typedef struct {
  const char *name;
  kernel k[4]; /* bool, i64, f32, f64; NULL = promote */
  int out;     /* -1: same as input */
  int min_in;  /* operands are promoted to at least this */
} binop;

#define ARITH(N) {#N, {NULL, N##_i64, N##_f32, N##_f64}, -1, PD_I64}
#define CMP(N) {#N, {N##_bool, N##_i64, N##_f32, N##_f64}, PD_BOOL, PD_BOOL}
#define LOGIC(N) {#N, {N##_bool, NULL, NULL, NULL}, PD_BOOL, -1}
static const binop BINOPS[] = {
    ARITH(add), ARITH(sub), ARITH(mul), ARITH(mod), ARITH(pow), ARITH(min), ARITH(max),
    {"div", {NULL, NULL, div_f32, div_f64}, -1, PD_F32},
    {"atan2", {NULL, NULL, atan2_f32, atan2_f64}, -1, PD_F32},
    CMP(eq), CMP(ne), CMP(lt), CMP(le), CMP(gt), CMP(ge),
    LOGIC(and), LOGIC(or), LOGIC(xor),
};

static bool broadcast_shape(const pd_array *a, const pd_array *b, int *ndim, int64_t *shape) {
  *ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
  for (int i = *ndim - 1, x = a->ndim - 1, y = b->ndim - 1; i >= 0; i--, x--, y--) {
    int64_t m = x >= 0 ? a->shape[x] : 1, n = y >= 0 ? b->shape[y] : 1;
    if (m != n && m != 1 && n != 1) {
      pd_fail("shapes are not broadcastable (%lld vs %lld)", (long long)m, (long long)n);
      return false;
    }
    shape[i] = m == 1 ? n : m;
  }
  return true;
}

static int run_broadcast(kernel k, const pd_array *a, const pd_array *b, pd_array *out) {
  if (out->size == 0) return 0;
  size_t ia = pd_itemsize(a->dtype), ib = pd_itemsize(b->dtype), io = pd_itemsize(out->dtype);
  bool fa = pd_is_contiguous(a) && (a->size == out->size || a->size == 1);
  bool fb = pd_is_contiguous(b) && (b->size == out->size || b->size == 1);
  if (fa && fb)
    return k(out->size, pd_data(a), a->size == out->size, pd_data(b), b->size == out->size,
             pd_data(out));
  int nd = out->ndim, last = nd - 1;
  int64_t sa[PD_MAXDIM] = {0}, sb[PD_MAXDIM] = {0}, idx[PD_MAXDIM] = {0};
  for (int i = 0; i < nd; i++) {
    int x = i - (nd - a->ndim), y = i - (nd - b->ndim);
    sa[i] = x >= 0 && a->shape[x] > 1 ? a->strides[x] : 0;
    sb[i] = y >= 0 && b->shape[y] > 1 ? b->strides[y] : 0;
  }
  int64_t n = out->shape[last], done = 0;
  int err = 0;
  for (;;) {
    int64_t oa = 0, ob = 0;
    for (int d = 0; d < last; d++) oa += idx[d] * sa[d], ob += idx[d] * sb[d];
    err |= k(n, (char *)pd_data(a) + oa * (int64_t)ia, sa[last],
             (char *)pd_data(b) + ob * (int64_t)ib, sb[last],
             (char *)pd_data(out) + done * (int64_t)io);
    done += n;
    int d = last - 1;
    while (d >= 0 && ++idx[d] == out->shape[d]) idx[d--] = 0;
    if (d < 0) return err;
  }
}

pd_array *pd_binary(const char *op, const pd_array *a, const pd_array *b) {
  const binop *bo = NULL;
  for (size_t i = 0; i < sizeof BINOPS / sizeof *BINOPS; i++)
    if (strcmp(BINOPS[i].name, op) == 0) bo = &BINOPS[i];
  if (!bo) return pd_fail("unknown operator '%s'", op);
  int t = pd_promote(a->dtype, b->dtype);
  if (bo->min_in < 0) {
    if (t != PD_BOOL) return pd_fail("'%s' needs bool arrays", op);
  } else if (t < bo->min_in) {
    t = bo->min_in == PD_F32 ? PD_F64 : bo->min_in; /* int/int -> f64 */
  }
  int ndim;
  int64_t shape[PD_MAXDIM];
  if (!broadcast_shape(a, b, &ndim, shape)) return NULL;
  pd_array *ca = a->dtype == t ? pd_view(a) : pd_astype(a, t);
  pd_array *cb = b->dtype == t ? pd_view(b) : pd_astype(b, t);
  pd_array *out = ca && cb ? pd_new(bo->out < 0 ? t : bo->out, ndim, shape) : NULL;
  if (out) {
    int err = run_broadcast(bo->k[t], ca, cb, out);
    if (err) {
      pd_free(out);
      out = NULL;
      pd_fail(err & 4 ? "integer modulo by zero"
              : err & 2 ? "integers cannot be raised to negative powers"
                        : "integer overflow in '%s'", op);
    }
  }
  pd_free(ca);
  pd_free(cb);
  return out;
}

pd_array *pd_where(const pd_array *cond, const pd_array *a, const pd_array *b) {
  if (cond->dtype != PD_BOOL) return pd_fail("where needs a bool condition");
  int n1, n2;
  int64_t s1[PD_MAXDIM], s2[PD_MAXDIM];
  if (!broadcast_shape(a, b, &n1, s1)) return NULL;
  pd_array probe = {.ndim = n1};
  memcpy(probe.shape, s1, sizeof s1);
  if (!broadcast_shape(cond, &probe, &n2, s2)) return NULL;
  int t = pd_promote(a->dtype, b->dtype);
  pd_array *out = pd_new(t, n2, s2);
  if (!out) return NULL;
  pd_array *ta = pd_astype(a, t), *tb = pd_astype(b, t);
  pd_array *c = pd_broadcast_to(cond, n2, s2);
  pd_array *x = ta ? pd_broadcast_to(ta, n2, s2) : NULL;
  pd_array *y = tb ? pd_broadcast_to(tb, n2, s2) : NULL;
  if (c && x && y) {
    size_t item = pd_itemsize(t);
    for (int64_t i = 0; i < out->size; i++) {
      const pd_array *s = pd_get_i(c, i) ? x : y;
      memcpy((char *)pd_data(out) + (size_t)i * item,
             (char *)pd_data(s) + pd_flat_offset(s, i) * (int64_t)item, item);
    }
  } else {
    pd_free(out);
    out = NULL;
  }
  pd_free(ta), pd_free(tb), pd_free(c), pd_free(x), pd_free(y);
  return out;
}

/* ---- unary ------------------------------------------------------------ */
#define UNLOOP(T, R, EXPR)                                  \
  do {                                                      \
    const T *a = pd_data(in);                               \
    R *o = pd_data(out);                                    \
    int err = 0;                                            \
    PD_LOOP for (int64_t i = 0; i < n; i++) { T x = a[i]; o[i] = (EXPR); } \
    (void)err;                                              \
  } while (0)

static double sign_f(double x) { return x != x ? x : (double)((x > 0) - (x < 0)); }

pd_array *pd_unary(const char *op, const pd_array *a) {
  bool is_int = a->dtype == PD_I64 || a->dtype == PD_BOOL;
  int t = a->dtype, rt = -1;
  if (strcmp(op, "not") == 0) t = PD_BOOL, rt = PD_BOOL;
  else if (strcmp(op, "isnan") == 0 || strcmp(op, "isfinite") == 0) t = PD_F64, rt = PD_BOOL;
  else if (strcmp(op, "neg") == 0 || strcmp(op, "abs") == 0 || strcmp(op, "sign") == 0 ||
           strcmp(op, "floor") == 0 || strcmp(op, "ceil") == 0 || strcmp(op, "round") == 0)
    t = t == PD_BOOL ? PD_I64 : t;
  else if (is_int) t = PD_F64;
  if (rt < 0) rt = t;
  pd_array *in = pd_contig(a, t);
  if (!in) return NULL;
  pd_array *out = pd_new(rt, a->ndim, a->shape);
  if (!out) {
    pd_free(in);
    return NULL;
  }
  int64_t n = a->size;
  bool ok = true;
  if (strcmp(op, "not") == 0) UNLOOP(uint8_t, uint8_t, !x);
  else if (strcmp(op, "isnan") == 0) UNLOOP(double, uint8_t, isnan(x) != 0);
  else if (strcmp(op, "isfinite") == 0) UNLOOP(double, uint8_t, isfinite(x) != 0);
  else if (t == PD_I64) {
    const int64_t *x = pd_data(in);
    int64_t *o = pd_data(out);
    bool neg = strcmp(op, "neg") == 0, abs_ = strcmp(op, "abs") == 0, sgn = strcmp(op, "sign") == 0;
    for (int64_t i = 0; i < n; i++) {
      if ((neg || abs_) && x[i] == INT64_MIN) {
        ok = false;
        pd_fail("integer overflow in '%s'", op);
        break;
      }
      o[i] = neg ? -x[i] : abs_ ? (x[i] < 0 ? -x[i] : x[i]) : sgn ? (x[i] > 0) - (x[i] < 0) : x[i];
    }
  }
#define FN(NAME, F64, F32)                                       \
  else if (strcmp(op, NAME) == 0) {                              \
    if (t == PD_F64) UNLOOP(double, double, F64);                \
    else UNLOOP(float, float, F32);                              \
  }
  FN("neg", -x, -x)
  FN("abs", fabs(x), fabsf(x))
  FN("sign", sign_f(x), (float)sign_f(x))
  FN("sqrt", sqrt(x), sqrtf(x))
  FN("exp", exp(x), expf(x))
  FN("log", log(x), logf(x))
  FN("log2", log2(x), log2f(x))
  FN("log10", log10(x), log10f(x))
  FN("sin", sin(x), sinf(x))
  FN("cos", cos(x), cosf(x))
  FN("tan", tan(x), tanf(x))
  FN("floor", floor(x), floorf(x))
  FN("ceil", ceil(x), ceilf(x))
  FN("round", rint(x), rintf(x))
  else {
    ok = false;
    pd_fail("unknown function '%s'", op);
  }
#undef FN
  pd_free(in);
  if (!ok) {
    pd_free(out);
    return NULL;
  }
  return out;
}

/* ---- lanes ------------------------------------------------------------ */
/* Move `axis` last and make contiguous, so each lane is a flat run.
 * Without an axis the whole array is one lane. */
static pd_array *to_lanes(const pd_array *a, bool has_axis, int64_t *axis, int dtype,
                          int64_t *lanes, int64_t *len) {
  if (!has_axis) {
    pd_array *c = pd_contig(a, dtype);
    if (!c) return NULL;
    *lanes = 1;
    *len = a->size;
    return c;
  }
  if (*axis < 0) *axis += a->ndim;
  if (*axis < 0 || *axis >= a->ndim) return pd_fail("axis is out of bounds");
  int64_t perm[PD_MAXDIM];
  for (int i = 0, j = 0; i < a->ndim; i++)
    if (i != *axis) perm[j++] = i;
  perm[a->ndim - 1] = *axis;
  pd_array *t = pd_transpose(a, perm);
  if (!t) return NULL;
  pd_array *c = pd_contig(t, dtype);
  pd_free(t);
  if (!c) return NULL;
  *len = a->shape[*axis];
  *lanes = 1;
  for (int i = 0; i < a->ndim; i++)
    if (i != *axis) *lanes *= a->shape[i];
  return c;
}

static pd_array *new_reduced(const pd_array *a, bool has_axis, int64_t axis, int dtype) {
  int64_t shape[PD_MAXDIM];
  int nd = 0;
  if (has_axis)
    for (int i = 0; i < a->ndim; i++)
      if (i != axis) shape[nd++] = a->shape[i];
  return pd_new(dtype, nd, shape);
}

/* Pairwise summation: error grows O(log n) instead of O(n). */
static double pairwise(const double *x, int64_t n) {
  if (n <= 128) {
    double s = 0;
    for (int64_t i = 0; i < n; i++) s += x[i];
    return s;
  }
  int64_t half = n / 2;
  return pairwise(x, half) + pairwise(x + half, n - half);
}

pd_array *pd_reduce(const char *op, const pd_array *a, bool has_axis, int64_t axis, int64_t ddof,
                    bool skipnan) {
  enum { SUM, PROD, MIN, MAX, MEAN, VAR, STD, ARGMIN, ARGMAX, ANY, ALL, COUNT };
  static const char *names[] = {"sum",  "prod",   "min",    "max", "mean", "var",
                                "std",  "argmin", "argmax", "any", "all",  "count"};
  int code = -1;
  for (int i = 0; i <= COUNT; i++)
    if (strcmp(op, names[i]) == 0) code = i;
  if (code < 0) return pd_fail("unknown reduction '%s'", op);
  bool exact_int = (a->dtype == PD_I64 || a->dtype == PD_BOOL) &&
                   (code == SUM || code == PROD || code == MIN || code == MAX);
  int work = exact_int ? PD_I64 : PD_F64;
  int rt = a->dtype;
  if (code == MEAN || code == VAR || code == STD) rt = PD_F64;
  if (code == ARGMIN || code == ARGMAX || code == COUNT) rt = PD_I64;
  if (code == ANY || code == ALL) rt = PD_BOOL;
  if ((code == SUM || code == PROD) && a->dtype == PD_BOOL) rt = PD_I64;
  int64_t lanes, len;
  pd_array *src = to_lanes(a, has_axis, &axis, work, &lanes, &len);
  if (!src) return NULL;
  pd_array *out = new_reduced(a, has_axis, axis, rt == PD_F32 ? PD_F64 : rt);
  double *tmp = malloc(sizeof *tmp * (size_t)(len ? len : 1));
  const char *bad = NULL;
  if (!out || !tmp) bad = "out of memory";
  for (int64_t l = 0; !bad && l < lanes; l++) {
    if (exact_int) {
      const int64_t *x = (const int64_t *)pd_data(src) + l * len;
      int64_t r = code == PROD ? 1 : 0;
      if ((code == MIN || code == MAX) && len == 0) bad = "zero-size reduction has no identity";
      else if (code == MIN || code == MAX) r = x[0];
      for (int64_t i = 0; !bad && i < len; i++) {
        if (code == SUM && __builtin_add_overflow(r, x[i], &r)) bad = "integer overflow in sum";
        if (code == PROD && __builtin_mul_overflow(r, x[i], &r)) bad = "integer overflow in prod";
        if (code == MIN && x[i] < r) r = x[i];
        if (code == MAX && x[i] > r) r = x[i];
      }
      if (bad) break;
      if (out->dtype == PD_BOOL) ((uint8_t *)pd_data(out))[l] = r != 0;
      else ((int64_t *)pd_data(out))[l] = r;
      continue;
    }
    const double *x = (const double *)pd_data(src) + l * len;
    int64_t n = len;
    if (skipnan && code != ARGMIN && code != ARGMAX) {
      n = 0;
      for (int64_t i = 0; i < len; i++)
        if (!isnan(x[i])) tmp[n++] = x[i];
      x = tmp;
    }
    double r = 0;
    int64_t best = -1;
    switch (code) {
      case SUM: r = pairwise(x, n); break;
      case MEAN: r = n ? pairwise(x, n) / (double)n : NAN; break;
      case COUNT: best = n; break;
      case PROD:
        r = 1;
        for (int64_t i = 0; i < n; i++) r *= x[i];
        break;
      case VAR:
      case STD: {
        if ((double)n - (double)ddof <= 0) {
          r = NAN;
          break;
        }
        double mean = pairwise(x, n) / (double)n, s2 = 0, s1 = 0;
        for (int64_t i = 0; i < n; i++) {
          double d = x[i] - mean;
          s2 += d * d;
          s1 += d;
        }
        /* second term corrects the rounding error of `mean` */
        r = (s2 - s1 * s1 / (double)n) / (double)(n - ddof);
        if (r < 0) r = 0;
        if (code == STD) r = sqrt(r);
        break;
      }
      case MIN:
      case MAX:
      case ARGMIN:
      case ARGMAX: {
        bool lo = code == MIN || code == ARGMIN;
        for (int64_t i = 0; i < n; i++) {
          if (isnan(x[i])) {
            if (skipnan) continue;
            best = i;
            break;
          }
          if (best < 0 || (lo ? x[i] < x[best] : x[i] > x[best])) best = i;
        }
        if (best < 0) {
          if (n == 0 && !(skipnan && len > 0 && (code == MIN || code == MAX)))
            bad = "zero-size reduction has no identity";
          r = NAN;
          if (code == ARGMIN || code == ARGMAX) bad = "all values are NaN or missing";
        } else r = x[best];
        break;
      }
      case ANY:
      case ALL:
        best = code == ALL;
        for (int64_t i = 0; i < n; i++) {
          if (code == ANY) best |= x[i] != 0;
          else best &= x[i] != 0;
        }
        break;
    }
    if (bad) break;
    if (out->dtype == PD_BOOL) ((uint8_t *)pd_data(out))[l] = code >= ANY ? best != 0 : r != 0;
    else if (out->dtype == PD_I64) ((int64_t *)pd_data(out))[l] = best;
    else ((double *)pd_data(out))[l] = r;
  }
  free(tmp);
  pd_free(src);
  if (bad) {
    pd_free(out);
    return pd_fail("%s", bad);
  }
  if (rt == PD_F32) {
    pd_array *f = pd_astype(out, PD_F32);
    pd_free(out);
    return f;
  }
  return out;
}

static int cmp_f64(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  if (isnan(x) || isnan(y)) return isnan(x) - isnan(y); /* NaN sorts last */
  return (x > y) - (x < y);
}

pd_array *pd_quantile(const pd_array *a, double q, bool has_axis, int64_t axis, bool skipnan) {
  if (!(q >= 0 && q <= 1)) return pd_fail("quantile q must be within [0, 1]");
  int64_t lanes, len;
  pd_array *src = to_lanes(a, has_axis, &axis, PD_F64, &lanes, &len);
  if (!src) return NULL;
  pd_array *out = new_reduced(a, has_axis, axis, PD_F64);
  double *tmp = malloc(sizeof *tmp * (size_t)(len ? len : 1));
  if (out && tmp) {
    for (int64_t l = 0; l < lanes; l++) {
      const double *x = (const double *)pd_data(src) + l * len;
      int64_t n = 0;
      bool nan = false;
      for (int64_t i = 0; i < len; i++) {
        if (!isnan(x[i])) tmp[n++] = x[i];
        else nan = true;
      }
      double r = NAN;
      if (n > 0 && (skipnan || !nan)) {
        qsort(tmp, (size_t)n, sizeof *tmp, cmp_f64);
        double h = (double)(n - 1) * q;
        int64_t lo = (int64_t)floor(h), hi = lo + 1 < n ? lo + 1 : lo;
        double t = h - (double)lo, d = tmp[hi] - tmp[lo];
        r = t == 0 ? tmp[lo] : t < 0.5 ? tmp[lo] + d * t : tmp[hi] - d * (1 - t);
      }
      ((double *)pd_data(out))[l] = r;
    }
  } else {
    pd_free(out);
    out = NULL;
    pd_fail("out of memory");
  }
  free(tmp);
  pd_free(src);
  return out;
}

pd_array *pd_scan(const char *op, const pd_array *a, bool has_axis, int64_t axis) {
  bool sum = strcmp(op, "cumsum") == 0;
  int work = a->dtype == PD_I64 || a->dtype == PD_BOOL ? PD_I64 : PD_F64;
  int64_t lanes, len;
  pd_array *src = to_lanes(a, has_axis, &axis, work, &lanes, &len);
  if (!src) return NULL;
  int64_t shape[2] = {lanes, len};
  pd_array *flat = pd_new(work, 2, shape);
  const char *bad = flat ? NULL : "out of memory";
  for (int64_t l = 0; !bad && l < lanes; l++) {
    int64_t ai = sum ? 0 : 1;
    double af = sum ? 0 : 1;
    for (int64_t i = 0; i < len; i++) {
      int64_t k = l * len + i;
      if (work == PD_I64) {
        int64_t v = ((int64_t *)pd_data(src))[k];
        if (sum ? __builtin_add_overflow(ai, v, &ai) : __builtin_mul_overflow(ai, v, &ai)) {
          bad = "integer overflow";
          break;
        }
        ((int64_t *)pd_data(flat))[k] = ai;
      } else {
        double v = ((double *)pd_data(src))[k];
        af = sum ? af + v : af * v;
        ((double *)pd_data(flat))[k] = af;
      }
    }
  }
  pd_free(src);
  if (bad) {
    pd_free(flat);
    return pd_fail("%s in %s", bad, op);
  }
  pd_array *out;
  if (!has_axis) out = pd_reshape(flat, 1, &len);
  else {
    /* restore the original axis order */
    int64_t s[PD_MAXDIM], perm[PD_MAXDIM];
    int nd = 0;
    for (int i = 0; i < a->ndim; i++)
      if (i != axis) s[nd++] = a->shape[i];
    s[nd] = len;
    pd_array *r = pd_reshape(flat, a->ndim, s);
    for (int i = 0, j = 0; i < a->ndim; i++) perm[i] = i == axis ? a->ndim - 1 : j++;
    pd_array *t = r ? pd_transpose(r, perm) : NULL;
    out = t ? pd_astype(t, work) : NULL;
    pd_free(r);
    pd_free(t);
  }
  pd_free(flat);
  return out;
}

/* Stable LSD radix sort on order-preserving 64-bit keys. */
typedef struct {
  uint64_t key;
  int64_t pos;
} sortkey;

static uint64_t order_int(int64_t v) { return (uint64_t)v ^ (1ULL << 63); }

/* -0.0 ties with +0.0 and every NaN sorts last, matching cmp_f64. */
static uint64_t order_f64(double x) {
  if (isnan(x)) return UINT64_MAX;
  if (x == 0) x = 0;
  uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  return bits >> 63 ? ~bits : bits | (1ULL << 63);
}

/* Returns whichever of keys/spare holds the sorted result. */
static sortkey *radix_sort(sortkey *keys, sortkey *spare, int64_t n) {
  int64_t count[8][256] = {{0}};
  for (int64_t i = 0; i < n; i++)
    for (int d = 0; d < 8; d++) count[d][(keys[i].key >> (8 * d)) & 255]++;
  for (int d = 0; d < 8; d++) {
    if (n && count[d][(keys[0].key >> (8 * d)) & 255] == n) continue;
    int64_t at = 0;
    for (int b = 0; b < 256; b++) {
      int64_t c = count[d][b];
      count[d][b] = at;
      at += c;
    }
    for (int64_t i = 0; i < n; i++) spare[count[d][(keys[i].key >> (8 * d)) & 255]++] = keys[i];
    sortkey *t = keys;
    keys = spare;
    spare = t;
  }
  return keys;
}

pd_array *pd_sort(const pd_array *a, int64_t axis, bool argsort) {
  if (a->ndim == 0) return pd_fail("cannot sort a scalar");
  bool is_int = a->dtype == PD_I64 || a->dtype == PD_BOOL;
  int64_t lanes, len;
  pd_array *src = to_lanes(a, true, &axis, is_int ? PD_I64 : PD_F64, &lanes, &len);
  if (!src) return NULL;
  pd_array *flat = pd_new(argsort ? PD_I64 : src->dtype, src->ndim, src->shape);
  size_t cap = (size_t)(len ? len : 1);
  sortkey *keys = malloc(sizeof *keys * cap), *spare = malloc(sizeof *spare * cap);
  if (flat && keys && spare) {
    for (int64_t l = 0; l < lanes; l++) {
      const int64_t *ints = (const int64_t *)pd_data(src) + l * len;
      const double *nums = (const double *)pd_data(src) + l * len;
      for (int64_t i = 0; i < len; i++) {
        keys[i].key = is_int ? order_int(ints[i]) : order_f64(nums[i]);
        keys[i].pos = i;
      }
      const sortkey *sorted = radix_sort(keys, spare, len);
      for (int64_t i = 0; i < len; i++) {
        int64_t p = sorted[i].pos;
        if (argsort) ((int64_t *)pd_data(flat))[l * len + i] = p;
        else if (is_int) ((int64_t *)pd_data(flat))[l * len + i] = ints[p];
        else ((double *)pd_data(flat))[l * len + i] = nums[p];
      }
    }
  } else if (flat) {
    pd_fail("out of memory while sorting");
    pd_free(flat);
    flat = NULL;
  }
  free(keys);
  free(spare);
  pd_free(src);
  if (!flat) return NULL;
  int64_t perm[PD_MAXDIM];
  for (int i = 0, j = 0; i < a->ndim; i++) perm[i] = i == axis ? a->ndim - 1 : j++;
  pd_array *t = pd_transpose(flat, perm);
  pd_array *out = t ? pd_astype(t, argsort ? PD_I64 : a->dtype) : NULL;
  pd_free(t);
  pd_free(flat);
  return out;
}

pd_array *pd_unique(const pd_array *a) {
  int64_t n = a->size;
  pd_array *flat = pd_reshape(a, 1, &n);
  pd_array *s = flat ? pd_sort(flat, 0, false) : NULL;
  pd_array *mask = s ? pd_new(PD_BOOL, 1, &n) : NULL;
  pd_array *out = NULL;
  if (mask) {
    for (int64_t i = 0; i < n; i++) {
      bool same = false;
      if (i > 0) {
        if (s->dtype == PD_I64) same = pd_get_i(s, i) == pd_get_i(s, i - 1);
        else {
          double x = pd_get_f(s, i), y = pd_get_f(s, i - 1);
          same = x == y || (isnan(x) && isnan(y));
        }
      }
      ((uint8_t *)pd_data(mask))[i] = !same;
    }
    out = pd_compress(s, mask);
  }
  pd_free(flat), pd_free(s), pd_free(mask);
  return out;
}

/* Counts per [edge_i, edge_i+1); the last bin includes its right edge. */
pd_array *pd_histogram(const pd_array *a, const pd_array *edges) {
  if (edges->ndim != 1 || edges->size < 2) return pd_fail("histogram needs at least two edges");
  int64_t bins = edges->size - 1;
  for (int64_t i = 0; i < bins; i++)
    if (!(pd_get_f(edges, i) < pd_get_f(edges, i + 1)))
      return pd_fail("histogram edges must increase strictly");
  pd_array *out = pd_new(PD_I64, 1, &bins);
  if (!out) return NULL;
  for (int64_t i = 0; i < a->size; i++) {
    double x = pd_get_f(a, i);
    if (!(x >= pd_get_f(edges, 0) && x <= pd_get_f(edges, bins))) continue;
    int64_t lo = 0, hi = bins;
    while (hi - lo > 1) {
      int64_t mid = (lo + hi) / 2;
      if (x >= pd_get_f(edges, mid)) lo = mid;
      else hi = mid;
    }
    ((int64_t *)pd_data(out))[lo]++;
  }
  return out;
}
