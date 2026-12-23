/* Array lifetime, casting, shape manipulation and selection. */
#include "pd_core.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local char g_error[256];

const char *pd_error(void) { return g_error; }

void *pd_fail(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_error, sizeof g_error, fmt, ap);
  va_end(ap);
  return NULL;
}

size_t pd_itemsize(int dtype) {
  return dtype == PD_BOOL ? 1 : dtype == PD_F32 ? 4 : 8;
}

const char *pd_dtype_name(int dtype) {
  static const char *names[] = {"bool", "i64", "f32", "f64"};
  return names[dtype];
}

int pd_dtype_parse(const char *name) {
  for (int d = PD_BOOL; d <= PD_F64; d++)
    if (strcmp(name, pd_dtype_name(d)) == 0) return d;
  pd_fail("unknown dtype '%s' (expected bool, i64, f32 or f64)", name);
  return -1;
}

int pd_promote(int a, int b) {
  if ((a == PD_I64 && b == PD_F32) || (a == PD_F32 && b == PD_I64)) return PD_F64;
  return a > b ? a : b;
}

pd_array *pd_new(int dtype, int ndim, const int64_t *shape) {
  if (ndim < 0 || ndim > PD_MAXDIM) return pd_fail("at most %d dimensions are supported", PD_MAXDIM);
  int64_t size = 1, nonzero = 1;
  for (int i = 0; i < ndim; i++) {
    if (shape[i] < 0) return pd_fail("negative dimension %lld", (long long)shape[i]);
    if (shape[i] > 0 && nonzero > PD_MAX_ELEMENTS / shape[i])
      return pd_fail("array too large (limit is 2^31 elements)");
    if (shape[i] > 0) nonzero *= shape[i];
    size *= shape[i];
  }
  pd_array *a = calloc(1, sizeof *a);
  pd_buf *b = calloc(1, sizeof *b);
  size_t nbytes = (size_t)size * pd_itemsize(dtype);
  void *data = NULL;
  if (a && b && posix_memalign(&data, 64, nbytes ? nbytes : 64) == 0) memset(data, 0, nbytes);
  if (!data) {
    free(a);
    free(b);
    return pd_fail("out of memory allocating %zu bytes", nbytes);
  }
  b->refs = 1;
  b->nbytes = nbytes;
  b->data = data;
  a->dtype = dtype;
  a->ndim = ndim;
  a->size = size;
  a->buf = b;
  int64_t stride = 1;
  for (int i = ndim - 1; i >= 0; i--) {
    a->shape[i] = shape[i];
    a->strides[i] = stride;
    stride *= shape[i] > 0 ? shape[i] : 1;
  }
  return a;
}

pd_array *pd_view(const pd_array *a) {
  pd_array *v = malloc(sizeof *v);
  if (!v) return pd_fail("out of memory");
  *v = *a;
  v->buf->refs++;
  return v;
}

void pd_free(pd_array *a) {
  if (!a) return;
  if (--a->buf->refs == 0) {
    free(a->buf->data);
    free(a->buf);
  }
  free(a);
}

bool pd_is_contiguous(const pd_array *a) {
  int64_t stride = 1;
  for (int i = a->ndim - 1; i >= 0; i--) {
    if (a->shape[i] != 1 && a->strides[i] != stride) return false;
    stride *= a->shape[i];
  }
  return true;
}

int64_t pd_flat_offset(const pd_array *a, int64_t flat) {
  int64_t off = 0;
  for (int i = a->ndim - 1; i >= 0; i--) {
    off += (flat % a->shape[i]) * a->strides[i];
    flat /= a->shape[i];
  }
  return off;
}

double pd_get_f(const pd_array *a, int64_t flat) {
  int64_t o = pd_flat_offset(a, flat);
  void *p = pd_data(a);
  switch (a->dtype) {
    case PD_BOOL: return ((uint8_t *)p)[o];
    case PD_I64: return (double)((int64_t *)p)[o];
    case PD_F32: return ((float *)p)[o];
    default: return ((double *)p)[o];
  }
}

int64_t pd_get_i(const pd_array *a, int64_t flat) {
  int64_t o = pd_flat_offset(a, flat);
  void *p = pd_data(a);
  switch (a->dtype) {
    case PD_BOOL: return ((uint8_t *)p)[o];
    case PD_I64: return ((int64_t *)p)[o];
    case PD_F32: return (int64_t)((float *)p)[o];
    default: return (int64_t)((double *)p)[o];
  }
}

/* Advance an odometer over dims [0, n); returns false when it wraps. */
static inline bool next_index(int64_t *idx, const int64_t *shape, int n) {
  for (int d = n - 1; d >= 0; d--) {
    if (++idx[d] < shape[d]) return true;
    idx[d] = 0;
  }
  return false;
}

/* ---- casting ---------------------------------------------------------- */
#define CAST_LOOP(S, D, EXPR)                        \
  do {                                               \
    const S *s = src;                                \
    D *d = dst;                                      \
    for (int64_t i = 0; i < n; i++) {                \
      S x = s[i * stride];                           \
      d[i] = (EXPR);                                 \
    }                                                \
  } while (0)

static int cast_run(int sd, int dd, const void *src, int64_t stride, void *dst, int64_t n) {
#define FROM(S)                                                              \
  do {                                                                       \
    if (dd == PD_F64) CAST_LOOP(S, double, (double)x);                       \
    else if (dd == PD_F32) CAST_LOOP(S, float, (float)x);                    \
    else if (dd == PD_BOOL) CAST_LOOP(S, uint8_t, x != 0);                   \
    else CAST_LOOP(S, int64_t, (int64_t)x);                                  \
  } while (0)
  if (dd == PD_I64 && (sd == PD_F32 || sd == PD_F64)) {
    for (int64_t i = 0; i < n; i++) {
      double x = sd == PD_F64 ? ((const double *)src)[i * stride] : ((const float *)src)[i * stride];
      if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0)) {
        pd_fail("cannot convert %g to i64", x);
        return -1;
      }
      ((int64_t *)dst)[i] = (int64_t)x;
    }
    return 0;
  }
  if (sd == PD_BOOL) FROM(uint8_t);
  else if (sd == PD_I64) FROM(int64_t);
  else if (sd == PD_F32) FROM(float);
  else FROM(double);
  return 0;
#undef FROM
}

pd_array *pd_astype(const pd_array *a, int dtype) {
  pd_array *out = pd_new(dtype, a->ndim, a->shape);
  if (!out || a->size == 0) return out;
  int outer = a->ndim > 0 ? a->ndim - 1 : 0;
  int64_t n = a->ndim > 0 ? a->shape[outer] : 1;
  int64_t stride = a->ndim > 0 ? a->strides[outer] : 1;
  int64_t idx[PD_MAXDIM] = {0}, done = 0;
  if (pd_is_contiguous(a)) n = a->size, stride = 1, outer = 0;
  do {
    int64_t off = 0;
    for (int d = 0; d < outer; d++) off += idx[d] * a->strides[d];
    if (cast_run(a->dtype, dtype, (char *)pd_data(a) + off * (int64_t)pd_itemsize(a->dtype), stride,
                 (char *)pd_data(out) + done * (int64_t)pd_itemsize(dtype), n)) {
      pd_free(out);
      return NULL;
    }
    done += n;
  } while (next_index(idx, a->shape, outer));
  return out;
}

pd_array *pd_contig(const pd_array *a, int dtype) {
  if (a->dtype == dtype && pd_is_contiguous(a)) return pd_view(a);
  return pd_astype(a, dtype);
}

/* ---- shape ------------------------------------------------------------ */
pd_array *pd_reshape(const pd_array *a, int ndim, const int64_t *shape) {
  if (ndim < 0 || ndim > PD_MAXDIM) return pd_fail("at most %d dimensions are supported", PD_MAXDIM);
  int64_t s[PD_MAXDIM], known = 1;
  int wild = -1;
  for (int i = 0; i < ndim; i++) {
    s[i] = shape[i];
    if (s[i] == -1 && wild < 0) wild = i;
    else if (s[i] < 0) return pd_fail("invalid shape (only one dimension may be -1)");
    else if (s[i] > PD_MAX_ELEMENTS || (s[i] && known > PD_MAX_ELEMENTS / s[i]))
      return pd_fail("invalid shape: too large");
    else known *= s[i];
  }
  if (wild >= 0) {
    if (known == 0 || a->size % known)
      return pd_fail("cannot reshape array of size %lld", (long long)a->size);
    s[wild] = a->size / known;
    known *= s[wild];
  }
  if (known != a->size)
    return pd_fail("cannot reshape array of size %lld into %lld elements", (long long)a->size,
                   (long long)known);
  /* contiguous input: a view; otherwise a contiguous copy */
  pd_array *out = pd_is_contiguous(a) ? pd_view(a) : pd_astype(a, a->dtype);
  if (!out) return NULL;
  out->ndim = ndim;
  int64_t stride = 1;
  for (int i = ndim - 1; i >= 0; i--) {
    out->shape[i] = s[i];
    out->strides[i] = stride;
    stride *= s[i] > 0 ? s[i] : 1;
  }
  return out;
}

pd_array *pd_transpose(const pd_array *a, const int64_t *perm) {
  pd_array *out = pd_view(a);
  if (!out) return NULL;
  bool seen[PD_MAXDIM] = {false};
  for (int i = 0; i < a->ndim; i++) {
    int64_t p = perm ? perm[i] : a->ndim - 1 - i;
    if (p < 0 || p >= a->ndim || seen[p]) {
      pd_free(out);
      return pd_fail("invalid axis permutation");
    }
    seen[p] = true;
    out->shape[i] = a->shape[p];
    out->strides[i] = a->strides[p];
  }
  return out;
}

pd_array *pd_broadcast_to(const pd_array *a, int ndim, const int64_t *shape) {
  if (ndim < a->ndim || ndim > PD_MAXDIM) return pd_fail("cannot broadcast to fewer dimensions");
  pd_array *out = pd_view(a);
  if (!out) return NULL;
  out->ndim = ndim;
  out->size = 1;
  for (int i = ndim - 1, j = a->ndim - 1; i >= 0; i--, j--) {
    int64_t have = j >= 0 ? a->shape[j] : 1;
    out->shape[i] = shape[i];
    out->size *= shape[i];
    if (have == shape[i]) out->strides[i] = j >= 0 ? a->strides[j] : 0;
    else if (have == 1) out->strides[i] = 0;
    else {
      pd_free(out);
      return pd_fail("shapes are not broadcastable (%lld vs %lld)", (long long)have,
                     (long long)shape[i]);
    }
  }
  return out;
}

/* ---- slicing ---------------------------------------------------------- */
static const char *skip_ws(const char *p) {
  while (isspace((unsigned char)*p)) p++;
  return p;
}

static bool parse_int(const char **p, int64_t *out) {
  const char *s = skip_ws(*p);
  char *end;
  long long v = strtoll(s, &end, 10);
  if (end == s) return false;
  /* clamp so later index arithmetic cannot overflow */
  if (v > PD_MAX_ELEMENTS) v = PD_MAX_ELEMENTS;
  if (v < -PD_MAX_ELEMENTS) v = -PD_MAX_ELEMENTS;
  *out = v;
  *p = skip_ws(end);
  return true;
}

/* Python/NumPy basic indexing: "i", "a:b", "a:b:c", "..." separated by ",". */
pd_array *pd_slice(const pd_array *a, const char *spec) {
  int nterms = 1;
  bool has_ellipsis = strstr(spec, "...") != NULL;
  for (const char *p = spec; *p; p++)
    if (*p == ',') nterms++;
  int explicit_terms = nterms - (has_ellipsis ? 1 : 0);
  if (explicit_terms > a->ndim)
    return pd_fail("too many indices for a %d-dimensional array", a->ndim);
  pd_array out = *a;
  out.ndim = 0;
  int dim = 0;
  const char *p = skip_ws(spec);
  for (int t = 0; t < nterms; t++) {
    if (strncmp(p, "...", 3) == 0) {
      if (!has_ellipsis) return pd_fail("invalid slice '%s'", spec);
      has_ellipsis = false;
      for (int k = a->ndim - explicit_terms; k > 0; k--, dim++, out.ndim++) {
        out.shape[out.ndim] = a->shape[dim];
        out.strides[out.ndim] = a->strides[dim];
      }
      p = skip_ws(p + 3);
    } else {
      if (dim >= a->ndim) return pd_fail("invalid slice '%s'", spec);
      int64_t n = a->shape[dim], start = 0, stop = 0, step = 1;
      bool have_start = parse_int(&p, &start);
      if (*p != ':') {
        if (!have_start) return pd_fail("invalid slice '%s'", spec);
        int64_t i = start < 0 ? start + n : start;
        if (i < 0 || i >= n)
          return pd_fail("index %lld is out of bounds for axis %d with size %lld", (long long)start,
                         dim, (long long)n);
        out.offset += i * a->strides[dim];
      } else {
        p = skip_ws(p + 1);
        bool have_stop = parse_int(&p, &stop);
        if (*p == ':') {
          p++;
          if (parse_int(&p, &step) && step == 0) return pd_fail("slice step cannot be zero");
          p = skip_ws(p);
        }
        int64_t lo = step < 0 ? -1 : 0, hi = step < 0 ? n - 1 : n;
        if (!have_start) start = step < 0 ? hi : lo;
        else {
          if (start < 0) start += n;
          start = start < lo ? lo : start > hi ? hi : start;
        }
        if (!have_stop) stop = step < 0 ? lo : hi;
        else {
          if (stop < 0) stop += n;
          stop = stop < lo ? lo : stop > hi ? hi : stop;
        }
        int64_t len = 0;
        if (step > 0 && stop > start) len = (stop - start - 1) / step + 1;
        if (step < 0 && start > stop) len = (start - stop - 1) / -step + 1;
        if (len > 0) out.offset += start * a->strides[dim];
        out.shape[out.ndim] = len;
        out.strides[out.ndim] = a->strides[dim] * step;
        out.ndim++;
      }
      dim++;
    }
    if (t + 1 < nterms) {
      if (*p != ',') return pd_fail("invalid slice '%s'", spec);
      p = skip_ws(p + 1);
    }
  }
  if (*p) return pd_fail("invalid slice '%s'", spec);
  for (; dim < a->ndim; dim++, out.ndim++) {
    out.shape[out.ndim] = a->shape[dim];
    out.strides[out.ndim] = a->strides[dim];
  }
  out.size = 1;
  for (int i = 0; i < out.ndim; i++) out.size *= out.shape[i];
  pd_array *v = pd_view(&out);
  return v;
}

int pd_assign(pd_array *dst, const pd_array *src) {
  /* copy first: src may alias dst */
  pd_array *tmp = pd_astype(src, dst->dtype);
  if (!tmp) return -1;
  pd_array *b = pd_broadcast_to(tmp, dst->ndim, dst->shape);
  pd_free(tmp);
  if (!b) return -1;
  size_t item = pd_itemsize(dst->dtype);
  for (int64_t i = 0; i < dst->size; i++)
    memcpy((char *)pd_data(dst) + pd_flat_offset(dst, i) * (int64_t)item,
           (char *)pd_data(b) + pd_flat_offset(b, i) * (int64_t)item, item);
  pd_free(b);
  return 0;
}

/* ---- selection -------------------------------------------------------- */
static void split_axis(const pd_array *a, int64_t axis, int64_t *outer, int64_t *len,
                       int64_t *inner) {
  *outer = *inner = 1;
  *len = a->shape[axis];
  for (int i = 0; i < axis; i++) *outer *= a->shape[i];
  for (int i = (int)axis + 1; i < a->ndim; i++) *inner *= a->shape[i];
}

static bool fix_axis(const pd_array *a, int64_t *axis) {
  int64_t ax = *axis < 0 ? *axis + a->ndim : *axis;
  if (ax < 0 || ax >= a->ndim) {
    pd_fail("axis %lld is out of bounds for %d dimensions", (long long)*axis, a->ndim);
    return false;
  }
  *axis = ax;
  return true;
}

pd_array *pd_take(const pd_array *a, const pd_array *idx, int64_t axis) {
  if (idx->ndim != 1 || (idx->dtype != PD_I64 && idx->size > 0))
    return pd_fail("indices must be a 1-D i64 array");
  if (!fix_axis(a, &axis)) return NULL;
  int64_t outer, len, inner, shape[PD_MAXDIM];
  split_axis(a, axis, &outer, &len, &inner);
  memcpy(shape, a->shape, sizeof shape);
  shape[axis] = idx->size;
  pd_array *src = pd_contig(a, a->dtype);
  pd_array *out = src ? pd_new(a->dtype, a->ndim, shape) : NULL;
  size_t chunk = (size_t)inner * pd_itemsize(a->dtype);
  for (int64_t k = 0; out && k < idx->size; k++) {
    int64_t i = pd_get_i(idx, k), j = i < 0 ? i + len : i;
    if (j < 0 || j >= len) {
      pd_free(out);
      out = NULL;
      pd_fail("index %lld is out of bounds for size %lld", (long long)i, (long long)len);
      break;
    }
    for (int64_t o = 0; o < outer; o++)
      memcpy((char *)pd_data(out) + (size_t)(o * idx->size + k) * chunk,
             (char *)pd_data(src) + (size_t)(o * len + j) * chunk, chunk);
  }
  pd_free(src);
  return out;
}

/* Boolean-mask selection: same-shape mask -> 1-D; 1-D mask -> rows. */
pd_array *pd_compress(const pd_array *a, const pd_array *mask) {
  if (mask->dtype != PD_BOOL) return pd_fail("mask must be a bool array");
  bool same = a->ndim == mask->ndim &&
              memcmp(a->shape, mask->shape, sizeof(int64_t) * (size_t)a->ndim) == 0;
  if (!same && !(mask->ndim == 1 && a->ndim >= 1 && a->shape[0] == mask->shape[0]))
    return pd_fail("mask shape does not match array");
  int64_t count = 0;
  for (int64_t i = 0; i < mask->size; i++) count += pd_get_i(mask, i);
  int64_t ix = 0;
  pd_array *idx = pd_new(PD_I64, 1, &count);
  if (!idx) return NULL;
  for (int64_t i = 0; i < mask->size; i++)
    if (pd_get_i(mask, i)) ((int64_t *)pd_data(idx))[ix++] = i;
  pd_array *src = same ? pd_reshape(a, 1, &a->size) : pd_view(a);
  pd_array *out = src ? pd_take(src, idx, 0) : NULL;
  pd_free(src);
  pd_free(idx);
  return out;
}

pd_array *pd_concat(pd_array *const *parts, int n, int64_t axis) {
  if (n <= 0) return pd_fail("concatenate needs at least one array");
  if (!fix_axis(parts[0], &axis)) return NULL;
  int64_t shape[PD_MAXDIM], total = 0;
  memcpy(shape, parts[0]->shape, sizeof shape);
  int dtype = parts[0]->dtype;
  for (int k = 0; k < n; k++) {
    if (parts[k]->ndim != parts[0]->ndim) return pd_fail("arrays differ in number of dimensions");
    for (int d = 0; d < parts[0]->ndim; d++)
      if (d != axis && parts[k]->shape[d] != shape[d])
        return pd_fail("array shapes differ outside the concatenation axis");
    total += parts[k]->shape[axis];
    dtype = pd_promote(dtype, parts[k]->dtype);
  }
  shape[axis] = total;
  pd_array *out = pd_new(dtype, parts[0]->ndim, shape);
  if (!out) return NULL;
  int64_t outer, len, inner, at = 0;
  split_axis(out, axis, &outer, &len, &inner);
  size_t item = pd_itemsize(dtype);
  for (int k = 0; k < n; k++) {
    pd_array *src = pd_contig(parts[k], dtype);
    if (!src) {
      pd_free(out);
      return NULL;
    }
    int64_t plen = parts[k]->shape[axis];
    for (int64_t o = 0; o < outer; o++)
      memcpy((char *)pd_data(out) + (size_t)((o * len + at) * inner) * item,
             (char *)pd_data(src) + (size_t)(o * plen * inner) * item,
             (size_t)(plen * inner) * item);
    at += plen;
    pd_free(src);
  }
  return out;
}

pd_array *pd_arange(double start, double stop, double step, bool integral) {
  if (step == 0 || !isfinite(start) || !isfinite(stop) || !isfinite(step))
    return pd_fail("arange needs finite bounds and a non-zero step");
  double want = ceil((stop - start) / step);
  if (want > (double)PD_MAX_ELEMENTS) return pd_fail("arange result too large");
  int64_t n = want > 0 ? (int64_t)want : 0;
  pd_array *out = pd_new(integral ? PD_I64 : PD_F64, 1, &n);
  if (!out) return NULL;
  for (int64_t i = 0; i < n; i++) {
    if (integral) ((int64_t *)pd_data(out))[i] = (int64_t)start + i * (int64_t)step;
    else ((double *)pd_data(out))[i] = start + (double)i * step;
  }
  return out;
}

pd_array *pd_linspace(double start, double stop, int64_t num) {
  if (num < 0) return pd_fail("linspace needs num >= 0");
  pd_array *out = pd_new(PD_F64, 1, &num);
  if (!out) return NULL;
  double *d = pd_data(out);
  double step = num > 1 ? (stop - start) / (double)(num - 1) : 0;
  for (int64_t i = 0; i < num; i++) d[i] = start + (double)i * step;
  if (num > 1) d[num - 1] = stop;
  return out;
}
