/* POORIA VM bindings for arrays, linear algebra and random numbers. */
#include "pd_vm.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- shared helpers --------------------------------------------------- */
Value pd_raise(VM *vm, const char *fmt, ...) {
  char msg[320];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  if (!vm->has_error) vm_raise_msg(vm, "data", "%s", msg);
  return val_nil();
}

/* The payload is added to the object's size so the collector's trigger
 * accounts for native memory, and subtracted again when it is swept. */
Value pd_foreign(VM *vm, const PdForeignClass *cls, void *ptr, size_t extra_bytes) {
  if (vm->bytes_alloc + extra_bytes > vm->next_gc) gc_collect(vm);
  PdForeign *f = (PdForeign *)gc_alloc(vm, sizeof *f, OBJ_FOREIGN);
  f->cls = cls;
  f->ptr = ptr;
  f->obj.size += extra_bytes;
  vm->bytes_alloc += extra_bytes;
  return val_obj(f);
}

void *pd_unwrap(VM *vm, Value v, const PdForeignClass *cls) {
  if (is_obj(v, OBJ_FOREIGN) && ((PdForeign *)v.o)->cls == cls) return ((PdForeign *)v.o)->ptr;
  pd_raise(vm, "expected a %s", cls->name);
  return NULL;
}

static void array_finalize(void *p) { pd_free(p); }

static void print_number(Buf *out, const pd_array *a, int64_t i) {
  if (a->dtype == PD_BOOL) buf_puts(out, pd_get_i(a, i) ? "true" : "false");
  else if (a->dtype == PD_I64) buf_printf(out, "%lld", (long long)pd_get_i(a, i));
  else {
    double x = pd_get_f(a, i);
    if (isfinite(x) && x == floor(x) && fabs(x) < 1e16) buf_printf(out, "%.1f", x);
    else buf_printf(out, "%.8g", x);
  }
}

/* NumPy-like nesting; long axes show the first and last three entries. */
static void print_axis(Buf *out, const pd_array *a, int dim, int64_t base, int64_t block) {
  if (dim == a->ndim) {
    print_number(out, a, base);
    return;
  }
  int64_t n = a->shape[dim], inner = n ? block / n : 0;
  buf_putc(out, '[');
  for (int64_t i = 0; i < n; i++) {
    if (a->size > 100 && n > 6 && i == 3) {
      buf_puts(out, dim + 1 == a->ndim ? ", ..." : ",\n...");
      i = n - 3;
    }
    if (i) buf_puts(out, dim + 1 == a->ndim ? ", " : ",\n");
    print_axis(out, a, dim + 1, base + i * inner, inner);
  }
  buf_putc(out, ']');
}

static void array_print(const void *p, Buf *out) {
  const pd_array *a = p;
  buf_puts(out, "array(");
  print_axis(out, a, 0, 0, a->size);
  buf_printf(out, ", dtype=%s)", pd_dtype_name(a->dtype));
}

const PdForeignClass PD_ARRAY_CLASS = {"NDArray", array_finalize, array_print};

Value pd_wrap_array(VM *vm, pd_array *arr) {
  if (!arr) return pd_raise(vm, "%s", pd_error());
  /* a view shares its buffer, so only the owner is charged for it */
  size_t extra = sizeof *arr + (arr->buf->refs == 1 ? arr->buf->nbytes : 0);
  return pd_foreign(vm, &PD_ARRAY_CLASS, arr, extra);
}

pd_array *pd_arg_array(VM *vm, Value v) { return pd_unwrap(vm, v, &PD_ARRAY_CLASS); }

int64_t pd_arg_int(VM *vm, Value v) {
  if (v.tag == VAL_INT) return v.i;
  pd_raise(vm, "expected an Int");
  return 0;
}
double pd_arg_num(VM *vm, Value v) {
  if (v.tag == VAL_NUM) return v.n;
  if (v.tag == VAL_INT) return (double)v.i;
  pd_raise(vm, "expected a Num");
  return 0;
}
bool pd_arg_bool(VM *vm, Value v) {
  if (v.tag == VAL_BOOL) return v.b;
  pd_raise(vm, "expected a Bool");
  return false;
}
const char *pd_arg_text(VM *vm, Value v) {
  if (is_obj(v, OBJ_STR)) return ((Str *)v.o)->bytes;
  pd_raise(vm, "expected a Text");
  return "";
}
List *pd_arg_list(VM *vm, Value v) {
  if (is_obj(v, OBJ_LIST)) return (List *)v.o;
  pd_raise(vm, "expected a List");
  return NULL;
}

Value pd_text(VM *vm, const char *s, size_t len) {
  if (len > 1u << 30) return pd_raise(vm, "text result too large");
  return val_obj(str_new(vm, s, (int)len));
}

List *pd_list_begin(VM *vm, int64_t n) {
  List *l = list_new(vm, n > 0 && n < (1 << 20) ? (int)n : 4);
  vm_push(vm, val_obj(l));
  return l;
}
Value pd_list_end(VM *vm) { return vm_pop(vm); }

static int shape_arg(VM *vm, Value v, int64_t *shape) {
  List *l = pd_arg_list(vm, v);
  if (!l) return -1;
  if (l->len > PD_MAXDIM) {
    pd_raise(vm, "at most %d dimensions are supported", PD_MAXDIM);
    return -1;
  }
  for (int i = 0; i < l->len; i++) shape[i] = pd_arg_int(vm, l->items[i]);
  return vm->has_error ? -1 : l->len;
}

#define ARR(var, i)                        \
  pd_array *var = pd_arg_array(vm, a[i]);  \
  if (!var) return val_nil()
#define CHECK() \
  if (vm->has_error) return val_nil()

/* ---- conversion from and to POORIA lists ------------------------------ */
typedef struct {
  int ndim;
  int64_t shape[PD_MAXDIM];
  bool has_num, has_int, has_bool, leaf_seen;
} scan_t;

static bool scan(VM *vm, Value v, int depth, scan_t *s) {
  if (is_obj(v, OBJ_LIST)) {
    List *l = (List *)v.o;
    if (depth >= PD_MAXDIM) return pd_raise(vm, "list nesting exceeds %d", PD_MAXDIM), false;
    if (depth == s->ndim && !s->leaf_seen) s->shape[s->ndim++] = l->len;
    else if (depth >= s->ndim || s->shape[depth] != l->len)
      return pd_raise(vm, "ragged nested list"), false;
    for (int i = 0; i < l->len; i++)
      if (!scan(vm, l->items[i], depth + 1, s)) return false;
    return true;
  }
  if (depth != s->ndim) return pd_raise(vm, "ragged nested list"), false;
  s->leaf_seen = true;
  if (v.tag == VAL_NUM) s->has_num = true;
  else if (v.tag == VAL_INT) s->has_int = true;
  else if (v.tag == VAL_BOOL) s->has_bool = true;
  else
    return pd_raise(vm, "array elements must be Num, Int or Bool (use DataFrame for missing values)"),
           false;
  return true;
}

static void fill(Value v, pd_array *out, int64_t *at) {
  if (is_obj(v, OBJ_LIST)) {
    List *l = (List *)v.o;
    for (int i = 0; i < l->len; i++) fill(l->items[i], out, at);
    return;
  }
  void *d = pd_data(out);
  double f = v.tag == VAL_NUM ? v.n : v.tag == VAL_INT ? (double)v.i : (double)v.b;
  int64_t k = (*at)++;
  switch (out->dtype) {
    case PD_BOOL: ((uint8_t *)d)[k] = f != 0; break;
    case PD_I64: ((int64_t *)d)[k] = v.tag == VAL_INT ? v.i : (int64_t)f; break;
    case PD_F32: ((float *)d)[k] = (float)f; break;
    default: ((double *)d)[k] = f;
  }
}

PD_NATIVE(n_array) {
  const char *want = pd_arg_text(vm, a[1]);
  CHECK();
  scan_t s = {0};
  if (!scan(vm, a[0], 0, &s)) return val_nil();
  int dtype = s.has_num ? PD_F64 : s.has_int ? PD_I64 : s.has_bool ? PD_BOOL : PD_F64;
  if (*want) {
    int asked = pd_dtype_parse(want);
    if (asked < 0) return pd_raise(vm, "%s", pd_error());
    if (asked == PD_I64 && s.has_num) {
      /* go through f64 so out-of-range values are rejected */
      dtype = PD_F64;
    } else dtype = asked;
  }
  pd_array *out = pd_new(dtype, s.ndim, s.shape);
  if (out) {
    int64_t at = 0;
    if (out->size) fill(a[0], out, &at);
    if (*want && out->dtype != pd_dtype_parse(want)) {
      pd_array *c = pd_astype(out, PD_I64);
      pd_free(out);
      out = c;
    }
  }
  return pd_wrap_array(vm, out);
}

static Value element(const pd_array *x, int64_t i) {
  if (x->dtype == PD_BOOL) return val_bool((int)pd_get_i(x, i));
  if (x->dtype == PD_I64) return val_int(pd_get_i(x, i));
  return val_num(pd_get_f(x, i));
}

static Value to_list(VM *vm, const pd_array *x, int dim, int64_t base, int64_t block) {
  if (dim == x->ndim) return element(x, base);
  int64_t n = x->shape[dim], inner = n ? block / n : 0;
  List *l = pd_list_begin(vm, n);
  for (int64_t i = 0; i < n; i++)
    list_push_value(vm, l, to_list(vm, x, dim + 1, base + i * inner, inner));
  return pd_list_end(vm);
}

PD_NATIVE(n_to_list) {
  ARR(x, 0);
  if (x->size > 10000000) return pd_raise(vm, "array too large to convert to a List");
  return to_list(vm, x, 0, 0, x->size);
}

PD_NATIVE(n_item) {
  ARR(x, 0);
  int64_t idx[PD_MAXDIM], flat = 0;
  int n = shape_arg(vm, a[1], idx);
  CHECK();
  if (x->size == 1 && n == 0) return element(x, 0);
  if (n != x->ndim) return pd_raise(vm, "expected %d indices, got %d", x->ndim, n);
  for (int i = 0; i < n; i++) {
    int64_t k = idx[i] < 0 ? idx[i] + x->shape[i] : idx[i];
    if (k < 0 || k >= x->shape[i]) return pd_raise(vm, "index %lld is out of bounds", (long long)idx[i]);
    flat = flat * x->shape[i] + k;
  }
  return element(x, flat);
}

PD_NATIVE(n_shape) {
  ARR(x, 0);
  int nd = x->ndim;
  int64_t shape[PD_MAXDIM];
  memcpy(shape, x->shape, sizeof shape);
  List *l = pd_list_begin(vm, nd);
  for (int i = 0; i < nd; i++) list_push_value(vm, l, val_int(shape[i]));
  return pd_list_end(vm);
}
PD_NATIVE(n_size) { ARR(x, 0); return val_int(x->size); }
PD_NATIVE(n_dtype) {
  ARR(x, 0);
  const char *d = pd_dtype_name(x->dtype);
  return pd_text(vm, d, strlen(d));
}

PD_NATIVE(n_full) {
  int64_t shape[PD_MAXDIM];
  int nd = shape_arg(vm, a[0], shape);
  double v = pd_arg_num(vm, a[1]);
  const char *dt = pd_arg_text(vm, a[2]);
  CHECK();
  int dtype = pd_dtype_parse(dt);
  if (dtype < 0) return pd_raise(vm, "%s", pd_error());
  pd_array *out = pd_new(dtype, nd, shape);
  if (out && v != 0) {
    void *d = pd_data(out);
    if (dtype == PD_I64 && !(v >= -9.2e18 && v <= 9.2e18)) {
      pd_free(out);
      return pd_raise(vm, "fill value does not fit in i64");
    }
    for (int64_t i = 0; i < out->size; i++) {
      if (dtype == PD_F64) ((double *)d)[i] = v;
      else if (dtype == PD_F32) ((float *)d)[i] = (float)v;
      else if (dtype == PD_I64) ((int64_t *)d)[i] = (int64_t)v;
      else ((uint8_t *)d)[i] = 1;
    }
  }
  return pd_wrap_array(vm, out);
}

PD_NATIVE(n_arange) {
  double s = pd_arg_num(vm, a[0]), e = pd_arg_num(vm, a[1]), st = pd_arg_num(vm, a[2]);
  bool integral = pd_arg_bool(vm, a[3]);
  CHECK();
  return pd_wrap_array(vm, pd_arange(s, e, st, integral));
}
PD_NATIVE(n_linspace) {
  double s = pd_arg_num(vm, a[0]), e = pd_arg_num(vm, a[1]);
  int64_t n = pd_arg_int(vm, a[2]);
  CHECK();
  return pd_wrap_array(vm, pd_linspace(s, e, n));
}

/* ---- operations ------------------------------------------------------- */
PD_NATIVE(n_binary) {
  const char *op = pd_arg_text(vm, a[0]);
  CHECK();
  ARR(x, 1);
  ARR(y, 2);
  return pd_wrap_array(vm, pd_binary(op, x, y));
}
PD_NATIVE(n_unary) {
  const char *op = pd_arg_text(vm, a[0]);
  CHECK();
  ARR(x, 1);
  return pd_wrap_array(vm, pd_unary(op, x));
}
PD_NATIVE(n_where) {
  ARR(c, 0);
  ARR(x, 1);
  ARR(y, 2);
  return pd_wrap_array(vm, pd_where(c, x, y));
}
PD_NATIVE(n_reduce) {
  const char *op = pd_arg_text(vm, a[0]);
  CHECK();
  ARR(x, 1);
  bool has = pd_arg_bool(vm, a[2]);
  int64_t axis = pd_arg_int(vm, a[3]), ddof = pd_arg_int(vm, a[4]);
  bool skip = pd_arg_bool(vm, a[5]);
  CHECK();
  return pd_wrap_array(vm, pd_reduce(op, x, has, axis, ddof, skip));
}
PD_NATIVE(n_quantile) {
  ARR(x, 0);
  double q = pd_arg_num(vm, a[1]);
  bool has = pd_arg_bool(vm, a[2]);
  int64_t axis = pd_arg_int(vm, a[3]);
  bool skip = pd_arg_bool(vm, a[4]);
  CHECK();
  return pd_wrap_array(vm, pd_quantile(x, q, has, axis, skip));
}
PD_NATIVE(n_scan) {
  const char *op = pd_arg_text(vm, a[0]);
  CHECK();
  ARR(x, 1);
  bool has = pd_arg_bool(vm, a[2]);
  int64_t axis = pd_arg_int(vm, a[3]);
  CHECK();
  return pd_wrap_array(vm, pd_scan(op, x, has, axis));
}
PD_NATIVE(n_sort) {
  ARR(x, 0);
  int64_t axis = pd_arg_int(vm, a[1]);
  bool arg = pd_arg_bool(vm, a[2]);
  CHECK();
  return pd_wrap_array(vm, pd_sort(x, axis, arg));
}
PD_NATIVE(n_unique) { ARR(x, 0); return pd_wrap_array(vm, pd_unique(x)); }
PD_NATIVE(n_histogram) {
  ARR(x, 0);
  ARR(e, 1);
  return pd_wrap_array(vm, pd_histogram(x, e));
}
PD_NATIVE(n_reshape) {
  ARR(x, 0);
  int64_t shape[PD_MAXDIM];
  int nd = shape_arg(vm, a[1], shape);
  CHECK();
  return pd_wrap_array(vm, pd_reshape(x, nd, shape));
}
PD_NATIVE(n_transpose) {
  ARR(x, 0);
  int64_t perm[PD_MAXDIM];
  int n = shape_arg(vm, a[1], perm);
  CHECK();
  if (n && n != x->ndim) return pd_raise(vm, "permutation must name every axis");
  return pd_wrap_array(vm, pd_transpose(x, n ? perm : NULL));
}
PD_NATIVE(n_slice) {
  ARR(x, 0);
  const char *spec = pd_arg_text(vm, a[1]);
  CHECK();
  return pd_wrap_array(vm, pd_slice(x, spec));
}
PD_NATIVE(n_assign) {
  ARR(dst, 0);
  ARR(src, 1);
  if (pd_assign(dst, src)) return pd_raise(vm, "%s", pd_error());
  return val_nil();
}
PD_NATIVE(n_take) {
  ARR(x, 0);
  ARR(idx, 1);
  int64_t axis = pd_arg_int(vm, a[2]);
  CHECK();
  return pd_wrap_array(vm, pd_take(x, idx, axis));
}
PD_NATIVE(n_compress) {
  ARR(x, 0);
  ARR(m, 1);
  return pd_wrap_array(vm, pd_compress(x, m));
}
PD_NATIVE(n_concat) {
  List *l = pd_arg_list(vm, a[0]);
  int64_t axis = pd_arg_int(vm, a[1]);
  CHECK();
  pd_array **parts = malloc(sizeof *parts * (size_t)(l->len ? l->len : 1));
  if (!parts) return pd_raise(vm, "out of memory");
  int n = 0;
  for (; n < l->len; n++)
    if (!(parts[n] = pd_arg_array(vm, l->items[n]))) break;
  pd_array *out = n == l->len ? pd_concat(parts, n, axis) : NULL;
  free(parts);
  CHECK();
  return pd_wrap_array(vm, out);
}
PD_NATIVE(n_astype) {
  ARR(x, 0);
  const char *dt = pd_arg_text(vm, a[1]);
  CHECK();
  int d = pd_dtype_parse(dt);
  if (d < 0) return pd_raise(vm, "%s", pd_error());
  return pd_wrap_array(vm, pd_astype(x, d));
}

/* ---- linear algebra --------------------------------------------------- */
PD_NATIVE(n_matmul) { ARR(x, 0); ARR(y, 1); return pd_wrap_array(vm, pd_matmul(x, y)); }
PD_NATIVE(n_solve) { ARR(x, 0); ARR(y, 1); return pd_wrap_array(vm, pd_solve(x, y)); }
PD_NATIVE(n_inv) { ARR(x, 0); return pd_wrap_array(vm, pd_inv(x)); }
PD_NATIVE(n_det) {
  ARR(x, 0);
  double d;
  if (pd_det(x, &d)) return pd_raise(vm, "%s", pd_error());
  return val_num(d);
}
PD_NATIVE(n_norm2) {
  ARR(x, 0);
  double d;
  if (pd_norm2(x, &d)) return pd_raise(vm, "%s", pd_error());
  return val_num(d);
}
PD_NATIVE(n_cholesky) { ARR(x, 0); return pd_wrap_array(vm, pd_cholesky(x)); }

static Value array_list(VM *vm, pd_array **parts, int n) {
  List *l = pd_list_begin(vm, n);
  for (int i = 0; i < n; i++) list_push_value(vm, l, pd_wrap_array(vm, parts[i]));
  return pd_list_end(vm);
}

PD_NATIVE(n_qr) {
  ARR(x, 0);
  pd_array *p[2];
  if (pd_qr(x, &p[0], &p[1])) return pd_raise(vm, "%s", pd_error());
  return array_list(vm, p, 2);
}
PD_NATIVE(n_svd) {
  ARR(x, 0);
  pd_array *p[3];
  if (pd_svd(x, &p[0], &p[1], &p[2])) return pd_raise(vm, "%s", pd_error());
  return array_list(vm, p, 3);
}
PD_NATIVE(n_eigh) {
  ARR(x, 0);
  pd_array *p[2];
  if (pd_eigh(x, &p[0], &p[1])) return pd_raise(vm, "%s", pd_error());
  return array_list(vm, p, 2);
}
PD_NATIVE(n_eigvals) {
  ARR(x, 0);
  pd_array *p[2];
  if (pd_eigvals(x, &p[0], &p[1])) return pd_raise(vm, "%s", pd_error());
  return array_list(vm, p, 2);
}
PD_NATIVE(n_lstsq) {
  ARR(x, 0);
  ARR(y, 1);
  pd_array *p[3];
  int64_t rank;
  if (pd_lstsq(x, y, &p[0], &p[1], &rank)) return pd_raise(vm, "%s", pd_error());
  int64_t shape = 0;
  p[2] = pd_new(PD_I64, 0, &shape);
  if (p[2]) *(int64_t *)pd_data(p[2]) = rank;
  return array_list(vm, p, 3);
}

/* ---- random ----------------------------------------------------------- */
static void rng_finalize(void *p) { free(p); }
static void rng_print(const void *p, Buf *out) {
  (void)p;
  buf_puts(out, "<rng pcg64>");
}
static const PdForeignClass RNG_CLASS = {"Rng", rng_finalize, rng_print};

PD_NATIVE(n_rng) {
  int64_t seed = pd_arg_int(vm, a[0]);
  CHECK();
  if (seed < 0) return pd_raise(vm, "seed must be >= 0");
  pd_rng *r = malloc(sizeof *r);
  if (!r) return pd_raise(vm, "out of memory");
  pd_rng_seed(r, (uint64_t)seed);
  return pd_foreign(vm, &RNG_CLASS, r, sizeof *r);
}
#define RNG(var, i)                               \
  pd_rng *var = pd_unwrap(vm, a[i], &RNG_CLASS);  \
  if (!var) return val_nil()

PD_NATIVE(n_rng_fill) {
  RNG(r, 0);
  const char *dist = pd_arg_text(vm, a[1]);
  double p0 = pd_arg_num(vm, a[2]), p1 = pd_arg_num(vm, a[3]);
  int64_t shape[PD_MAXDIM];
  int nd = shape_arg(vm, a[4], shape);
  CHECK();
  return pd_wrap_array(vm, pd_rng_fill(r, dist, p0, p1, nd, shape));
}
PD_NATIVE(n_rng_integers) {
  RNG(r, 0);
  int64_t lo = pd_arg_int(vm, a[1]), hi = pd_arg_int(vm, a[2]);
  int64_t shape[PD_MAXDIM];
  int nd = shape_arg(vm, a[3], shape);
  CHECK();
  return pd_wrap_array(vm, pd_rng_integers(r, lo, hi, nd, shape));
}
PD_NATIVE(n_rng_permutation) {
  RNG(r, 0);
  int64_t n = pd_arg_int(vm, a[1]);
  CHECK();
  if (n < 0) return pd_raise(vm, "permutation length must be >= 0");
  return pd_wrap_array(vm, pd_rng_permutation(r, n));
}

PD_NATIVE(n_build_info) {
  char info[160];
  snprintf(info, sizeof info, "openmp=%s simd=%s",
#ifdef _OPENMP
           "on",
#else
           "off",
#endif
#if defined(__AVX512F__)
           "avx512"
#elif defined(__AVX2__)
           "avx2"
#elif defined(__SSE2__)
           "sse2"
#elif defined(__ARM_NEON)
           "neon"
#else
           "scalar"
#endif
  );
  return pd_text(vm, info, strlen(info));
}

const NativeEntry pd_array_natives[] = {
    {"pd_array", n_array, 2}, {"pd_to_list", n_to_list, 1}, {"pd_item", n_item, 2},
    {"pd_shape", n_shape, 1}, {"pd_size", n_size, 1}, {"pd_dtype", n_dtype, 1},
    {"pd_full", n_full, 3}, {"pd_arange", n_arange, 4}, {"pd_linspace", n_linspace, 3},
    {"pd_binary", n_binary, 3}, {"pd_unary", n_unary, 2}, {"pd_where", n_where, 3},
    {"pd_reduce", n_reduce, 6}, {"pd_quantile", n_quantile, 5}, {"pd_scan", n_scan, 4},
    {"pd_sort", n_sort, 3}, {"pd_unique", n_unique, 1}, {"pd_histogram", n_histogram, 2},
    {"pd_reshape", n_reshape, 2}, {"pd_transpose", n_transpose, 2}, {"pd_slice", n_slice, 2},
    {"pd_assign", n_assign, 2}, {"pd_take", n_take, 3}, {"pd_compress", n_compress, 2},
    {"pd_concat", n_concat, 2}, {"pd_astype", n_astype, 2}, {"pd_matmul", n_matmul, 2},
    {"pd_solve", n_solve, 2}, {"pd_inv", n_inv, 1}, {"pd_det", n_det, 1},
    {"pd_norm2", n_norm2, 1}, {"pd_cholesky", n_cholesky, 1}, {"pd_qr", n_qr, 1},
    {"pd_svd", n_svd, 1}, {"pd_eigh", n_eigh, 1}, {"pd_eigvals", n_eigvals, 1},
    {"pd_lstsq", n_lstsq, 2}, {"pd_rng", n_rng, 1}, {"pd_rng_fill", n_rng_fill, 5},
    {"pd_rng_integers", n_rng_integers, 4}, {"pd_rng_permutation", n_rng_permutation, 2},
    {"pd_build_info", n_build_info, 0}, {NULL, NULL, 0}};

const NativeEntry *pd_native_find(const char *name) {
  if (strncmp(name, "pd_", 3) != 0 && strncmp(name, "pooriadb_", 9) != 0) return NULL;
  const NativeEntry *tables[] = {pd_array_natives, pd_frame_natives, pd_db_natives,
                                 pd_font_natives};
  for (size_t t = 0; t < sizeof tables / sizeof *tables; t++)
    for (const NativeEntry *e = tables[t]; e->name; e++)
      if (strcmp(e->name, name) == 0) return e;
  return NULL;
}
