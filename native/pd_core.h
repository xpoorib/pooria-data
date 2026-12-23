/* POORIA Data numerical core. Independent of the POORIA VM.
 *
 * Arrays are strided views over reference-counted buffers. Functions that
 * return a pointer return NULL on failure and leave a message in pd_error().
 */
#ifndef PD_CORE_H
#define PD_CORE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PD_MAXDIM 8
#define PD_MAX_ELEMENTS ((int64_t)1 << 31)

/* Order matters: promotion picks the larger (i64 + f32 -> f64 is special). */
typedef enum { PD_BOOL = 0, PD_I64, PD_F32, PD_F64 } pd_dtype;

typedef struct {
  int refs;
  size_t nbytes;
  void *data;
} pd_buf;

typedef struct {
  int dtype, ndim;
  int64_t shape[PD_MAXDIM];
  int64_t strides[PD_MAXDIM]; /* in elements, may be negative */
  int64_t offset, size;
  pd_buf *buf;
} pd_array;

const char *pd_error(void);
void *pd_fail(const char *fmt, ...); /* records the message, returns NULL */

size_t pd_itemsize(int dtype);
const char *pd_dtype_name(int dtype);
int pd_dtype_parse(const char *name); /* -1 on unknown */
int pd_promote(int a, int b);

pd_array *pd_new(int dtype, int ndim, const int64_t *shape); /* zeroed */
pd_array *pd_view(const pd_array *a);
void pd_free(pd_array *a);
static inline void *pd_data(const pd_array *a) {
  return (char *)a->buf->data + (size_t)a->offset * pd_itemsize(a->dtype);
}
bool pd_is_contiguous(const pd_array *a);
pd_array *pd_astype(const pd_array *a, int dtype); /* always a contiguous copy */
pd_array *pd_contig(const pd_array *a, int dtype); /* view when possible */
double pd_get_f(const pd_array *a, int64_t flat);
int64_t pd_get_i(const pd_array *a, int64_t flat);
int64_t pd_flat_offset(const pd_array *a, int64_t flat);

/* elementwise */
pd_array *pd_binary(const char *op, const pd_array *a, const pd_array *b);
pd_array *pd_unary(const char *op, const pd_array *a);
pd_array *pd_where(const pd_array *cond, const pd_array *a, const pd_array *b);

/* reductions and lane operations; axis is ignored unless has_axis */
pd_array *pd_reduce(const char *op, const pd_array *a, bool has_axis, int64_t axis,
                    int64_t ddof, bool skipnan);
pd_array *pd_quantile(const pd_array *a, double q, bool has_axis, int64_t axis, bool skipnan);
pd_array *pd_scan(const char *op, const pd_array *a, bool has_axis, int64_t axis);
pd_array *pd_sort(const pd_array *a, int64_t axis, bool argsort);
pd_array *pd_unique(const pd_array *a);
pd_array *pd_histogram(const pd_array *a, const pd_array *edges);

/* shape and selection */
pd_array *pd_reshape(const pd_array *a, int ndim, const int64_t *shape);
pd_array *pd_transpose(const pd_array *a, const int64_t *perm); /* perm NULL = reverse */
pd_array *pd_slice(const pd_array *a, const char *spec);
pd_array *pd_broadcast_to(const pd_array *a, int ndim, const int64_t *shape);
int pd_assign(pd_array *dst, const pd_array *src); /* broadcasting write; 0 ok */
pd_array *pd_take(const pd_array *a, const pd_array *idx, int64_t axis);
pd_array *pd_compress(const pd_array *a, const pd_array *mask);
pd_array *pd_concat(pd_array *const *parts, int n, int64_t axis);
pd_array *pd_arange(double start, double stop, double step, bool integral);
pd_array *pd_linspace(double start, double stop, int64_t num);

/* linear algebra (LAPACK/BLAS), float64 */
pd_array *pd_matmul(const pd_array *a, const pd_array *b);
pd_array *pd_solve(const pd_array *a, const pd_array *b);
pd_array *pd_inv(const pd_array *a);
int pd_det(const pd_array *a, double *out);
pd_array *pd_cholesky(const pd_array *a);
int pd_qr(const pd_array *a, pd_array **q, pd_array **r);
int pd_svd(const pd_array *a, pd_array **u, pd_array **s, pd_array **vt);
int pd_eigh(const pd_array *a, pd_array **w, pd_array **v);
int pd_eigvals(const pd_array *a, pd_array **re, pd_array **im);
int pd_lstsq(const pd_array *a, const pd_array *b, pd_array **x, pd_array **s, int64_t *rank);
int pd_norm2(const pd_array *a, double *out);

/* random: PCG64 seeded through NumPy's SeedSequence algorithm */
typedef struct {
  unsigned __int128 state, inc;
  bool has_spare;
  double spare;
} pd_rng;
void pd_rng_seed(pd_rng *r, uint64_t seed);
uint64_t pd_rng_u64(pd_rng *r);
double pd_rng_double(pd_rng *r);
uint64_t pd_rng_below(pd_rng *r, uint64_t n); /* n > 0, unbiased */
pd_array *pd_rng_fill(pd_rng *r, const char *dist, double p0, double p1, int ndim,
                      const int64_t *shape);
pd_array *pd_rng_integers(pd_rng *r, int64_t low, int64_t high, int ndim, const int64_t *shape);
pd_array *pd_rng_permutation(pd_rng *r, int64_t n);
#endif
