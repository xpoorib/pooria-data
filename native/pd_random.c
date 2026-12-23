/* PCG64 (XSL-RR 128/64) seeded with NumPy's SeedSequence hash, so uniform
 * doubles match numpy.random.default_rng(seed).random() bit for bit. */
#include "pd_core.h"
#include <math.h>

static uint32_t hashmix(uint32_t v, uint32_t *c) {
  v ^= *c;
  *c *= 0x931e8875u;
  v *= *c;
  return v ^ (v >> 16);
}

static uint32_t mix(uint32_t x, uint32_t y) {
  uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
  return r ^ (r >> 16);
}

static void step(pd_rng *r) {
  const unsigned __int128 mult =
      ((unsigned __int128)0x2360ed051fc65da4ULL << 64) | 0x4385df649fccf645ULL;
  r->state = r->state * mult + r->inc;
}

void pd_rng_seed(pd_rng *r, uint64_t seed) {
  uint32_t entropy[2] = {(uint32_t)seed, (uint32_t)(seed >> 32)};
  int n = entropy[1] ? 2 : 1;
  uint32_t pool[4], c = 0x43b0d7e5u, words[8];
  for (int i = 0; i < 4; i++) pool[i] = hashmix(i < n ? entropy[i] : 0, &c);
  for (int s = 0; s < 4; s++)
    for (int d = 0; d < 4; d++)
      if (s != d) pool[d] = mix(pool[d], hashmix(pool[s], &c));
  c = 0x8b51f9ddu;
  for (int i = 0; i < 8; i++) {
    uint32_t v = pool[i % 4] ^ c;
    c *= 0x58f38dedu;
    v *= c;
    words[i] = v ^ (v >> 16);
  }
  uint64_t w[4];
  for (int i = 0; i < 4; i++) w[i] = words[2 * i] | ((uint64_t)words[2 * i + 1] << 32);
  unsigned __int128 initstate = ((unsigned __int128)w[0] << 64) | w[1];
  unsigned __int128 initseq = ((unsigned __int128)w[2] << 64) | w[3];
  r->state = 0;
  r->inc = (initseq << 1) | 1;
  step(r);
  r->state += initstate;
  step(r);
  r->has_spare = false;
}

uint64_t pd_rng_u64(pd_rng *r) {
  step(r);
  uint64_t x = (uint64_t)(r->state >> 64) ^ (uint64_t)r->state;
  unsigned rot = (unsigned)(r->state >> 122);
  return (x >> rot) | (x << ((-rot) & 63));
}

double pd_rng_double(pd_rng *r) { return (double)(pd_rng_u64(r) >> 11) * 0x1.0p-53; }

uint64_t pd_rng_below(pd_rng *r, uint64_t n) {
  uint64_t threshold = -n % n; /* rejection keeps the result unbiased */
  for (;;) {
    uint64_t x = pd_rng_u64(r);
    if (x >= threshold) return x % n;
  }
}

/* Marsaglia polar method. */
static double normal(pd_rng *r) {
  if (r->has_spare) {
    r->has_spare = false;
    return r->spare;
  }
  double u, v, s;
  do {
    u = 2 * pd_rng_double(r) - 1;
    v = 2 * pd_rng_double(r) - 1;
    s = u * u + v * v;
  } while (s >= 1 || s == 0);
  double f = sqrt(-2 * log(s) / s);
  r->spare = v * f;
  r->has_spare = true;
  return u * f;
}

pd_array *pd_rng_fill(pd_rng *r, const char *dist, double p0, double p1, int ndim,
                      const int64_t *shape) {
  int kind = dist[0]; /* "uniform", "normal", "exponential" */
  if (kind == 'n' && !(p1 >= 0)) return pd_fail("standard deviation must be >= 0");
  if (kind == 'e' && !(p0 > 0)) return pd_fail("scale must be > 0");
  pd_array *out = pd_new(PD_F64, ndim, shape);
  if (!out) return NULL;
  double *d = pd_data(out);
  for (int64_t i = 0; i < out->size; i++) {
    if (kind == 'u') d[i] = p0 + (p1 - p0) * pd_rng_double(r);
    else if (kind == 'n') d[i] = p0 + p1 * normal(r);
    else d[i] = -log1p(-pd_rng_double(r)) * p0;
  }
  return out;
}

pd_array *pd_rng_integers(pd_rng *r, int64_t low, int64_t high, int ndim, const int64_t *shape) {
  if (high <= low) return pd_fail("integers needs low < high");
  pd_array *out = pd_new(PD_I64, ndim, shape);
  if (!out) return NULL;
  uint64_t span = (uint64_t)high - (uint64_t)low;
  int64_t *d = pd_data(out);
  for (int64_t i = 0; i < out->size; i++) d[i] = (int64_t)((uint64_t)low + pd_rng_below(r, span));
  return out;
}

pd_array *pd_rng_permutation(pd_rng *r, int64_t n) {
  pd_array *out = pd_arange(0, (double)n, 1, true);
  if (!out) return NULL;
  int64_t *d = pd_data(out);
  for (int64_t i = out->size - 1; i > 0; i--) {
    int64_t j = (int64_t)pd_rng_below(r, (uint64_t)i + 1), t = d[i];
    d[i] = d[j];
    d[j] = t;
  }
  return out;
}
