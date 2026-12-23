/* Grouping, joins, resampling and rolling windows. */
#include "pd_frame.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- aggregation ------------------------------------------------------ */
enum { AG_SUM, AG_MEAN, AG_COUNT, AG_SIZE, AG_MIN, AG_MAX, AG_STD, AG_VAR, AG_MEDIAN, AG_FIRST,
       AG_LAST, AG_NUNIQUE, AG_N };
static const char *AG_NAMES[] = {"sum",  "mean", "count",  "size",  "min",  "max",
                                 "std",  "var",  "median", "first", "last", "nunique"};

static int agg_code(const char *name) {
  for (int i = 0; i < AG_N; i++)
    if (strcmp(name, AG_NAMES[i]) == 0) return i;
  pd_fail("unknown aggregation '%s'", name);
  return -1;
}

static int agg_type(int code, const pd_column *c) {
  bool numeric = c->type == COL_NUM || c->type == COL_INT || c->type == COL_BOOL;
  switch (code) {
    case AG_COUNT: case AG_SIZE: case AG_NUNIQUE: return COL_INT;
    case AG_MIN: case AG_MAX: case AG_FIRST: case AG_LAST: return c->type;
    default:
      if (!numeric) {
        pd_fail("'%s' needs a numeric column", AG_NAMES[code]);
        return -1;
      }
      return code == AG_SUM && c->type != COL_NUM ? COL_INT : COL_NUM;
  }
}

static double cell_num(const pd_column *c, int64_t i) {
  return c->type == COL_NUM ? c->v.f[i] : (double)c->v.i[i];
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Aggregate c over rows[0..n) into out[at], skipping missing values. */
static bool aggregate(int code, pd_column *c, const int64_t *rows, int64_t n, pd_column *out,
                      int64_t at) {
  int64_t count = 0, first = -1, last = -1, lo = -1, hi = -1;
  for (int64_t k = 0; k < n; k++) {
    int64_t r = rows[k];
    if (!c->valid[r]) continue;
    count++;
    if (first < 0) first = lo = hi = r;
    last = r;
    if (code == AG_MIN && pd_cmp_cell(c, r, c, lo) < 0) lo = r;
    if (code == AG_MAX && pd_cmp_cell(c, r, c, hi) > 0) hi = r;
  }
  switch (code) {
    case AG_COUNT: out->v.i[at] = count; break;
    case AG_SIZE: out->v.i[at] = n; break;
    case AG_MIN: case AG_MAX: case AG_FIRST: case AG_LAST: {
      int64_t r = code == AG_MIN ? lo : code == AG_MAX ? hi : code == AG_FIRST ? first : last;
      if (r >= 0) pd_col_copy_cell(out, at, c, r);
      return true;
    }
    case AG_NUNIQUE: {
      pd_column *present = pd_col_take(c, rows, n);
      pd_sort_spec spec = {1, &present, NULL};
      int64_t *s = pd_sorted_rows(&spec, n), u = 0;
      for (int64_t k = 0; k < count; k++)
        u += k == 0 || pd_cmp_cell(present, s[k], present, s[k - 1]) != 0;
      out->v.i[at] = u;
      free(s);
      pd_col_free(present);
      break;
    }
    default: {
      if (code == AG_SUM && out->type == COL_INT) {
        int64_t total = 0;
        for (int64_t k = 0; k < n; k++)
          if (c->valid[rows[k]] && __builtin_add_overflow(total, c->v.i[rows[k]], &total))
            return pd_fail("integer overflow in sum"), false;
        out->v.i[at] = total;
        break;
      }
      double *x = por_alloc(sizeof *x * (size_t)(count ? count : 1));
      int64_t m = 0;
      double sum = 0, comp = 0;
      for (int64_t k = 0; k < n; k++)
        if (c->valid[rows[k]]) {
          double v = x[m++] = cell_num(c, rows[k]);
          double t = sum + v; /* Neumaier compensated summation */
          if (isfinite(t)) comp += fabs(sum) >= fabs(v) ? (sum - t) + v : (v - t) + sum;
          sum = t;
        }
      sum += comp;
      double r = sum;
      bool present = true;
      if (code == AG_MEAN) {
        present = m > 0;
        r = sum / (double)m;
      } else if (code == AG_VAR || code == AG_STD) {
        present = m > 1;
        if (present) {
          double mean = sum / (double)m, s2 = 0, s1 = 0;
          for (int64_t k = 0; k < m; k++) {
            s2 += (x[k] - mean) * (x[k] - mean);
            s1 += x[k] - mean;
          }
          r = (s2 - s1 * s1 / (double)m) / (double)(m - 1);
          if (code == AG_STD) r = sqrt(r < 0 ? 0 : r);
        }
      } else if (code == AG_MEDIAN) {
        present = m > 0;
        if (present) {
          qsort(x, (size_t)m, sizeof *x, cmp_double);
          r = m % 2 ? x[m / 2] : x[m / 2 - 1] / 2 + x[m / 2] / 2;
        }
      }
      free(x);
      if (!present || isnan(r)) return true; /* stays missing */
      out->v.f[at] = r;
    }
  }
  out->valid[at] = 1;
  return true;
}

/* Group g is the contiguous run rows[start[g] .. start[g+1]). */
static bool add_aggregates(pd_frame *out, const pd_frame *f, const List *cols, const List *aggs,
                           const int64_t *rows, const int64_t *start, int64_t groups) {
  if (cols->len != aggs->len) return pd_fail("one aggregation is needed per column"), false;
  for (int a = 0; a < cols->len; a++) {
    const char *name = pd_clean_text(cols->items[a]), *agg = pd_clean_text(aggs->items[a]);
    int c = name ? pd_frame_find(f, name) : -1;
    if (c < 0) return pd_fail("unknown column '%s'", name ? name : "?"), false;
    int code = agg_code(agg ? agg : "?");
    if (code < 0) return false;
    int type = agg_type(code, f->cols[c]);
    if (type < 0) return false;
    pd_column *col = pd_col_new(type, groups);
    for (int64_t g = 0; g < groups; g++)
      if (!aggregate(code, f->cols[c], rows + start[g], start[g + 1] - start[g], col, g)) {
        pd_col_free(col);
        return false;
      }
    char label[256];
    snprintf(label, sizeof label, "%s_%s", name, agg);
    if (pd_frame_add(out, label, col)) return false;
  }
  return true;
}

/* Groups are sorted by key; rows with a missing key are dropped. */
pd_frame *pd_group_by(const pd_frame *f, const List *keys, const List *cols, const List *aggs) {
  if (!keys->len) return pd_fail("groupby needs at least one key column");
  pd_column **kc = pd_columns_named(f, keys);
  if (!kc) return NULL;
  pd_sort_spec spec = {keys->len, kc, NULL};
  int64_t *rows = pd_sorted_rows(&spec, f->nrows), n = 0, groups = 0;
  for (int64_t i = 0; i < f->nrows; i++) {
    bool present = true;
    for (int k = 0; k < keys->len; k++) present &= kc[k]->valid[rows[i]] != 0;
    if (present) rows[n++] = rows[i];
  }
  int64_t *start = pd_rows_alloc(n + 1), *first = pd_rows_alloc(n);
  for (int64_t i = 0; i < n; i++)
    if (i == 0 || pd_cmp_rows(&spec, rows[i - 1], rows[i]) != 0) {
      start[groups] = i;
      first[groups++] = rows[i];
    }
  start[groups] = n;
  pd_frame *out = pd_frame_new(groups);
  bool ok = true;
  for (int k = 0; ok && k < keys->len; k++)
    ok = !pd_frame_add(out, pd_clean_text(keys->items[k]), pd_col_take(kc[k], first, groups));
  if (!ok || !add_aggregates(out, f, cols, aggs, rows, start, groups)) {
    pd_frame_free(out);
    out = NULL;
  }
  free(rows), free(start), free(first), free(kc);
  return out;
}

/* ---- joins ------------------------------------------------------------ */
static int cmp_keys(pd_column **a, int64_t i, pd_column **b, int64_t j, int n) {
  for (int k = 0; k < n; k++) {
    int r = pd_cmp_cell(a[k], i, b[k], j);
    if (r) return r;
  }
  return 0;
}

static bool keys_present(pd_column **c, int64_t i, int n) {
  for (int k = 0; k < n; k++)
    if (!c[k]->valid[i]) return false;
  return true;
}

typedef struct {
  int64_t n, cap, *l, *r;
} pairs;

static bool push_pair(pairs *p, int64_t l, int64_t r) {
  if (p->n == p->cap) {
    if (p->cap >= (int64_t)1 << 26) return pd_fail("join result exceeds 67 million rows"), false;
    p->cap = p->cap ? p->cap * 2 : 64;
    p->l = por_realloc(p->l, sizeof *p->l * (size_t)p->cap);
    p->r = por_realloc(p->r, sizeof *p->r * (size_t)p->cap);
  }
  p->l[p->n] = l;
  p->r[p->n++] = r;
  return true;
}

/* For each probe row, emit its matches among `build` in original order. */
static bool match(pairs *out, pd_column **probe, int64_t nprobe, pd_column **build, int64_t nbuild,
                  int nk, bool keep_unmatched, bool swapped, uint8_t *used) {
  pd_sort_spec spec = {nk, build, NULL};
  int64_t *rows = pd_sorted_rows(&spec, nbuild), m = 0;
  for (int64_t i = 0; i < nbuild; i++)
    if (keys_present(build, rows[i], nk)) rows[m++] = rows[i];
  bool ok = true;
  for (int64_t i = 0; ok && i < nprobe; i++) {
    bool present = keys_present(probe, i, nk), found = false;
    int64_t lo = 0, hi = m;
    while (present && lo < hi) { /* lower bound */
      int64_t mid = (lo + hi) / 2;
      if (cmp_keys(build, rows[mid], probe, i, nk) < 0) lo = mid + 1;
      else hi = mid;
    }
    for (; ok && present && lo < m && cmp_keys(build, rows[lo], probe, i, nk) == 0; lo++) {
      found = true;
      if (used) used[rows[lo]] = 1;
      ok = swapped ? push_pair(out, rows[lo], i) : push_pair(out, i, rows[lo]);
    }
    if (ok && !found && keep_unmatched)
      ok = swapped ? push_pair(out, -1, i) : push_pair(out, i, -1);
  }
  free(rows);
  return ok;
}

/* SQL semantics: a missing key never matches anything. */
pd_frame *pd_merge(const pd_frame *l, const pd_frame *r, const List *on, const char *how) {
  bool inner = strcmp(how, "inner") == 0, left = strcmp(how, "left") == 0,
       right = strcmp(how, "right") == 0, outer = strcmp(how, "outer") == 0;
  if (!(inner || left || right || outer))
    return pd_fail("how must be inner, left, right or outer");
  if (!on->len) return pd_fail("merge needs at least one key column");
  int nk = on->len;
  pd_column **lk = pd_columns_named(l, on), **rk = lk ? pd_columns_named(r, on) : NULL;
  pairs p = {0};
  pd_frame *out = NULL;
  uint8_t *used = por_calloc((size_t)(r->nrows ? r->nrows : 1), 1);
  bool ok = lk && rk;
  for (int k = 0; ok && k < nk; k++)
    if (!pd_comparable(lk[k], rk[k])) {
      pd_fail("key columns have incompatible types");
      ok = false;
    }
  if (ok && right) ok = match(&p, rk, r->nrows, lk, l->nrows, nk, true, true, NULL);
  else if (ok) ok = match(&p, lk, l->nrows, rk, r->nrows, nk, left || outer, false, used);
  if (ok && outer)
    for (int64_t j = 0; ok && j < r->nrows; j++)
      if (!used[j]) ok = push_pair(&p, -1, j);
  if (ok) {
    pd_frame *keys = pd_frame_new(p.n); /* coalesced key columns */
    pd_column **kc = por_alloc(sizeof *kc * (size_t)nk);
    for (int k = 0; ok && k < nk; k++) {
      int type = lk[k]->type == rk[k]->type ? lk[k]->type : COL_NUM;
      kc[k] = pd_col_new(type, p.n);
      for (int64_t i = 0; i < p.n; i++) {
        if (p.l[i] >= 0) pd_col_copy_cell(kc[k], i, lk[k], p.l[i]);
        else pd_col_copy_cell(kc[k], i, rk[k], p.r[i]);
      }
      ok = !pd_frame_add(keys, pd_clean_text(on->items[k]), kc[k]);
    }
    out = pd_frame_new(p.n);
    for (int i = 0; ok && i < l->ncols; i++) {
      int k = pd_frame_find(keys, l->names[i]);
      char name[256];
      bool clash = k < 0 && pd_frame_find(r, l->names[i]) >= 0;
      snprintf(name, sizeof name, "%s%s", l->names[i], clash ? "_x" : "");
      ok = !pd_frame_add(out, name,
                         k >= 0 ? pd_col_ref(keys->cols[k]) : pd_col_take(l->cols[i], p.l, p.n));
    }
    for (int i = 0; ok && i < r->ncols; i++) {
      if (pd_frame_find(keys, r->names[i]) >= 0) continue;
      char name[256];
      snprintf(name, sizeof name, "%s%s", r->names[i],
               pd_frame_find(l, r->names[i]) >= 0 ? "_y" : "");
      ok = !pd_frame_add(out, name, pd_col_take(r->cols[i], p.r, p.n));
    }
    if (ok && outer) { /* outer joins are ordered by key, like pandas */
      pd_sort_spec spec = {nk, kc, NULL};
      int64_t *order = pd_sorted_rows(&spec, p.n);
      pd_frame *sorted = pd_frame_take(out, order, p.n);
      pd_frame_free(out);
      out = sorted;
      free(order);
    }
    if (!ok) {
      pd_frame_free(out);
      out = NULL;
    }
    pd_frame_free(keys);
    free(kc);
  }
  free(used), free(p.l), free(p.r), free(lk), free(rk);
  return out;
}

/* ---- time series ------------------------------------------------------ */
static int64_t floor_div(int64_t a, int64_t b) { return a / b - (a % b != 0 && (a ^ b) < 0); }

typedef struct {
  int64_t step, origin;
  int months; /* 0 for fixed-width bins */
  bool week;
} freq;

static bool parse_freq(const char *s, freq *f) {
  char *end;
  long n = strtol(s, &end, 10);
  if (end == s) n = 1;
  if (n <= 0 || n > 100000) return pd_fail("invalid frequency '%s'", s), false;
  static const struct { const char *u; int64_t ms; int months; } units[] = {
      {"s", 1000, 0},      {"min", 60000, 0},     {"h", 3600000, 0}, {"d", 86400000, 0},
      {"w", 604800000, 0}, {"mo", 0, 1},          {"y", 0, 12}};
  for (size_t i = 0; i < sizeof units / sizeof *units; i++)
    if (strcmp(end, units[i].u) == 0) {
      f->months = units[i].months * (int)n;
      f->step = units[i].ms * n;
      f->week = units[i].ms == 604800000;
      f->origin = f->week ? -3 * (int64_t)86400000 : 0; /* Monday 1969-12-29 */
      return true;
    }
  return pd_fail("invalid frequency '%s' (use s, min, h, d, w, mo or y)", s), false;
}

static int64_t bin_index(const freq *f, int64_t ms) {
  if (!f->months) return floor_div(ms - f->origin, f->step);
  char text[32];
  pd_format_time(ms, text);
  int y = atoi(text), m = atoi(text + 5);
  return floor_div((int64_t)(y - 1970) * 12 + m - 1, f->months);
}

static int64_t bin_start(const freq *f, int64_t k) {
  if (!f->months) return f->origin + k * f->step;
  int64_t months = k * f->months, years = floor_div(months, 12);
  char text[64];
  snprintf(text, sizeof text, "%04lld-%02d-01", (long long)(1970 + years),
           (int)(months - years * 12) + 1);
  int64_t ms = 0;
  pd_parse_time(text, &ms);
  return ms;
}

/* Left-closed, left-labelled bins from the first to the last observation,
 * including empty ones. Rows with a missing timestamp are dropped. */
pd_frame *pd_resample(const pd_frame *f, const char *time, const char *rule, const List *cols,
                      const List *aggs) {
  int t = pd_frame_find(f, time);
  if (t < 0 || f->cols[t]->type != COL_TIME) return pd_fail("'%s' is not a time column", time);
  freq q;
  if (!parse_freq(rule, &q)) return NULL;
  pd_column *tc = f->cols[t];
  pd_sort_spec spec = {1, &tc, NULL};
  int64_t *rows = pd_sorted_rows(&spec, f->nrows), n = 0;
  while (n < f->nrows && tc->valid[rows[n]]) n++;
  /* Like pandas' "start_day" origin: s/min/h/d bins count from midnight of
   * the first observation. Weeks start Monday; mo/y are calendar-aligned. */
  if (n && !q.months && !q.week) q.origin = floor_div(tc->v.i[rows[0]], 86400000) * 86400000;
  int64_t first = n ? bin_index(&q, tc->v.i[rows[0]]) : 0;
  int64_t bins = n ? bin_index(&q, tc->v.i[rows[n - 1]]) - first + 1 : 0;
  pd_frame *out = NULL;
  if (bins > 10000000) pd_fail("resample would create more than 10 million bins");
  else {
    int64_t *start = pd_rows_alloc(bins + 1), at = 0;
    pd_column *label = pd_col_new(COL_TIME, bins);
    for (int64_t b = 0; b < bins; b++) {
      start[b] = at;
      while (at < n && bin_index(&q, tc->v.i[rows[at]]) == first + b) at++;
      label->v.i[b] = bin_start(&q, first + b);
      label->valid[b] = 1;
    }
    start[bins] = n;
    out = pd_frame_new(bins);
    pd_frame_add(out, time, label);
    if (!add_aggregates(out, f, cols, aggs, rows, start, bins)) {
      pd_frame_free(out);
      out = NULL;
    }
    free(start);
  }
  free(rows);
  return out;
}

/* Trailing window over rows; NaN until min_periods values are present.
 * Each window is recomputed (O(n*window)) to avoid drift. */
pd_array *pd_rolling(const pd_column *c, int64_t window, const char *agg, int64_t min_periods) {
  int code = agg_code(agg);
  if (code < 0) return NULL;
  if (code == AG_SIZE || code == AG_FIRST || code == AG_LAST || code == AG_NUNIQUE)
    return pd_fail("rolling supports sum, mean, min, max, std, var, median and count");
  if (window < 1 || min_periods < 0 || min_periods > window)
    return pd_fail("rolling needs window >= 1 and 0 <= min_periods <= window");
  if (c->type == COL_TEXT || c->type == COL_TIME) return pd_fail("rolling needs a numeric column");
  pd_array *out = pd_new(PD_F64, 1, &c->n);
  if (!out) return NULL;
  int64_t *rows = pd_rows_alloc(c->n);
  for (int64_t i = 0; i < c->n; i++) rows[i] = i;
  pd_column *num = pd_col_new(COL_NUM, c->n);
  for (int64_t i = 0; i < c->n; i++) pd_col_copy_cell(num, i, c, i);
  pd_column *cell = pd_col_new(code == AG_COUNT ? COL_INT : COL_NUM, 1);
  for (int64_t i = 0; i < c->n; i++) {
    int64_t lo = i - window + 1 < 0 ? 0 : i - window + 1, seen = 0;
    /* As in pandas, rolling count applies min_periods to rows, not values. */
    for (int64_t k = lo; k <= i; k++) seen += code == AG_COUNT || c->valid[k];
    double r = NAN;
    if (seen >= min_periods) {
      cell->valid[0] = 0;
      aggregate(code, num, rows + lo, i - lo + 1, cell, 0);
      if (cell->valid[0]) r = cell_num(cell, 0);
    }
    ((double *)pd_data(out))[i] = r;
  }
  pd_col_free(cell);
  pd_col_free(num);
  free(rows);
  return out;
}
