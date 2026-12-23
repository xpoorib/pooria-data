/* DataFrame storage, construction, printing and ordering. */
#include "pd_frame.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

pd_column *pd_col_new(int type, int64_t n) {
  pd_column *c = por_calloc(1, sizeof *c);
  size_t cap = (size_t)(n > 0 ? n : 1);
  c->refs = 1;
  c->type = type;
  c->n = n;
  c->v.i = por_calloc(cap, 8); /* every element kind is 8 bytes */
  c->valid = por_calloc(cap, 1);
  return c;
}

pd_column *pd_col_ref(pd_column *c) {
  c->refs++;
  return c;
}

void pd_col_free(pd_column *c) {
  if (!c || --c->refs) return;
  if (c->type == COL_TEXT)
    for (int64_t i = 0; i < c->n; i++) free(c->v.s[i]);
  free(c->v.i);
  free(c->valid);
  free(c);
}

pd_frame *pd_frame_new(int64_t nrows) {
  pd_frame *f = por_calloc(1, sizeof *f);
  f->nrows = nrows;
  return f;
}

void pd_frame_free(pd_frame *f) {
  if (!f) return;
  for (int i = 0; i < f->ncols; i++) {
    free(f->names[i]);
    pd_col_free(f->cols[i]);
  }
  free(f->names);
  free(f->cols);
  free(f);
}

int pd_frame_find(const pd_frame *f, const char *name) {
  for (int i = 0; i < f->ncols; i++)
    if (strcmp(f->names[i], name) == 0) return i;
  return -1;
}

int pd_frame_add(pd_frame *f, const char *name, pd_column *c) {
  bool duplicate = pd_frame_find(f, name) >= 0;
  if (duplicate || (f->ncols && c->n != f->nrows)) {
    if (duplicate) pd_fail("duplicate column '%s'", name);
    else
      pd_fail("column '%s' has %lld rows, expected %lld", name, (long long)c->n,
              (long long)f->nrows);
    pd_col_free(c);
    return -1;
  }
  f->nrows = c->n;
  if (f->ncols == f->cap) {
    f->cap = f->cap ? f->cap * 2 : 8;
    f->names = por_realloc(f->names, sizeof *f->names * (size_t)f->cap);
    f->cols = por_realloc(f->cols, sizeof *f->cols * (size_t)f->cap);
  }
  f->names[f->ncols] = por_strdup(name);
  f->cols[f->ncols++] = c;
  return 0;
}

pd_frame *pd_frame_shallow(const pd_frame *f) {
  pd_frame *out = pd_frame_new(f->nrows);
  for (int i = 0; i < f->ncols; i++) pd_frame_add(out, f->names[i], pd_col_ref(f->cols[i]));
  return out;
}

void pd_col_set_text(pd_column *c, int64_t i, const char *s, size_t len) {
  c->v.s[i] = por_alloc(len + 1);
  memcpy(c->v.s[i], s, len);
  c->v.s[i][len] = 0;
  c->valid[i] = 1;
}

/* dst must be empty at d; int cells are widened into num columns. */
void pd_col_copy_cell(pd_column *dst, int64_t d, const pd_column *src, int64_t s) {
  if (!src->valid[s]) return;
  if (dst->type == COL_TEXT) pd_col_set_text(dst, d, src->v.s[s], strlen(src->v.s[s]));
  else {
    if (dst->type == COL_NUM && src->type != COL_NUM) dst->v.f[d] = (double)src->v.i[s];
    else dst->v.i[d] = src->v.i[s];
    dst->valid[d] = 1;
  }
}

pd_column *pd_col_take(const pd_column *c, const int64_t *rows, int64_t n) {
  pd_column *out = pd_col_new(c->type, n);
  for (int64_t k = 0; k < n; k++)
    if (rows[k] >= 0) pd_col_copy_cell(out, k, c, rows[k]);
  return out;
}

pd_frame *pd_frame_take(const pd_frame *f, const int64_t *rows, int64_t n) {
  pd_frame *out = pd_frame_new(n);
  for (int i = 0; i < f->ncols; i++)
    pd_frame_add(out, f->names[i], pd_col_take(f->cols[i], rows, n));
  out->nrows = n;
  return out;
}

/* ---- VM object -------------------------------------------------------- */
static size_t frame_bytes(const pd_frame *f) {
  size_t total = sizeof *f;
  for (int i = 0; i < f->ncols; i++) {
    const pd_column *c = f->cols[i];
    if (c->refs > 1) continue;
    total += (size_t)c->n * 9;
    if (c->type == COL_TEXT)
      for (int64_t r = 0; r < c->n; r++)
        if (c->v.s[r]) total += strlen(c->v.s[r]) + 17;
  }
  return total;
}

static const char *cell_text(const pd_column *c, int64_t i, char buf[32]) {
  if (!c->valid[i]) return "NA";
  if (c->type == COL_TEXT) return c->v.s[i];
  if (c->type == COL_BOOL) return c->v.i[i] ? "true" : "false";
  if (c->type == COL_NUM) snprintf(buf, 32, "%.10g", c->v.f[i]);
  else if (c->type == COL_INT) snprintf(buf, 32, "%lld", (long long)c->v.i[i]);
  else pd_format_time(c->v.i[i], buf);
  return buf;
}

static void frame_finalize(void *p) { pd_frame_free(p); }

/* Aligned table; more than 20 rows shows the first and last ten. */
static void frame_print(const void *p, Buf *out) {
  const pd_frame *f = p;
  buf_printf(out, "DataFrame %lld x %d\n", (long long)f->nrows, f->ncols);
  int *width = por_calloc((size_t)(f->ncols ? f->ncols : 1), sizeof *width);
  char tmp[32];
  bool cut = f->nrows > 20;
  int64_t shown = cut ? 20 : f->nrows;
  for (int c = 0; c < f->ncols; c++) {
    width[c] = (int)strlen(f->names[c]);
    for (int64_t k = 0; k < shown; k++) {
      int n = (int)strlen(cell_text(f->cols[c], cut && k >= 10 ? f->nrows - 20 + k : k, tmp));
      if (n > width[c]) width[c] = n > 40 ? 40 : n;
    }
  }
  for (int c = 0; c < f->ncols; c++)
    buf_printf(out, "%s%*s", c ? "  " : "", width[c], f->names[c]);
  for (int64_t k = 0; k < shown; k++) {
    int64_t r = cut && k >= 10 ? f->nrows - 20 + k : k;
    if (cut && k == 10) buf_puts(out, "\n...");
    buf_putc(out, '\n');
    for (int c = 0; c < f->ncols; c++)
      buf_printf(out, "%s%*.40s", c ? "  " : "", width[c], cell_text(f->cols[c], r, tmp));
  }
  free(width);
}

const PdForeignClass PD_FRAME_CLASS = {"DataFrame", frame_finalize, frame_print};

Value pd_wrap_frame(VM *vm, pd_frame *f) {
  if (!f) return pd_raise(vm, "%s", pd_error());
  return pd_foreign(vm, &PD_FRAME_CLASS, f, frame_bytes(f));
}

Value pd_col_value(VM *vm, const pd_column *c, int64_t i) {
  if (!c->valid[i]) return val_nil();
  switch (c->type) {
    case COL_NUM: return val_num(c->v.f[i]);
    case COL_INT: return val_int(c->v.i[i]);
    case COL_BOOL: return val_bool((int)c->v.i[i]);
    case COL_TEXT: return pd_text(vm, c->v.s[i], strlen(c->v.s[i]));
    default: {
      char t[32];
      pd_format_time(c->v.i[i], t);
      return pd_text(vm, t, strlen(t));
    }
  }
}

/* ---- construction from POORIA values ---------------------------------- */
const char *pd_clean_text(Value v) {
  if (!is_obj(v, OBJ_STR)) return NULL;
  Str *s = (Str *)v.o;
  return strlen(s->bytes) == (size_t)s->len ? s->bytes : NULL;
}

/* nil (and NaN) are missing. Int + Num gives num; other mixes are errors. */
pd_column *pd_col_from_list(const List *l) {
  bool num = false, integer = false, boolean = false, text = false;
  for (int i = 0; i < l->len; i++) {
    Value v = l->items[i];
    if (v.tag == VAL_NUM) num = true;
    else if (v.tag == VAL_INT) integer = true;
    else if (v.tag == VAL_BOOL) boolean = true;
    else if (pd_clean_text(v)) text = true;
    else if (v.tag != VAL_NIL)
      return pd_fail("column values must be Num, Int, Bool, Text or nil");
  }
  if ((num || integer) + boolean + text > 1) return pd_fail("column mixes incompatible types");
  int type = text ? COL_TEXT : boolean ? COL_BOOL : integer && !num ? COL_INT : COL_NUM;
  pd_column *c = pd_col_new(type, l->len);
  for (int i = 0; i < l->len; i++) {
    Value v = l->items[i];
    if (v.tag == VAL_NIL) continue;
    if (type == COL_TEXT) pd_col_set_text(c, i, pd_clean_text(v), strlen(pd_clean_text(v)));
    else if (type == COL_NUM) {
      double x = v.tag == VAL_NUM ? v.n : (double)v.i;
      c->v.f[i] = x;
      c->valid[i] = !isnan(x);
    } else {
      c->v.i[i] = type == COL_BOOL ? v.b : v.i;
      c->valid[i] = 1;
    }
  }
  return c;
}

static pd_column *col_from_array(const pd_array *a) {
  if (a->ndim != 1) return pd_fail("a column must be 1-dimensional");
  int type = a->dtype == PD_BOOL ? COL_BOOL : a->dtype == PD_I64 ? COL_INT : COL_NUM;
  pd_column *c = pd_col_new(type, a->size);
  for (int64_t i = 0; i < a->size; i++) {
    if (type == COL_NUM) {
      c->v.f[i] = pd_get_f(a, i);
      c->valid[i] = !isnan(c->v.f[i]);
    } else {
      c->v.i[i] = pd_get_i(a, i);
      c->valid[i] = 1;
    }
  }
  return c;
}

pd_column *pd_col_from_value(Value v) {
  if (is_obj(v, OBJ_LIST)) return pd_col_from_list((List *)v.o);
  if (is_obj(v, OBJ_FOREIGN) && ((PdForeign *)v.o)->cls == &PD_ARRAY_CLASS)
    return col_from_array(((PdForeign *)v.o)->ptr);
  return pd_fail("a column must be a List or a 1-D array");
}

pd_column **pd_columns_named(const pd_frame *f, const List *names) {
  pd_column **out = por_alloc(sizeof *out * (size_t)(names->len ? names->len : 1));
  for (int i = 0; i < names->len; i++) {
    const char *n = pd_clean_text(names->items[i]);
    int c = n ? pd_frame_find(f, n) : -1;
    if (c < 0) {
      free(out);
      return pd_fail("unknown column '%s'", n ? n : "?");
    }
    out[i] = f->cols[c];
  }
  return out;
}

/* ---- ordering --------------------------------------------------------- */
bool pd_comparable(const pd_column *a, const pd_column *b) {
  if (a->type == b->type) return true;
  return (a->type == COL_NUM && b->type == COL_INT) || (a->type == COL_INT && b->type == COL_NUM);
}

/* Both cells present and columns comparable. */
int pd_cmp_cell(const pd_column *a, int64_t i, const pd_column *b, int64_t j) {
  if (a->type == COL_TEXT) {
    int c = strcmp(a->v.s[i], b->v.s[j]); /* byte order = code point order */
    return (c > 0) - (c < 0);
  }
  if (a->type != COL_NUM && b->type != COL_NUM)
    return (a->v.i[i] > b->v.i[j]) - (a->v.i[i] < b->v.i[j]);
  double x = a->type == COL_NUM ? a->v.f[i] : (double)a->v.i[i];
  double y = b->type == COL_NUM ? b->v.f[j] : (double)b->v.i[j];
  return (x > y) - (x < y);
}

int pd_cmp_rows(const pd_sort_spec *s, int64_t i, int64_t j) {
  for (int k = 0; k < s->n; k++) {
    const pd_column *c = s->cols[k];
    if (!c->valid[i] || !c->valid[j]) {
      if (c->valid[i] != c->valid[j]) return c->valid[i] ? -1 : 1;
      continue;
    }
    int r = pd_cmp_cell(c, i, c, j);
    if (r) return s->ascending && !s->ascending[k] ? -r : r;
  }
  return 0;
}

static void merge_sort(const pd_sort_spec *s, int64_t *rows, int64_t *tmp, int64_t n) {
  if (n < 2) return;
  int64_t mid = n / 2;
  merge_sort(s, rows, tmp, mid);
  merge_sort(s, rows + mid, tmp, n - mid);
  if (pd_cmp_rows(s, rows[mid - 1], rows[mid]) <= 0) return;
  memcpy(tmp, rows, sizeof *tmp * (size_t)mid);
  int64_t i = 0, j = mid, k = 0;
  while (i < mid && j < n) rows[k++] = pd_cmp_rows(s, rows[j], tmp[i]) < 0 ? rows[j++] : tmp[i++];
  while (i < mid) rows[k++] = tmp[i++];
}

int64_t *pd_rows_alloc(int64_t n) {
  return por_alloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
}

int64_t *pd_sorted_rows(const pd_sort_spec *s, int64_t n) {
  int64_t *rows = pd_rows_alloc(n), *tmp = pd_rows_alloc(n);
  for (int64_t i = 0; i < n; i++) rows[i] = i;
  merge_sort(s, rows, tmp, n);
  free(tmp);
  return rows;
}
