/* POORIA VM bindings for DataFrames. */
#include "pd_frame.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FRAME(var, i)                                     \
  pd_frame *var = pd_unwrap(vm, a[i], &PD_FRAME_CLASS);   \
  if (!var) return val_nil()
#define CHECK() \
  if (vm->has_error) return val_nil()
#define COLUMN(var, f, i)                                              \
  pd_column *var;                                                      \
  do {                                                                 \
    const char *n_ = pd_arg_text(vm, a[i]);                            \
    CHECK();                                                           \
    int c_ = pd_frame_find(f, n_);                                     \
    if (c_ < 0) return pd_raise(vm, "unknown column '%s'", n_);        \
    var = f->cols[c_];                                                 \
  } while (0)

PD_NATIVE(n_new) {
  List *names = pd_arg_list(vm, a[0]), *cols = pd_arg_list(vm, a[1]);
  CHECK();
  if (names->len != cols->len) return pd_raise(vm, "one name is needed per column");
  pd_frame *f = pd_frame_new(0);
  for (int i = 0; i < names->len; i++) {
    const char *n = pd_clean_text(names->items[i]);
    pd_column *c = n ? pd_col_from_value(cols->items[i]) : NULL;
    if (!n) pd_fail("column names must be Text");
    if (!c || pd_frame_add(f, n, c)) {
      pd_frame_free(f);
      return pd_raise(vm, "%s", pd_error());
    }
  }
  return pd_wrap_frame(vm, f);
}

PD_NATIVE(n_rows) { FRAME(f, 0); return val_int(f->nrows); }

static Value text_list(VM *vm, const pd_frame *f, bool types) {
  static const char *TYPES[] = {"num", "int", "bool", "text", "time"};
  List *l = pd_list_begin(vm, f->ncols);
  for (int i = 0; i < f->ncols; i++) {
    const char *s = types ? TYPES[f->cols[i]->type] : f->names[i];
    list_push_value(vm, l, pd_text(vm, s, strlen(s)));
  }
  return pd_list_end(vm);
}
PD_NATIVE(n_names) { FRAME(f, 0); return text_list(vm, f, false); }
PD_NATIVE(n_types) { FRAME(f, 0); return text_list(vm, f, true); }

PD_NATIVE(n_get) {
  FRAME(f, 0);
  int64_t row = pd_arg_int(vm, a[1]);
  CHECK();
  COLUMN(c, f, 2);
  if (row < 0) row += f->nrows;
  if (row < 0 || row >= f->nrows) return pd_raise(vm, "row is out of bounds");
  return pd_col_value(vm, c, row);
}
PD_NATIVE(n_column) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  List *l = pd_list_begin(vm, c->n);
  for (int64_t i = 0; i < c->n; i++) list_push_value(vm, l, pd_col_value(vm, c, i));
  return pd_list_end(vm);
}

/* Missing values become NaN (so an int/bool column with gaps becomes f64). */
PD_NATIVE(n_matrix) {
  FRAME(f, 0);
  List *names = pd_arg_list(vm, a[1]);
  bool vector = pd_arg_bool(vm, a[2]);
  CHECK();
  if (vector && names->len != 1) return pd_raise(vm, "a vector comes from exactly one column");
  pd_column **cols = pd_columns_named(f, names);
  if (!cols) return pd_raise(vm, "%s", pd_error());
  int dtype = names->len ? PD_BOOL : PD_F64;
  for (int i = 0; i < names->len; i++) {
    const pd_column *c = cols[i];
    bool gaps = false;
    for (int64_t r = 0; r < c->n; r++) gaps |= !c->valid[r];
    if (c->type == COL_TEXT || (c->type == COL_TIME && gaps)) {
      free(cols);
      return pd_raise(vm, "text columns (and time columns with gaps) cannot become arrays");
    }
    int t = c->type == COL_NUM || gaps ? PD_F64 : c->type == COL_BOOL ? PD_BOOL : PD_I64;
    dtype = pd_promote(dtype, t);
  }
  int64_t shape[2] = {f->nrows, names->len};
  pd_array *out = pd_new(dtype, vector ? 1 : 2, shape);
  if (out)
    for (int i = 0; i < names->len; i++)
      for (int64_t r = 0; r < f->nrows; r++) {
        int64_t k = r * names->len + i;
        const pd_column *c = cols[i];
        if (dtype == PD_F64)
          ((double *)pd_data(out))[k] =
              !c->valid[r] ? NAN : c->type == COL_NUM ? c->v.f[r] : (double)c->v.i[r];
        else if (dtype == PD_I64) ((int64_t *)pd_data(out))[k] = c->v.i[r];
        else ((uint8_t *)pd_data(out))[k] = (uint8_t)c->v.i[r];
      }
  free(cols);
  return pd_wrap_array(vm, out);
}

PD_NATIVE(n_select) {
  FRAME(f, 0);
  List *names = pd_arg_list(vm, a[1]);
  CHECK();
  pd_column **cols = pd_columns_named(f, names);
  if (!cols) return pd_raise(vm, "%s", pd_error());
  pd_frame *out = pd_frame_new(f->nrows);
  for (int i = 0; i < names->len; i++)
    if (pd_frame_add(out, pd_clean_text(names->items[i]), pd_col_ref(cols[i]))) {
      pd_frame_free(out);
      out = NULL;
      break;
    }
  free(cols);
  return pd_wrap_frame(vm, out);
}

PD_NATIVE(n_rename) {
  FRAME(f, 0);
  const char *from = pd_arg_text(vm, a[1]), *to = pd_arg_text(vm, a[2]);
  CHECK();
  int c = pd_frame_find(f, from), d = pd_frame_find(f, to);
  if (c < 0) return pd_raise(vm, "unknown column '%s'", from);
  if (d >= 0 && d != c) return pd_raise(vm, "duplicate column '%s'", to);
  pd_frame *out = pd_frame_shallow(f);
  free(out->names[c]);
  out->names[c] = por_strdup(to);
  return pd_wrap_frame(vm, out);
}

static Value with_column(VM *vm, const pd_frame *f, const char *name, pd_column *col) {
  if (f->ncols && col->n != f->nrows) {
    pd_col_free(col);
    return pd_raise(vm, "new column length does not match the frame");
  }
  pd_frame *out = pd_frame_shallow(f);
  int c = pd_frame_find(out, name);
  if (c >= 0) {
    pd_col_free(out->cols[c]);
    out->cols[c] = col;
  } else pd_frame_add(out, name, col);
  return pd_wrap_frame(vm, out);
}

PD_NATIVE(n_with) {
  FRAME(f, 0);
  const char *name = pd_arg_text(vm, a[1]);
  CHECK();
  pd_column *col = pd_col_from_value(a[2]);
  if (!col) return pd_raise(vm, "%s", pd_error());
  return with_column(vm, f, name, col);
}

/* Convert a text column of ISO-8601 strings to time. */
PD_NATIVE(n_to_time) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  if (c->type == COL_TIME) return pd_wrap_frame(vm, pd_frame_shallow(f));
  if (c->type != COL_TEXT) return pd_raise(vm, "only text columns can be parsed as time");
  pd_column *t = pd_col_new(COL_TIME, c->n);
  for (int64_t i = 0; i < c->n; i++) {
    if (!c->valid[i]) continue;
    if (!pd_parse_time(c->v.s[i], &t->v.i[i])) {
      pd_raise(vm, "row %lld: '%s' is not an ISO-8601 time", (long long)i, c->v.s[i]);
      pd_col_free(t);
      return val_nil();
    }
    t->valid[i] = 1;
  }
  return with_column(vm, f, pd_arg_text(vm, a[1]), t);
}

PD_NATIVE(n_take) {
  FRAME(f, 0);
  pd_array *idx = pd_arg_array(vm, a[1]);
  if (!idx) return val_nil();
  if (idx->ndim != 1 || (idx->dtype != PD_I64 && idx->size))
    return pd_raise(vm, "row indices must be a 1-D i64 array");
  int64_t *rows = pd_rows_alloc(idx->size);
  for (int64_t i = 0; i < idx->size; i++) {
    int64_t r = pd_get_i(idx, i);
    if (r < 0) r += f->nrows;
    if (r < 0 || r >= f->nrows) {
      free(rows);
      return pd_raise(vm, "row is out of bounds");
    }
    rows[i] = r;
  }
  pd_frame *out = pd_frame_take(f, rows, idx->size);
  free(rows);
  return pd_wrap_frame(vm, out);
}
PD_NATIVE(n_slice) {
  FRAME(f, 0);
  int64_t lo = pd_arg_int(vm, a[1]), hi = pd_arg_int(vm, a[2]);
  CHECK();
  if (lo < 0) lo = lo + f->nrows < 0 ? 0 : lo + f->nrows;
  if (hi < 0) hi += f->nrows;
  if (hi > f->nrows) hi = f->nrows;
  int64_t n = hi > lo ? hi - lo : 0;
  int64_t *rows = pd_rows_alloc(n);
  for (int64_t i = 0; i < n; i++) rows[i] = lo + i;
  pd_frame *out = pd_frame_take(f, rows, n);
  free(rows);
  return pd_wrap_frame(vm, out);
}
PD_NATIVE(n_filter) {
  FRAME(f, 0);
  pd_array *m = pd_arg_array(vm, a[1]);
  if (!m) return val_nil();
  if (m->ndim != 1 || m->dtype != PD_BOOL || m->size != f->nrows)
    return pd_raise(vm, "filter needs a bool array with one entry per row");
  int64_t *rows = pd_rows_alloc(f->nrows), n = 0;
  for (int64_t i = 0; i < f->nrows; i++)
    if (pd_get_i(m, i)) rows[n++] = i;
  pd_frame *out = pd_frame_take(f, rows, n);
  free(rows);
  return pd_wrap_frame(vm, out);
}

/* Vectorised column-vs-value test; missing cells never match. */
PD_NATIVE(n_compare) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  const char *op = pd_arg_text(vm, a[2]);
  CHECK();
  Value v = a[3];
  static const char *OPS[] = {"eq", "ne", "lt", "le", "gt", "ge", "contains", "starts_with", "isin"};
  int code = -1;
  for (int i = 0; i < 9; i++)
    if (strcmp(op, OPS[i]) == 0) code = i;
  if (code < 0) return pd_raise(vm, "unknown comparison '%s'", op);
  pd_column *other;
  if (code == 8) {
    if (!is_obj(v, OBJ_LIST)) return pd_raise(vm, "isin needs a List");
    other = pd_col_from_list((List *)v.o);
  } else {
    List one = {.items = &v, .len = 1, .cap = 1};
    other = pd_col_from_list(&one);
  }
  if (!other) return pd_raise(vm, "%s", pd_error());
  if (c->type == COL_TIME && other->type == COL_TEXT) {
    pd_column *t = pd_col_new(COL_TIME, other->n);
    for (int64_t i = 0; i < other->n; i++)
      if (other->valid[i] && !(t->valid[i] = pd_parse_time(other->v.s[i], &t->v.i[i]))) {
        pd_col_free(t);
        pd_col_free(other);
        return pd_raise(vm, "not an ISO-8601 time");
      }
    pd_col_free(other);
    other = t;
  }
  bool any = false;
  for (int64_t i = 0; i < other->n; i++) any |= other->valid[i];
  if ((any && !pd_comparable(c, other)) || ((code == 6 || code == 7) && c->type != COL_TEXT)) {
    pd_col_free(other);
    return pd_raise(vm, "comparison value does not match the column type");
  }
  pd_array *out = pd_new(PD_BOOL, 1, &c->n);
  if (out)
    for (int64_t i = 0; i < c->n; i++) {
      bool hit = false;
      for (int64_t k = 0; c->valid[i] && k < other->n && !hit; k++) {
        if (!other->valid[k]) continue;
        if (code == 6) hit = strstr(c->v.s[i], other->v.s[k]) != NULL;
        else if (code == 7) hit = strncmp(c->v.s[i], other->v.s[k], strlen(other->v.s[k])) == 0;
        else {
          int r = pd_cmp_cell(c, i, other, k);
          hit = code == 0 || code == 8 ? r == 0
                : code == 1 ? r != 0 : code == 2 ? r < 0 : code == 3 ? r <= 0
                : code == 4 ? r > 0 : r >= 0;
        }
      }
      ((uint8_t *)pd_data(out))[i] = hit;
    }
  pd_col_free(other);
  return pd_wrap_array(vm, out);
}

PD_NATIVE(n_isna) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  pd_array *out = pd_new(PD_BOOL, 1, &c->n);
  if (out)
    for (int64_t i = 0; i < c->n; i++) ((uint8_t *)pd_data(out))[i] = !c->valid[i];
  return pd_wrap_array(vm, out);
}

PD_NATIVE(n_dropna) {
  FRAME(f, 0);
  List *names = pd_arg_list(vm, a[1]);
  CHECK();
  pd_column **cols = pd_columns_named(f, names);
  if (!cols) return pd_raise(vm, "%s", pd_error());
  int nc = names->len ? names->len : f->ncols;
  int64_t *rows = pd_rows_alloc(f->nrows), n = 0;
  for (int64_t r = 0; r < f->nrows; r++) {
    bool ok = true;
    for (int i = 0; i < nc; i++) ok &= (names->len ? cols[i] : f->cols[i])->valid[r] != 0;
    if (ok) rows[n++] = r;
  }
  pd_frame *out = pd_frame_take(f, rows, n);
  free(rows), free(cols);
  return pd_wrap_frame(vm, out);
}

PD_NATIVE(n_fillna) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  Value v = a[2];
  List one = {.items = &v, .len = 1, .cap = 1};
  pd_column *value = pd_col_from_list(&one);
  if (!value) return pd_raise(vm, "%s", pd_error());
  if (c->type == COL_TIME && value->type == COL_TEXT && value->valid[0]) {
    int64_t ms;
    if (pd_parse_time(value->v.s[0], &ms)) {
      pd_col_free(value);
      value = pd_col_new(COL_TIME, 1);
      value->v.i[0] = ms;
      value->valid[0] = 1;
    }
  }
  /* an int column filled with a Num is promoted to num */
  int type = c->type == COL_INT && value->type == COL_NUM ? COL_NUM : c->type;
  if (value->valid[0] && value->type != type && !(type == COL_NUM && value->type == COL_INT)) {
    pd_col_free(value);
    return pd_raise(vm, "fill value does not match the column type");
  }
  pd_column *out = pd_col_new(type, c->n);
  for (int64_t i = 0; i < c->n; i++) {
    if (c->valid[i]) pd_col_copy_cell(out, i, c, i);
    else pd_col_copy_cell(out, i, value, 0);
  }
  pd_col_free(value);
  return with_column(vm, f, pd_arg_text(vm, a[1]), out);
}

/* Forward (or backward) fill of missing values. */
PD_NATIVE(n_ffill) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  bool backward = pd_arg_bool(vm, a[2]);
  CHECK();
  int64_t *rows = pd_rows_alloc(c->n), last = -1;
  for (int64_t k = 0; k < c->n; k++) {
    int64_t i = backward ? c->n - 1 - k : k;
    if (c->valid[i]) last = i;
    rows[i] = last;
  }
  pd_column *out = pd_col_take(c, rows, c->n);
  free(rows);
  return with_column(vm, f, pd_arg_text(vm, a[1]), out);
}

PD_NATIVE(n_shift) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  int64_t periods = pd_arg_int(vm, a[2]);
  const char *name = pd_arg_text(vm, a[3]);
  CHECK();
  int64_t *rows = pd_rows_alloc(c->n);
  for (int64_t i = 0; i < c->n; i++)
    rows[i] = periods <= i && periods > i - c->n ? i - periods : -1;
  pd_column *out = pd_col_take(c, rows, c->n);
  free(rows);
  return with_column(vm, f, name, out);
}

PD_NATIVE(n_rolling) {
  FRAME(f, 0);
  COLUMN(c, f, 1);
  int64_t window = pd_arg_int(vm, a[2]);
  const char *agg = pd_arg_text(vm, a[3]);
  int64_t min_periods = pd_arg_int(vm, a[4]);
  CHECK();
  return pd_wrap_array(vm, pd_rolling(c, window, agg, min_periods));
}

PD_NATIVE(n_sort) {
  FRAME(f, 0);
  List *names = pd_arg_list(vm, a[1]), *asc = pd_arg_list(vm, a[2]);
  CHECK();
  if (asc->len != names->len) return pd_raise(vm, "one direction is needed per sort column");
  pd_column **cols = pd_columns_named(f, names);
  if (!cols) return pd_raise(vm, "%s", pd_error());
  bool *up = por_alloc(sizeof *up * (size_t)(asc->len ? asc->len : 1));
  for (int i = 0; i < asc->len; i++) up[i] = asc->items[i].tag == VAL_BOOL && asc->items[i].b;
  pd_sort_spec spec = {names->len, cols, up};
  int64_t *rows = pd_sorted_rows(&spec, f->nrows);
  pd_frame *out = pd_frame_take(f, rows, f->nrows);
  free(rows), free(cols), free(up);
  return pd_wrap_frame(vm, out);
}

PD_NATIVE(n_groupby) {
  FRAME(f, 0);
  List *keys = pd_arg_list(vm, a[1]), *cols = pd_arg_list(vm, a[2]), *aggs = pd_arg_list(vm, a[3]);
  CHECK();
  return pd_wrap_frame(vm, pd_group_by(f, keys, cols, aggs));
}
PD_NATIVE(n_merge) {
  FRAME(l, 0);
  FRAME(r, 1);
  List *on = pd_arg_list(vm, a[2]);
  const char *how = pd_arg_text(vm, a[3]);
  CHECK();
  return pd_wrap_frame(vm, pd_merge(l, r, on, how));
}
PD_NATIVE(n_resample) {
  FRAME(f, 0);
  const char *time = pd_arg_text(vm, a[1]), *rule = pd_arg_text(vm, a[2]);
  List *cols = pd_arg_list(vm, a[3]), *aggs = pd_arg_list(vm, a[4]);
  CHECK();
  return pd_wrap_frame(vm, pd_resample(f, time, rule, cols, aggs));
}

/* Stack frames with the same column names (in any order). */
PD_NATIVE(n_concat) {
  List *l = pd_arg_list(vm, a[0]);
  CHECK();
  if (!l->len) return pd_raise(vm, "concat needs at least one frame");
  pd_frame **in = por_alloc(sizeof *in * (size_t)l->len);
  pd_frame *out = NULL;
  int64_t total = 0;
  for (int i = 0; i < l->len; i++) {
    if (!(in[i] = pd_unwrap(vm, l->items[i], &PD_FRAME_CLASS))) goto done;
    total += in[i]->nrows;
    if (in[i]->ncols != in[0]->ncols || total > PD_MAX_ELEMENTS) {
      pd_raise(vm, "frames have different columns");
      goto done;
    }
  }
  out = pd_frame_new(total);
  for (int c = 0; c < in[0]->ncols; c++) {
    int type = -1;
    for (int i = 0; i < l->len; i++) {
      int k = pd_frame_find(in[i], in[0]->names[c]);
      if (k < 0) {
        pd_raise(vm, "frames have different columns");
        goto done;
      }
      int t = in[i]->cols[k]->type;
      if (type < 0 || type == t) type = t;
      else if ((type == COL_INT && t == COL_NUM) || (type == COL_NUM && t == COL_INT)) type = COL_NUM;
      else {
        pd_raise(vm, "column '%s' has incompatible types", in[0]->names[c]);
        goto done;
      }
    }
    pd_column *col = pd_col_new(type, total);
    int64_t at = 0;
    for (int i = 0; i < l->len; i++) {
      pd_column *src = in[i]->cols[pd_frame_find(in[i], in[0]->names[c])];
      for (int64_t r = 0; r < src->n; r++) pd_col_copy_cell(col, at++, src, r);
    }
    pd_frame_add(out, in[0]->names[c], col);
  }
done:
  free(in);
  if (vm->has_error) {
    pd_frame_free(out);
    return val_nil();
  }
  return pd_wrap_frame(vm, out);
}

/* ---- text formats ----------------------------------------------------- */
static bool delimiter_ok(VM *vm, const char *delim) {
  if (strlen(delim) == 1 && !strchr("\"\r\n", delim[0])) return true;
  pd_raise(vm, "delimiter must be a single character");
  return false;
}
PD_NATIVE(n_read_csv) {
  const char *text = pd_arg_text(vm, a[0]), *delim = pd_arg_text(vm, a[1]);
  CHECK();
  if (!delimiter_ok(vm, delim)) return val_nil();
  size_t len = (size_t)((Str *)a[0].o)->len;
  if (strlen(text) != len) return pd_raise(vm, "CSV text contains a NUL byte");
  return pd_wrap_frame(vm, pd_read_csv(text, len, delim[0]));
}
PD_NATIVE(n_to_csv) {
  FRAME(f, 0);
  const char *delim = pd_arg_text(vm, a[1]);
  CHECK();
  if (!delimiter_ok(vm, delim)) return val_nil();
  size_t n;
  char *s = pd_write_csv(f, delim[0], &n);
  Value v = pd_text(vm, s, n);
  free(s);
  return v;
}
PD_NATIVE(n_read_json) {
  const char *text = pd_arg_text(vm, a[0]);
  CHECK();
  return pd_wrap_frame(vm, pd_read_json(text, (size_t)((Str *)a[0].o)->len));
}
PD_NATIVE(n_to_json) {
  FRAME(f, 0);
  size_t n;
  char *s = pd_write_json(f, &n);
  Value v = pd_text(vm, s, n);
  free(s);
  return v;
}
PD_NATIVE(n_parse_time) {
  const char *s = pd_arg_text(vm, a[0]);
  CHECK();
  int64_t ms;
  if (!pd_parse_time(s, &ms)) return pd_raise(vm, "'%s' is not an ISO-8601 time", s);
  return val_int(ms);
}
PD_NATIVE(n_format_time) {
  int64_t ms = pd_arg_int(vm, a[0]);
  CHECK();
  char t[32];
  pd_format_time(ms, t);
  return pd_text(vm, t, strlen(t));
}

const NativeEntry pd_frame_natives[] = {
    {"pd_df_new", n_new, 2},           {"pd_df_rows", n_rows, 1},
    {"pd_df_names", n_names, 1},       {"pd_df_types", n_types, 1},
    {"pd_df_get", n_get, 3},           {"pd_df_column", n_column, 2},
    {"pd_df_matrix", n_matrix, 3},     {"pd_df_select", n_select, 2},
    {"pd_df_rename", n_rename, 3},     {"pd_df_with", n_with, 3},
    {"pd_df_to_time", n_to_time, 2},   {"pd_df_take", n_take, 2},
    {"pd_df_slice", n_slice, 3},       {"pd_df_filter", n_filter, 2},
    {"pd_df_compare", n_compare, 4},   {"pd_df_isna", n_isna, 2},
    {"pd_df_dropna", n_dropna, 2},     {"pd_df_fillna", n_fillna, 3},
    {"pd_df_ffill", n_ffill, 3},       {"pd_df_shift", n_shift, 4},
    {"pd_df_rolling", n_rolling, 5},   {"pd_df_sort", n_sort, 3},
    {"pd_df_groupby", n_groupby, 4},   {"pd_df_merge", n_merge, 4},
    {"pd_df_resample", n_resample, 5}, {"pd_df_concat", n_concat, 1},
    {"pd_df_read_csv", n_read_csv, 2}, {"pd_df_to_csv", n_to_csv, 2},
    {"pd_df_read_json", n_read_json, 1}, {"pd_df_to_json", n_to_json, 1},
    {"pd_parse_time", n_parse_time, 1}, {"pd_format_time", n_format_time, 1},
    {NULL, NULL, 0}};
