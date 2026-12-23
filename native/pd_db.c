/* PooriaDB integration: the upstream Database bridge (copied by the build
 * from pooria-db/integration/natives_db.c) plus DataFrame transfer. */
#include "pd_frame.h"
#include "pdb.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include "pooriadb_native.inc"

/* Column type from the values present: int, num (ints widen), bool or text. */
static pd_column *column_from_result(const pdb_result *r, int j, const char *name) {
  bool ints = false, nums = false, bools = false, texts = false;
  for (int i = 0; i < r->nrows; i++) {
    switch (r->cells[(size_t)i * r->ncols + j].type) {
      case PDB_T_INT: ints = true; break;
      case PDB_T_NUM: nums = true; break;
      case PDB_T_BOOL: bools = true; break;
      case PDB_T_TEXT: texts = true; break;
      default: break;
    }
  }
  if (bools + texts + (ints || nums) > 1) {
    pd_fail("column '%s' mixes incompatible types", name);
    return NULL;
  }
  int type = texts ? COL_TEXT : bools ? COL_BOOL : (ints && !nums) ? COL_INT : COL_NUM;
  pd_column *c = pd_col_new(type, r->nrows);
  for (int i = 0; i < r->nrows; i++) {
    const pdb_value *v = &r->cells[(size_t)i * r->ncols + j];
    if (v->type == PDB_T_NIL) continue;
    if (type == COL_TEXT) {
      pd_col_set_text(c, i, v->v.t.data, (size_t)v->v.t.len);
      continue;
    }
    if (type == COL_NUM) c->v.f[i] = v->type == PDB_T_INT ? (double)v->v.i : v->v.n;
    else c->v.i[i] = type == COL_BOOL ? v->v.b != 0 : v->v.i;
    c->valid[i] = 1;
  }
  return c;
}

PD_NATIVE(n_db_frame) {
  pdb_db *db = por_db_get(vm, a[0]);
  const char *sql;
  pdb_value *params = NULL;
  int count = 0;
  if (!db || por_db_string(vm, a[1], &sql) || por_db_params(vm, a[2], &params, &count))
    return val_nil();
  pdb_result r = {0};
  pdb_error e = {0};
  int rc = pdb_query_params(db, sql, params, count, &r, &e);
  free(params);
  if (rc) return pd_raise(vm, "%s", e.msg);
  pd_frame *f = pd_frame_new(0);
  for (int j = 0; j < r.ncols; j++) {
    pd_column *c = column_from_result(&r, j, r.colnames[j]);
    if (!c || pd_frame_add(f, r.colnames[j], c) < 0) {
      pdb_result_free(&r);
      pd_frame_free(f);
      return pd_raise(vm, "%s", pd_error());
    }
  }
  pdb_result_free(&r);
  return pd_wrap_frame(vm, f);
}

/* SQL has no bound identifiers, so only plain ASCII names are accepted. */
static bool plain_name(const char *s) {
  if (!(isalpha((unsigned char)*s) || *s == '_')) return false;
  for (; *s; s++)
    if (!(isalnum((unsigned char)*s) || *s == '_')) return false;
  return true;
}

/* Insert every row into an existing or new table inside one transaction. */
PD_NATIVE(n_db_write) {
  pdb_db *db = por_db_get(vm, a[0]);
  const char *table;
  if (!db || por_db_string(vm, a[1], &table)) return val_nil();
  pd_frame *f = pd_unwrap(vm, a[2], &PD_FRAME_CLASS);
  if (!f || vm->has_error) return val_nil();
  bool create = pd_arg_bool(vm, a[3]);
  if (!plain_name(table)) return pd_raise(vm, "invalid table name '%s'", table);
  if (f->ncols == 0) return pd_raise(vm, "cannot write a frame with no columns");
  for (int j = 0; j < f->ncols; j++)
    if (!plain_name(f->names[j]))
      return pd_raise(vm, "column '%s' is not a valid SQL name; rename it first", f->names[j]);

  static const char *SQL_TYPES[] = {"NUM", "INT", "BOOL", "TEXT", "TEXT"};
  Buf insert, ddl;
  buf_init(&insert);
  buf_init(&ddl);
  buf_printf(&ddl, "CREATE TABLE %s (", table);
  for (int j = 0; j < f->ncols; j++)
    buf_printf(&ddl, "%s%s %s", j ? ", " : "", f->names[j], SQL_TYPES[f->cols[j]->type]);
  buf_putc(&ddl, ')');
  buf_putc(&ddl, 0);

  pdb_value *params = por_calloc((size_t)f->ncols, sizeof *params);
  char (*times)[32] = por_calloc((size_t)f->ncols, sizeof *times);
  pdb_error e = {0};
  bool began = pdb_exec(db, "BEGIN", &e) == 0, ok = began;
  if (ok && create) ok = pdb_exec(db, ddl.data, &e) == 0;
  for (int64_t i = 0; ok && i < f->nrows; i++) {
    /* PooriaDB rejects an explicit NULL for a typed column but stores NULL
     * for an omitted one, so missing cells are left out of the statement. */
    int n = 0;
    insert.len = 0;
    buf_printf(&insert, "INSERT INTO %s (", table);
    for (int j = 0; j < f->ncols; j++) {
      const pd_column *c = f->cols[j];
      if (!c->valid[i]) continue;
      buf_printf(&insert, "%s%s", n ? ", " : "", f->names[j]);
      if (c->type == COL_NUM) params[n] = pdb_num(c->v.f[i]);
      else if (c->type == COL_INT) params[n] = pdb_int(c->v.i[i]);
      else if (c->type == COL_BOOL) params[n] = pdb_bool(c->v.i[i] != 0);
      else {
        const char *s = c->type == COL_TEXT ? c->v.s[i] : times[j];
        if (c->type == COL_TIME) pd_format_time(c->v.i[i], times[j]);
        params[n] = pdb_text_borrowed(s, (int)strlen(s));
      }
      n++;
    }
    if (n == 0) {
      ok = false;
      snprintf(e.msg, sizeof e.msg, "row %lld has no values to insert", (long long)i);
      break;
    }
    buf_puts(&insert, ") VALUES (");
    for (int j = 0; j < n; j++) buf_puts(&insert, j ? ", ?" : "?");
    buf_putc(&insert, ')');
    buf_putc(&insert, 0);
    ok = pdb_exec_params(db, insert.data, params, n, &e) == 0;
  }
  if (ok) ok = pdb_exec(db, "COMMIT", &e) == 0;
  if (!ok && began) {
    pdb_error ignored = {0};
    pdb_exec(db, "ROLLBACK", &ignored);
  }
  free(params);
  free(times);
  buf_free(&insert);
  buf_free(&ddl);
  if (!ok) return pd_raise(vm, "%s", e.msg);
  return val_int(f->nrows);
}

const NativeEntry pd_db_natives[] = {
    {"pooriadb_open", n_pooriadb_open, 1},   {"pooriadb_close", n_pooriadb_close, 1},
    {"pooriadb_query", n_pooriadb_query, 3}, {"pd_db_frame", n_db_frame, 3},
    {"pd_db_write", n_db_write, 4},          {NULL, NULL, 0}};
