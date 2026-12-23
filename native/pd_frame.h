/* Immutable, column-oriented data frames with explicit missing values.
 * Columns are reference counted, so selecting or adding columns never
 * copies data. */
#ifndef PD_FRAME_H
#define PD_FRAME_H
#include "pd_vm.h"

typedef enum { COL_NUM, COL_INT, COL_BOOL, COL_TEXT, COL_TIME } pd_coltype;

typedef struct {
  int refs, type;
  int64_t n;
  union {
    double *f;
    int64_t *i; /* int, bool (0/1) and time (UTC epoch milliseconds) */
    char **s;
  } v;
  uint8_t *valid; /* 0 = missing */
} pd_column;

typedef struct {
  int64_t nrows;
  int ncols, cap;
  char **names;
  pd_column **cols;
} pd_frame;

extern const PdForeignClass PD_FRAME_CLASS;

/* pd_frame.c: storage and ordering */
pd_column *pd_col_new(int type, int64_t n);
pd_column *pd_col_ref(pd_column *c);
void pd_col_free(pd_column *c);
pd_frame *pd_frame_new(int64_t nrows);
void pd_frame_free(pd_frame *f);
int pd_frame_add(pd_frame *f, const char *name, pd_column *c); /* takes ownership */
int pd_frame_find(const pd_frame *f, const char *name);
pd_frame *pd_frame_shallow(const pd_frame *f);
void pd_col_set_text(pd_column *c, int64_t i, const char *s, size_t len);
void pd_col_copy_cell(pd_column *dst, int64_t d, const pd_column *src, int64_t s);
/* rows[k] < 0 produces a missing value */
pd_column *pd_col_take(const pd_column *c, const int64_t *rows, int64_t n);
pd_frame *pd_frame_take(const pd_frame *f, const int64_t *rows, int64_t n);
Value pd_wrap_frame(VM *vm, pd_frame *f);
Value pd_col_value(VM *vm, const pd_column *c, int64_t i);
const char *pd_clean_text(Value v); /* NULL unless Text without NUL bytes */
pd_column *pd_col_from_list(const List *l);
pd_column *pd_col_from_value(Value v); /* List or 1-D array */
pd_column **pd_columns_named(const pd_frame *f, const List *names); /* caller frees */

typedef struct {
  int n;
  pd_column **cols;
  const bool *ascending; /* NULL = all ascending */
} pd_sort_spec;
bool pd_comparable(const pd_column *a, const pd_column *b);
int pd_cmp_cell(const pd_column *a, int64_t i, const pd_column *b, int64_t j);
int pd_cmp_rows(const pd_sort_spec *s, int64_t i, int64_t j); /* missing last */
int64_t *pd_rows_alloc(int64_t n);
int64_t *pd_sorted_rows(const pd_sort_spec *s, int64_t n); /* stable */

/* pd_frame_ops.c */
pd_frame *pd_group_by(const pd_frame *f, const List *keys, const List *cols, const List *aggs);
pd_frame *pd_merge(const pd_frame *l, const pd_frame *r, const List *on, const char *how);
pd_frame *pd_resample(const pd_frame *f, const char *time, const char *rule, const List *cols,
                      const List *aggs);
pd_array *pd_rolling(const pd_column *c, int64_t window, const char *agg, int64_t min_periods);

/* pd_io.c: text conversion shared by CSV, JSON, printing and time series */
bool pd_parse_time(const char *s, int64_t *ms);
void pd_format_time(int64_t ms, char out[32]);
void pd_format_num(double x, char out[32]); /* shortest round-trip form */
bool pd_scan_int(const char *s, int64_t *out);
bool pd_scan_num(const char *s, double *out);
pd_frame *pd_read_csv(const char *text, size_t len, char delim);
char *pd_write_csv(const pd_frame *f, char delim, size_t *len);
pd_frame *pd_read_json(const char *text, size_t len);
char *pd_write_json(const pd_frame *f, size_t *len);
#endif
