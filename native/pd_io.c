/* CSV (RFC 4180), flat JSON tables, numbers and ISO-8601 times. */
#include "pd_frame.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- numbers and times ------------------------------------------------ */
bool pd_scan_int(const char *s, int64_t *out) {
  const char *p = s + (*s == '+' || *s == '-');
  if (!*p) return false;
  for (; *p; p++)
    if (!isdigit((unsigned char)*p)) return false;
  errno = 0;
  long long v = strtoll(s, NULL, 10);
  if (errno) return false;
  *out = v;
  return true;
}

bool pd_scan_num(const char *s, double *out) {
  if (!*s || isspace((unsigned char)*s) || strpbrk(s, "xX(")) return false;
  char *end;
  double v = strtod(s, &end);
  if (*end) return false;
  *out = v;
  return true;
}

void pd_format_num(double x, char out[32]) {
  for (int digits = 15; digits <= 17; digits++) {
    snprintf(out, 32, "%.*g", digits, x);
    if (strtod(out, NULL) == x) break;
  }
  if (isfinite(x) && !strpbrk(out, ".e")) strcat(out, ".0");
}

/* Days since 1970-01-01 in the proleptic Gregorian calendar. */
static int64_t days_from_civil(int64_t y, int m, int d) {
  y -= m <= 2;
  int64_t era = (y >= 0 ? y : y - 399) / 400, yoe = y - era * 400;
  int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
}

static bool digits(const char **p, int n, int *out) {
  int v = 0;
  for (int i = 0; i < n; i++) {
    if (!isdigit((unsigned char)**p)) return false;
    v = v * 10 + (*(*p)++ - '0');
  }
  *out = v;
  return true;
}

/* YYYY-MM-DD[(T| )hh:mm[:ss[.fff]][Z|+hh:mm|-hh:mm]]; no offset means UTC. */
bool pd_parse_time(const char *s, int64_t *ms) {
  int y, m, d, h = 0, mi = 0, sec = 0, frac = 0, oh = 0, om = 0, sign = 0;
  if (!digits(&s, 4, &y) || *s++ != '-' || !digits(&s, 2, &m) || *s++ != '-' || !digits(&s, 2, &d))
    return false;
  static const int len[] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  bool leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
  if (m < 1 || m > 12 || d < 1 || d > len[m - 1] || (m == 2 && d == 29 && !leap)) return false;
  if (*s == 'T' || *s == ' ') {
    s++;
    if (!digits(&s, 2, &h) || *s++ != ':' || !digits(&s, 2, &mi)) return false;
    if (*s == ':') {
      s++;
      if (!digits(&s, 2, &sec)) return false;
      if (*s == '.') {
        s++;
        if (!isdigit((unsigned char)*s)) return false;
        for (int scale = 100; isdigit((unsigned char)*s); s++, scale /= 10)
          frac += (*s - '0') * scale;
      }
    }
    if (*s == 'Z') s++;
    else if (*s == '+' || *s == '-') {
      sign = *s++ == '+' ? 1 : -1;
      if (!digits(&s, 2, &oh) || *s++ != ':' || !digits(&s, 2, &om)) return false;
    }
  }
  if (*s || h > 23 || mi > 59 || sec > 59 || oh > 23 || om > 59) return false;
  int64_t seconds = days_from_civil(y, m, d) * 86400 + h * 3600 + mi * 60 + sec -
                    sign * (oh * 3600 + om * 60);
  *ms = seconds * 1000 + frac;
  return true;
}

void pd_format_time(int64_t ms, char out[32]) {
  int64_t sec = ms / 1000 - (ms % 1000 < 0), frac = ms - sec * 1000;
  int64_t days = sec / 86400 - (sec % 86400 < 0), rem = sec - days * 86400;
  int64_t z = days + 719468, era = (z >= 0 ? z : z - 146096) / 146097, doe = z - era * 146097;
  int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153;
  int d = (int)(doy - (153 * mp + 2) / 5 + 1), m = (int)(mp < 10 ? mp + 3 : mp - 9);
  long long y = yoe + era * 400 + (m <= 2);
  if (y < 0 || y > 9999) {
    snprintf(out, 32, "out-of-range");
    return;
  }
  int n = snprintf(out, 32, "%04d-%02d-%02dT%02d:%02d:%02d", (int)y, m, d, (int)(rem / 3600),
                   (int)(rem / 60 % 60), (int)(rem % 60));
  if (frac) snprintf(out + n, 32 - (size_t)n, ".%03d", (int)frac);
}

/* ---- CSV -------------------------------------------------------------- */
typedef struct {
  char **v;
  size_t n, cap;
} strvec;

static void push(strvec *s, char *x) {
  if (s->n == s->cap) {
    s->cap = s->cap ? s->cap * 2 : 64;
    s->v = por_realloc(s->v, sizeof *s->v * s->cap);
  }
  s->v[s->n++] = x;
}

static void strvec_free(strvec *s) {
  for (size_t i = 0; i < s->n; i++) free(s->v[i]);
  free(s->v);
}

/* Reads one record into fields. Returns 1, 0 at end of input, -1 on error. */
static int csv_record(const char **p, const char *end, char delim, strvec *fields) {
  const char *s = *p;
  while (s < end && (*s == '\n' || *s == '\r')) s++; /* blank lines */
  if (s >= end) return 0;
  for (;;) {
    Buf b;
    buf_init(&b);
    if (s < end && *s == '"') {
      s++;
      for (;;) {
        if (s >= end) {
          buf_free(&b);
          pd_fail("unterminated quoted CSV field");
          return -1;
        }
        if (*s == '"') {
          if (s + 1 < end && s[1] == '"') s++;
          else break;
        }
        buf_putc(&b, *s++);
      }
      s++;
      if (s < end && *s != delim && *s != '\n' && *s != '\r') {
        buf_free(&b);
        pd_fail("unexpected character after closing quote");
        return -1;
      }
    } else
      while (s < end && *s != delim && *s != '\n' && *s != '\r') buf_putc(&b, *s++);
    push(fields, por_strndup(b.data ? b.data : "", b.len));
    buf_free(&b);
    if (s < end && *s == delim) {
      s++;
      continue;
    }
    if (s < end && *s == '\r') s++;
    if (s < end && *s == '\n') s++;
    *p = s;
    return 1;
  }
}

static bool is_missing(const char *s) {
  static const char *tokens[] = {"", "NA", "N/A", "NaN", "nan", "null", "NULL", "None"};
  for (size_t i = 0; i < sizeof tokens / sizeof *tokens; i++)
    if (strcmp(s, tokens[i]) == 0) return true;
  return false;
}

static int parse_bool(const char *s) {
  if (!strcmp(s, "true") || !strcmp(s, "True") || !strcmp(s, "TRUE")) return 1;
  if (!strcmp(s, "false") || !strcmp(s, "False") || !strcmp(s, "FALSE")) return 0;
  return -1;
}

/* Narrowest type that holds every present value: int, num, bool, time, text. */
static pd_column *infer(char **cells, size_t stride, int64_t n) {
  bool is_int = true, is_num = true, is_bool = true, is_time = true, any = false;
  for (int64_t r = 0; r < n; r++) {
    const char *s = cells[(size_t)r * stride];
    if (is_missing(s)) continue;
    any = true;
    int64_t i;
    double d;
    if (is_int && !pd_scan_int(s, &i)) is_int = false;
    if (is_num && !pd_scan_num(s, &d)) is_num = false;
    if (is_bool && parse_bool(s) < 0) is_bool = false;
    if (is_time && !pd_parse_time(s, &i)) is_time = false;
  }
  int type = !any ? COL_NUM : is_int ? COL_INT : is_num ? COL_NUM : is_bool ? COL_BOOL
             : is_time ? COL_TIME : COL_TEXT;
  pd_column *c = pd_col_new(type, n);
  for (int64_t r = 0; r < n; r++) {
    const char *s = cells[(size_t)r * stride];
    if (is_missing(s)) continue;
    c->valid[r] = 1;
    if (type == COL_TEXT) pd_col_set_text(c, r, s, strlen(s));
    else if (type == COL_INT) pd_scan_int(s, &c->v.i[r]);
    else if (type == COL_NUM) {
      pd_scan_num(s, &c->v.f[r]);
      c->valid[r] = !isnan(c->v.f[r]);
    } else if (type == COL_BOOL) c->v.i[r] = parse_bool(s);
    else pd_parse_time(s, &c->v.i[r]);
  }
  return c;
}

pd_frame *pd_read_csv(const char *text, size_t len, char delim) {
  const char *p = text, *end = text + len;
  if (len >= 3 && memcmp(p, "\xEF\xBB\xBF", 3) == 0) p += 3;
  strvec head = {0}, cells = {0};
  pd_frame *f = NULL;
  int rc = csv_record(&p, end, delim, &head);
  if (rc == 0) pd_fail("CSV input has no header row");
  int64_t rows = 0;
  while (rc > 0) {
    size_t before = cells.n;
    rc = csv_record(&p, end, delim, &cells);
    if (rc > 0 && cells.n - before != head.n) {
      pd_fail("CSV row %lld has %zu fields, expected %zu", (long long)rows + 2, cells.n - before,
              head.n);
      rc = -1;
    }
    if (rc > 0) rows++;
    if (rc == 0) {
      f = pd_frame_new(rows);
      for (size_t c = 0; c < head.n; c++)
        if (pd_frame_add(f, head.v[c], infer(cells.v ? cells.v + c : NULL, head.n, rows))) {
          pd_frame_free(f);
          f = NULL;
          break;
        }
    }
  }
  strvec_free(&head);
  strvec_free(&cells);
  return f;
}

static void csv_field(Buf *b, const char *s, char delim) {
  if (!strchr(s, delim) && !strpbrk(s, "\"\r\n")) {
    buf_puts(b, s);
    return;
  }
  buf_putc(b, '"');
  for (; *s; s++) {
    if (*s == '"') buf_putc(b, '"');
    buf_putc(b, *s);
  }
  buf_putc(b, '"');
}

static const char *scalar_text(const pd_column *c, int64_t r, char num[32]) {
  if (c->type == COL_TEXT) return c->v.s[r];
  if (c->type == COL_NUM) pd_format_num(c->v.f[r], num);
  else if (c->type == COL_INT) snprintf(num, 32, "%lld", (long long)c->v.i[r]);
  else if (c->type == COL_TIME) pd_format_time(c->v.i[r], num);
  else strcpy(num, c->v.i[r] ? "true" : "false");
  return num;
}

char *pd_write_csv(const pd_frame *f, char delim, size_t *len) {
  Buf b;
  buf_init(&b);
  for (int c = 0; c < f->ncols; c++) {
    if (c) buf_putc(&b, delim);
    csv_field(&b, f->names[c], delim);
  }
  buf_putc(&b, '\n');
  for (int64_t r = 0; r < f->nrows; r++) {
    size_t start = b.len;
    for (int c = 0; c < f->ncols; c++) {
      if (c) buf_putc(&b, delim);
      if (!f->cols[c]->valid[r]) continue;
      char num[32];
      csv_field(&b, scalar_text(f->cols[c], r, num), delim);
    }
    /* a lone missing value must not look like a blank line */
    if (b.len == start) buf_puts(&b, "\"\"");
    buf_putc(&b, '\n');
  }
  *len = b.len;
  return b.data;
}

/* ---- JSON ------------------------------------------------------------- */
typedef struct {
  const char *p, *end;
} js;

static void ws(js *j) {
  while (j->p < j->end && isspace((unsigned char)*j->p)) j->p++;
}
static bool eat(js *j, char c) {
  ws(j);
  if (j->p < j->end && *j->p == c) {
    j->p++;
    return true;
  }
  return false;
}
static bool hex4(js *j, unsigned *out) {
  unsigned v = 0;
  for (int i = 0; i < 4; i++, j->p++) {
    if (j->p >= j->end || !isxdigit((unsigned char)*j->p)) return false;
    char c = *j->p;
    v = v * 16 + (unsigned)(isdigit((unsigned char)c) ? c - '0' : tolower((unsigned char)c) - 'a' + 10);
  }
  *out = v;
  return true;
}
static void put_utf8(Buf *b, unsigned u) {
  if (u < 0x80) buf_putc(b, (char)u);
  else if (u < 0x800) {
    buf_putc(b, (char)(0xC0 | u >> 6));
    buf_putc(b, (char)(0x80 | (u & 63)));
  } else if (u < 0x10000) {
    buf_putc(b, (char)(0xE0 | u >> 12));
    buf_putc(b, (char)(0x80 | (u >> 6 & 63)));
    buf_putc(b, (char)(0x80 | (u & 63)));
  } else {
    buf_putc(b, (char)(0xF0 | u >> 18));
    buf_putc(b, (char)(0x80 | (u >> 12 & 63)));
    buf_putc(b, (char)(0x80 | (u >> 6 & 63)));
    buf_putc(b, (char)(0x80 | (u & 63)));
  }
}

static char *js_string(js *j) {
  if (!eat(j, '"')) return NULL;
  Buf b;
  buf_init(&b);
  while (j->p < j->end) {
    unsigned char c = (unsigned char)*j->p++;
    if (c == '"') {
      char *out = por_strndup(b.data ? b.data : "", b.len);
      buf_free(&b);
      return out;
    }
    if (c < 0x20) break;
    if (c != '\\') {
      buf_putc(&b, (char)c);
      continue;
    }
    if (j->p >= j->end) break;
    char e = *j->p++;
    static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";
    const char *plain = e ? strchr(from, e) : NULL;
    if (plain) buf_putc(&b, to[plain - from]);
    else if (e == 'u') {
      unsigned u, lo;
      if (!hex4(j, &u) || u == 0) break;
      if (u >= 0xD800 && u < 0xDC00) {
        if (j->end - j->p < 2 || j->p[0] != '\\' || j->p[1] != 'u') break;
        j->p += 2;
        if (!hex4(j, &lo) || lo < 0xDC00 || lo > 0xDFFF) break;
        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
      }
      put_utf8(&b, u);
    } else break;
  }
  buf_free(&b);
  return NULL;
}

enum { J_NULL, J_BOOL, J_INT, J_NUM, J_STR };
typedef struct {
  int kind;
  int64_t i;
  double f;
  char *s;
} jval;

static bool js_scalar(js *j, jval *v) {
  *v = (jval){0};
  ws(j);
  if (j->p >= j->end) return false;
  if (*j->p == '"') {
    v->kind = J_STR;
    return (v->s = js_string(j)) != NULL;
  }
  static const struct { const char *w; int kind, value; } words[] = {
      {"null", J_NULL, 0}, {"true", J_BOOL, 1}, {"false", J_BOOL, 0}};
  for (int k = 0; k < 3; k++) {
    size_t n = strlen(words[k].w);
    if ((size_t)(j->end - j->p) >= n && memcmp(j->p, words[k].w, n) == 0) {
      j->p += n;
      v->kind = words[k].kind;
      v->i = words[k].value;
      return true;
    }
  }
  char num[64];
  size_t n = 0;
  while (j->p < j->end && n < sizeof num - 1 && *j->p && strchr("+-0123456789.eE", *j->p))
    num[n++] = *j->p++;
  num[n] = 0;
  if (!n) return false;
  if (pd_scan_int(num, &v->i)) v->kind = J_INT, v->f = (double)v->i;
  else if (pd_scan_num(num, &v->f)) v->kind = J_NUM;
  else return false;
  return true;
}

typedef struct {
  char *name;
  jval *v;
  int64_t n, cap;
} jcol;

typedef struct {
  jcol *c;
  int n, cap;
} jtable;

static jcol *table_column(jtable *t, char *name) { /* takes name */
  for (int i = 0; i < t->n; i++)
    if (strcmp(t->c[i].name, name) == 0) {
      free(name);
      return &t->c[i];
    }
  if (t->n == t->cap) {
    t->cap = t->cap ? t->cap * 2 : 8;
    t->c = por_realloc(t->c, sizeof *t->c * (size_t)t->cap);
  }
  t->c[t->n] = (jcol){.name = name};
  return &t->c[t->n++];
}

static void set_at(jcol *c, int64_t row, jval v) {
  while (row >= c->cap) {
    int64_t cap = c->cap ? c->cap * 2 : 16;
    c->v = por_realloc(c->v, sizeof *c->v * (size_t)cap);
    memset(c->v + c->cap, 0, sizeof *c->v * (size_t)(cap - c->cap));
    c->cap = cap;
  }
  if (row < c->n) free(c->v[row].s); /* duplicate key: last one wins */
  c->v[row] = v;
  if (row >= c->n) c->n = row + 1;
}

/* [ {"a": 1}, ... ]  (records)  or  {"a": [1, ...], ...}  (columns) */
static bool js_table(js *j, jtable *t, int64_t *rows) {
  if (eat(j, '[')) {
    if (eat(j, ']')) return true;
    do {
      if (!eat(j, '{')) return false;
      if (!eat(j, '}')) {
        do {
          char *key = js_string(j);
          if (!key) return false;
          jcol *c = table_column(t, key);
          jval v;
          if (!eat(j, ':') || !js_scalar(j, &v)) return false;
          set_at(c, *rows, v);
        } while (eat(j, ','));
        if (!eat(j, '}')) return false;
      }
      (*rows)++;
    } while (eat(j, ','));
    return eat(j, ']');
  }
  if (!eat(j, '{')) return false;
  if (eat(j, '}')) return true;
  int64_t expected = -1;
  do {
    char *key = js_string(j);
    if (!key) return false;
    int before = t->n;
    jcol *c = table_column(t, key);
    if (t->n == before || !eat(j, ':') || !eat(j, '[')) return false;
    int64_t r = 0;
    if (!eat(j, ']')) {
      do {
        jval v;
        if (!js_scalar(j, &v)) return false;
        set_at(c, r++, v);
      } while (eat(j, ','));
      if (!eat(j, ']')) return false;
    }
    if (expected >= 0 && r != expected) return false;
    *rows = expected = r;
  } while (eat(j, ','));
  return eat(j, '}');
}

pd_frame *pd_read_json(const char *text, size_t len) {
  js j = {text, text + len};
  jtable t = {0};
  int64_t rows = 0;
  bool ok = js_table(&j, &t, &rows);
  ws(&j);
  pd_frame *f = NULL;
  if (!ok || j.p != j.end) pd_fail("invalid JSON table (expected records or columns of scalars)");
  else f = pd_frame_new(rows);
  for (int i = 0; f && i < t.n; i++) {
    jcol *jc = &t.c[i];
    bool num = false, integer = false, boolean = false, str = false, time = true;
    for (int64_t r = 0; r < jc->n; r++) {
      int k = jc->v[r].kind;
      num |= k == J_NUM;
      integer |= k == J_INT;
      boolean |= k == J_BOOL;
      str |= k == J_STR;
      int64_t ms;
      if (k == J_STR && !pd_parse_time(jc->v[r].s, &ms)) time = false;
    }
    if ((num || integer) + boolean + str > 1) {
      pd_fail("JSON column '%s' mixes incompatible types", jc->name);
      pd_frame_free(f);
      f = NULL;
      break;
    }
    int type = str ? (time ? COL_TIME : COL_TEXT) : boolean ? COL_BOOL
               : integer && !num ? COL_INT : COL_NUM;
    pd_column *c = pd_col_new(type, rows);
    for (int64_t r = 0; r < jc->n; r++) {
      jval *v = &jc->v[r];
      if (v->kind == J_NULL) continue;
      c->valid[r] = 1;
      if (type == COL_TEXT) pd_col_set_text(c, r, v->s, strlen(v->s));
      else if (type == COL_TIME) pd_parse_time(v->s, &c->v.i[r]);
      else if (type == COL_NUM) c->v.f[r] = v->f;
      else c->v.i[r] = v->i;
    }
    if (pd_frame_add(f, jc->name, c)) {
      pd_frame_free(f);
      f = NULL;
    }
  }
  for (int i = 0; i < t.n; i++) {
    for (int64_t r = 0; r < t.c[i].n; r++) free(t.c[i].v[r].s);
    free(t.c[i].v);
    free(t.c[i].name);
  }
  free(t.c);
  return f;
}

static void js_quote(Buf *b, const char *s) {
  buf_putc(b, '"');
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') {
      buf_putc(b, '\\');
      buf_putc(b, (char)c);
    } else if (c == '\n') buf_puts(b, "\\n");
    else if (c == '\r') buf_puts(b, "\\r");
    else if (c == '\t') buf_puts(b, "\\t");
    else if (c < 0x20) buf_printf(b, "\\u%04x", c);
    else buf_putc(b, (char)c);
  }
  buf_putc(b, '"');
}

/* Records; missing and non-finite values are null. */
char *pd_write_json(const pd_frame *f, size_t *len) {
  Buf b;
  buf_init(&b);
  buf_putc(&b, '[');
  for (int64_t r = 0; r < f->nrows; r++) {
    buf_puts(&b, r ? ",{" : "{");
    for (int i = 0; i < f->ncols; i++) {
      const pd_column *c = f->cols[i];
      if (i) buf_putc(&b, ',');
      js_quote(&b, f->names[i]);
      buf_putc(&b, ':');
      if (!c->valid[r] || (c->type == COL_NUM && !isfinite(c->v.f[r]))) {
        buf_puts(&b, "null");
        continue;
      }
      char num[32];
      const char *s = scalar_text(c, r, num);
      if (c->type == COL_TEXT || c->type == COL_TIME) js_quote(&b, s);
      else buf_puts(&b, s);
    }
    buf_putc(&b, '}');
  }
  buf_putc(&b, ']');
  *len = b.len;
  return b.data;
}
