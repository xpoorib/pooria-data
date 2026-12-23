/* GC-managed native object, added to the POORIA runtime by
 * tools/patch_runtime.py. Included from value.h after `struct Obj`. */
#ifndef PD_FOREIGN_H
#define PD_FOREIGN_H

typedef struct PdForeignClass {
  const char *name;
  void (*finalize)(void *ptr);
  void (*print)(const void *ptr, Buf *out);
} PdForeignClass;

typedef struct {
  Obj obj;
  const PdForeignClass *cls;
  void *ptr;
} PdForeign;

#endif
