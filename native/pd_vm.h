/* Helpers shared by the VM binding files. */
#ifndef PD_VM_H
#define PD_VM_H
#include "pd_core.h"
#include "vm.h"

#define PD_NATIVE(name) static Value name(VM *vm, Value *a, int argc)

Value pd_raise(VM *vm, const char *fmt, ...);
Value pd_foreign(VM *vm, const PdForeignClass *cls, void *ptr, size_t extra_bytes);
void *pd_unwrap(VM *vm, Value v, const PdForeignClass *cls);
Value pd_wrap_array(VM *vm, pd_array *arr); /* NULL -> raises pd_error() */
pd_array *pd_arg_array(VM *vm, Value v);
int64_t pd_arg_int(VM *vm, Value v);
double pd_arg_num(VM *vm, Value v);
bool pd_arg_bool(VM *vm, Value v);
const char *pd_arg_text(VM *vm, Value v);
List *pd_arg_list(VM *vm, Value v);
Value pd_text(VM *vm, const char *s, size_t len);
/* Lists under construction are kept on the VM stack so the GC sees them. */
List *pd_list_begin(VM *vm, int64_t n);
Value pd_list_end(VM *vm);

extern const PdForeignClass PD_ARRAY_CLASS;
extern const NativeEntry pd_array_natives[];
extern const NativeEntry pd_frame_natives[];
extern const NativeEntry pd_db_natives[];
extern const NativeEntry pd_font_natives[];
#endif
