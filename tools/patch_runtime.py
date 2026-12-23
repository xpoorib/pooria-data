#!/usr/bin/env python3
"""Patch a disposable pooria-language checkout for POORIA Data.

Each hunk must match exactly once; anything else aborts the build, so an
upstream change can never be silently half-patched.
"""
import sys
from pathlib import Path


def patch(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        sys.exit(f"patch_runtime: expected exactly one {old!r} in {path}")
    path.write_text(text.replace(old, new, 1))


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: patch_runtime.py <checkout> <extra-source.c>...")
    src = Path(sys.argv[1]) / "src"
    value_h = src / "value.h"
    patch(value_h, "OBJ_MODULE, OBJ_ERROR, OBJ_ITER, OBJ_NATIVE",
          "OBJ_MODULE, OBJ_ERROR, OBJ_ITER, OBJ_NATIVE, OBJ_FOREIGN")
    patch(value_h, "/* ---- concrete objects",
          '#include "pd_foreign.h"\n\n/* ---- concrete objects')
    gc = src / "gc.c"
    patch(gc, "case OBJ_STR: case OBJ_NATIVE:",
          "case OBJ_STR: case OBJ_NATIVE: case OBJ_FOREIGN:")
    patch(gc, "        default: break;\n      }\n      /* exact accounting",
          "        case OBJ_FOREIGN: {\n"
          "          PdForeign *f = (PdForeign *)dead;\n"
          "          f->cls->finalize(f->ptr);\n"
          "          break;\n"
          "        }\n"
          "        default: break;\n      }\n      /* exact accounting")
    patch(src / "vm.c", "      default: break;\n    }\n    free(o);",
          "      case OBJ_FOREIGN:\n"
          "        ((PdForeign *)o)->cls->finalize(((PdForeign *)o)->ptr);\n"
          "        break;\n"
          "      default: break;\n    }\n    free(o);")
    patch(src / "value.c", '        case OBJ_ITER: buf_puts(b, "<iterator>"); break;',
          '        case OBJ_ITER: buf_puts(b, "<iterator>"); break;\n'
          "        case OBJ_FOREIGN: {\n"
          "          PdForeign *f = (PdForeign *)v.o;\n"
          "          f->cls->print(f->ptr, b);\n"
          "          break;\n"
          "        }")
    natives = src / "natives.c"
    patch(natives, "const NativeEntry *native_find(const char *name) {\n",
          "const NativeEntry *pd_native_find(const char *name);\n"
          "const NativeEntry *native_find(const char *name) {\n"
          "  const NativeEntry *pd = pd_native_find(name);\n"
          "  if (pd) return pd;\n")
    patch(src / "vm.c", "void vm_destroy(VM *vm) {\n  if (!vm) return;",
          "void por_db_close_all(VM *vm);\n"
          "void vm_destroy(VM *vm) {\n  if (!vm) return;\n  por_db_close_all(vm);")
    makefile = Path(sys.argv[1]) / "Makefile"
    extra = " ".join(f"src/{name}" for name in sys.argv[2:])
    patch(makefile, "CORE_SRC = ",
          f"CORE_SRC = {extra} ")


if __name__ == "__main__":
    main()
