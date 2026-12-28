#!/usr/bin/env python3
"""Build bin/por-data: the pinned POORIA toolchain + POORIA Data natives.

Dependencies are fetched at pinned commits (tools/deps.json) into build/.
BLAS/LAPACK is auto-detected: --blas system (-llapack -lblas), openblas,
or scipy-openblas (the PyPI wheel, no system packages needed).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def fetch(name, spec):
    """Check out a pinned dependency; POORIA_<NAME>_SRC overrides the URL."""
    dest = BUILD / "deps" / name
    url = os.environ.get(f"POORIA_{name.upper()}_SRC", spec["url"])
    if not (dest / ".git").is_dir():
        run(["git", "clone", "--quiet", url, dest])
    have = subprocess.run(["git", "-C", str(dest), "cat-file", "-e", spec["ref"] + "^{commit}"],
                          capture_output=True).returncode == 0
    if not have:
        run(["git", "-C", dest, "fetch", "--quiet", "origin", spec["ref"]])
    run(["git", "-C", dest, "checkout", "--quiet", "--force", "--detach", spec["ref"]])
    return dest


def links(cc, flags):
    """True when a program referencing dgesv_/dgemm_ links with flags."""
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "p.c"
        probe.write_text("void dgesv_(void);void dgemm_(void);"
                         "int main(void){return (&dgesv_==0)||(&dgemm_==0);}")
        return subprocess.run([cc, str(probe), "-o", str(Path(tmp) / "p"), *flags],
                              capture_output=True).returncode == 0


def find_blas(cc, choice):
    if choice in ("auto", "system") and links(cc, ["-llapack", "-lblas"]):
        return "system", [], ["-llapack", "-lblas"]
    if choice in ("auto", "openblas") and links(cc, ["-lopenblas"]):
        return "openblas", [], ["-lopenblas"]
    if choice in ("auto", "scipy-openblas"):
        try:
            import scipy_openblas32 as so
        except ImportError:
            pass
        else:
            lib = so.get_lib_dir()
            return ("scipy-openblas", ["-DPD_BLAS_PREFIX=scipy_"],
                    [f"-L{lib}", f"-Wl,-rpath,{lib}", f"-l{so.get_library()}"])
    sys.exit("build: no BLAS/LAPACK found. Install liblapack-dev + libblas-dev "
             "(or libopenblas-dev), or `pip install scipy-openblas32`.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blas", default="auto",
                    choices=["auto", "system", "openblas", "scipy-openblas"])
    ap.add_argument("--openmp", action="store_true", help="parallel elementwise kernels")
    ap.add_argument("--march-native", action="store_true", help="use this CPU's SIMD width")
    ap.add_argument("--asan", action="store_true", help="AddressSanitizer + UBSan")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cc = os.environ.get("CC", "gcc")
    deps = json.loads((ROOT / "tools" / "deps.json").read_text())
    BUILD.mkdir(exist_ok=True)
    sources = {name: fetch(name, spec) for name, spec in deps.items()}

    work = BUILD / ("runtime-asan" if args.asan else "runtime")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(sources["language"], work, ignore=shutil.ignore_patterns(".git", "registry", "vscode/node_modules"))
    src, lib = work / "src", work / "lib"

    # POORIA Graphics applies its own hook first.
    graphics = sources["graphics"]
    for f in graphics.glob("native/pgx*"):
        shutil.copy(f, src)
    for f in graphics.glob("src/*.pooria"):
        shutil.copy(f, lib)
    run([sys.executable, graphics / "tools" / "patch_language.py", work])
    shutil.copy(sources["ai"] / "src" / "AI.pooria", lib)

    for f in (ROOT / "native").glob("*.[ch]"):
        shutil.copy(f, src)
    for f in (ROOT / "pooria").glob("*.pooria"):
        if (lib / f.name).exists():
            sys.exit(f"build: module name collision: {f.name}")
        shutil.copy(f, lib)

    # PooriaDB engine (C sources compiled straight into the runtime).
    dbsrc = sources["db"] / "src" / "database"
    dbnames = []
    for f in sorted(dbsrc.glob("*.[ch]")):
        target = "pdbe_" + f.name if f.suffix == ".c" else f.name
        if f.suffix == ".h" and (src / target).exists():
            sys.exit(f"build: header collision with PooriaDB: {f.name}")
        shutil.copy(f, src / target)
        if f.suffix == ".c":
            dbnames.append(target)

    shutil.copy(sources["db"] / "integration" / "natives_db.c", src / "pooriadb_native.inc")
    shutil.copy(sources["db"] / "lib" / "Database.pooria", lib)

    own = sorted(f.name for f in (ROOT / "native").glob("*.c"))
    run([sys.executable, ROOT / "tools" / "patch_runtime.py", work, *own, *dbnames])

    blas, blas_cflags, blas_libs = find_blas(cc, args.blas)
    cflags = ["-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-parameter",
              "-Wno-missing-field-initializers", "-fno-math-errno", "-Isrc", *blas_cflags]
    ldflags = [*blas_libs, "-lm", "-lpthread"]
    cflags += ["-O1", "-g"] if args.asan else ["-O3", "-g"]
    if args.asan:
        san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
        cflags += san + ["-fno-omit-frame-pointer"]
        ldflags += san
    if args.openmp:
        cflags.append("-fopenmp")
        ldflags.append("-fopenmp")
    if args.march_native:
        cflags.append("-march=native")
    run(["make", "-C", work, f"-j{os.cpu_count() or 2}", "por", f"CC={cc}",
         "CFLAGS=" + " ".join(cflags), "LDFLAGS=" + " ".join(ldflags)],
        stdout=subprocess.DEVNULL)

    out = Path(args.output or ROOT / "bin" / ("por-data-asan" if args.asan else "por-data")).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "por", out)
    print(f"built {out} (blas={blas}, openmp={args.openmp}, march_native={args.march_native})")


if __name__ == "__main__":
    main()
