#!/usr/bin/env bash
# Build and package official GTSAM and the Map2SLAM selector against one library.
set -euo pipefail

revision=7c74831d149cb5e05d7342300ee132608f3eea5d
root="${1:-build/gtsam}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
adapter_source="$script_dir/../../src/map2slam/optimization/native"
python_prefix="$(python -c 'import sys; print(sys.prefix)')"
python_version="$(python -c 'import platform; print(platform.python_version())')"
native_prefix="$python_prefix/map2slam-gtsam"
native_lib_dir="$native_prefix/lib"

python - <<'PY'
import importlib
import os
from pathlib import Path
import sys

if not os.environ.get("CONDA_PREFIX") and sys.prefix == sys.base_prefix:
    raise SystemExit("Activate a Conda or virtual environment before building GTSAM.")
if os.environ.get("CONDA_PREFIX"):
    if Path(os.environ["CONDA_PREFIX"]).resolve() != Path(sys.prefix).resolve():
        raise SystemExit("The active python does not belong to CONDA_PREFIX.")
for name in ("numpy", "setuptools", "wheel", "pyparsing"):
    importlib.import_module(name)
PY

case "$(uname -s)" in
  Linux)
    native_origin='$ORIGIN'
    ;;
  Darwin)
    native_origin='@loader_path'
    ;;
  *)
    echo "Unsupported platform for shared GTSAM bindings" >&2
    exit 1
    ;;
esac

mkdir -p "$root"
root="$(cd "$root" && pwd)"

if [[ ! -d "$root/source" ]]; then
  source_url="https://codeload.github.com/borglab/gtsam/tar.gz/$revision"
  if [[ ! -f "$root/source.tar.gz" ]]; then
    curl --fail --location --connect-timeout 20 --max-time "${GTSAM_DOWNLOAD_TIMEOUT:-600}" \
      "$source_url" --output "$root/source.tar.gz.part"
    mv "$root/source.tar.gz.part" "$root/source.tar.gz"
  fi

  tar -xzf "$root/source.tar.gz" -C "$root"
  mv "$root/gtsam-$revision" "$root/source"
  printf '%s\n' "$revision" > "$root/source-revision"
fi

if [[ ! -f "$root/source-revision" ]] || [[ "$(cat "$root/source-revision")" != "$revision" ]]; then
  echo "Cached source is missing the expected revision identity: $root" >&2
  exit 1
fi

python - "$root/source/gtsam/nonlinear/DoglegOptimizerImpl.h" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
before = path.read_text()
marker = (
    '  // No search interval remains when the GN step is already the bound.\n'
    '  if (step == maxStep) return result;\n\n'
)
needle = '  // Validate Step size will terminate search\n'
if marker not in before:
    if before.count(needle) != 1:
        raise RuntimeError('Pinned Dogleg source no longer matches the qualified patch')
    path.write_text(before.replace(needle, marker + needle))
PY

# gtwrap caches this legacy variable without FORCE; reset it on environment switches.
env -u DEVELOP -u TIMESTAMP cmake -S "$root/source" -B "$root/gtsam-build" -G Ninja \
  -UPYTHON_EXECUTABLE \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O2 -DNDEBUG' \
  -DCMAKE_INSTALL_PREFIX="$native_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_RPATH="$native_origin" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DBUILD_SHARED_LIBS=ON -DGTSAM_BUILD_TESTS=OFF \
  -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF \
  -DGTSAM_BUILD_PYTHON=ON -DGTSAM_UNSTABLE_BUILD_PYTHON=OFF \
  -DGTSAM_USE_SYSTEM_PYBIND=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
  -DGTSAM_WITH_TBB=OFF -DGTSAM_USE_SYSTEM_EIGEN=OFF \
  -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF \
  -DPython_ROOT_DIR="$python_prefix" -DPython3_ROOT_DIR="$python_prefix" \
  -DGTSAM_PYTHON_VERSION="$python_version"

cmake --build "$root/gtsam-build" --target gtsam_py \
  --parallel "${GTSAM_BUILD_JOBS:-2}"

# Upstream installs this archive even when its tests are disabled.
cmake --build "$root/gtsam-build" --target CppUnitLite \
  --parallel "${GTSAM_BUILD_JOBS:-2}"

cmake --install "$root/gtsam-build"

cmake -S "$adapter_source" -B "$root/adapter-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG' \
  -DGTSAM_DIR="$native_prefix/lib/cmake/GTSAM" \
  -DGTSAM_SOURCE_DIR="$root/source" \
  -DPython_ROOT_DIR="$python_prefix" \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
  -DMAP2SLAM_GTSAM_REVISION="$revision" \
  -DMAP2SLAM_NATIVE_LIB_DIR="$native_lib_dir" \
  -DMAP2SLAM_PYTHON_OUTPUT_DIR="$root/gtsam-build/python/gtsam"

cmake --build "$root/adapter-build" --parallel "${GTSAM_BUILD_JOBS:-2}"

python - "$root" "$revision" "$native_lib_dir" <<'PY'
import hashlib
from pathlib import Path
import pprint
import sys
import sysconfig

root = Path(sys.argv[1])
lib_dir = Path(sys.argv[3])
libraries = sorted(lib_dir.glob("libgtsam.so*")) or sorted(lib_dir.glob("libgtsam*.dylib"))
if not libraries:
    raise RuntimeError("The common GTSAM shared library was not installed")
library = libraries[0].resolve()
cache = {}
for line in (root / "gtsam-build/CMakeCache.txt").read_text().splitlines():
    if line.startswith(("//", "#")) or "=" not in line or ":" not in line:
        continue
    key_type, value = line.split("=", 1)
    key = key_type.split(":", 1)[0]
    cache[key] = value
flags = (
    "CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS_RELEASE",
    "BUILD_SHARED_LIBS", "GTSAM_BUILD_WITH_MARCH_NATIVE", "GTSAM_WITH_TBB",
    "GTSAM_USE_SYSTEM_EIGEN", "GTSAM_ENABLE_BOOST_SERIALIZATION",
    "GTSAM_USE_BOOST_FEATURES", "GTSAM_BUILD_UNSTABLE", "GTSAM_BUILD_PYTHON",
    "GTSAM_COMPILE_OPTIONS_PRIVATE_RELEASE", "GTSAM_COMPILE_OPTIONS_PUBLIC",
)
provenance = {
    "source_revision": sys.argv[2],
    "dogleg_patch": "gn-step-equals-bound-v1",
    "native_library": str(library),
    "native_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    "build_flags": {key: cache[key] for key in flags},
    "python_soabi": sysconfig.get_config_var("SOABI"),
}
destination = root / "gtsam-build/python/gtsam/_map2slam_build.py"
destination.write_text(
    "# Generated by build_gtsam_bindings.sh.\nPROVENANCE = "
    + pprint.pformat(provenance, sort_dicts=True)
    + "\n"
)
PY

# The two distributions share the gtsam namespace. Replace them only after the
# complete replacement has built successfully in the active environment.
echo "Replacing gtsam/gtsam-develop in active environment: $python_prefix"
python -m pip uninstall -y gtsam gtsam-develop
python -m pip install --no-deps --no-build-isolation "$root/gtsam-build/python"

python - <<'PY'
import hashlib
import importlib.metadata
from pathlib import Path
import sys

import gtsam
from gtsam import _map2slam_build, _map2slam_risam

provenance = _map2slam_build.PROVENANCE
if _map2slam_risam.build_revision != provenance["source_revision"]:
    raise RuntimeError("The selector and GTSAM package have different revisions")
library = Path(provenance["native_library"])
if hashlib.sha256(library.read_bytes()).hexdigest() != provenance["native_library_sha256"]:
    raise RuntimeError("The common GTSAM library has changed after building")
owned = {
    Path(path.locate()).resolve()
    for path in importlib.metadata.distribution("gtsam").files
}
for module in (gtsam.gtsam, _map2slam_risam, _map2slam_build):
    if Path(module.__file__).resolve() not in owned:
        raise RuntimeError(f"The GTSAM distribution does not own {module.__file__}")
if sys.platform.startswith("linux"):
    loaded = {
        Path(line.split(maxsplit=5)[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libgtsam.so" in line
    }
    if loaded != {library.resolve()}:
        raise RuntimeError(f"Unexpected GTSAM shared libraries loaded: {loaded}")
print(f"Installed official GTSAM and Map2SLAM selector: {provenance['source_revision']}")
print(f"Common native library: {library}")
PY
