"""Unified GTSAM/RiSAM loading and canonical similarity conversion."""

from functools import lru_cache
import hashlib
import importlib
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
    packages_distributions,
)
from pathlib import Path
import re
import sys
import sysconfig
import numpy as np
from map2slam.scene.geometry import CanonicalSimilarity3


_BUILD_HINT = (
    "Run bash scripts/install/build_gtsam_bindings.sh from the checkout "
    "in the active environment."
)


@lru_cache(maxsize=1)
def _load_bindings():
    try:
        distribution("gtsam-develop")
    except PackageNotFoundError:
        pass
    else:
        raise RuntimeError(f"Competing gtsam-develop installation detected. {_BUILD_HINT}")

    try:
        gtsam = importlib.import_module("gtsam")
        native = importlib.import_module("gtsam._map2slam_risam")
        build = importlib.import_module("gtsam._map2slam_build")
        installed = distribution("gtsam")
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Unified GTSAM bindings are unavailable. {_BUILD_HINT}") from error

    owners = tuple(packages_distributions().get("gtsam", ()))
    if owners != ("gtsam",):
        raise RuntimeError(f"GTSAM import ownership must be ('gtsam',), got {owners}. {_BUILD_HINT}")

    owned = {
        installed.locate_file(path).resolve()
        for path in installed.files or ()
    }

    for module in (gtsam, importlib.import_module("gtsam.gtsam"), native, build):
        if Path(module.__file__).resolve() not in owned:
            raise RuntimeError(f"GTSAM does not own loaded module {module.__file__}. {_BUILD_HINT}")

    provenance = build.PROVENANCE
    revision = provenance["source_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or native.build_revision != revision:
        raise RuntimeError(f"GTSAM and RiSAM binding revisions differ. {_BUILD_HINT}")
    if provenance["python_soabi"] != sysconfig.get_config_var("SOABI"):
        raise RuntimeError(f"GTSAM binding Python ABI differs. {_BUILD_HINT}")

    library = Path(provenance["native_library"]).resolve(strict=True)

    with library.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    if digest != provenance["native_library_sha256"]:
        raise RuntimeError(f"GTSAM shared library differs from its binding build. {_BUILD_HINT}")

    if sys.platform.startswith("linux"):
        loaded = set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            path = line.split(maxsplit=5)[-1]
            if re.match(r"libgtsam\.so(?:\.|$)", Path(path).name):
                loaded.add(Path(path).resolve())

        if loaded != {library}:
            raise RuntimeError(f"Unexpected GTSAM shared libraries loaded: {loaded}. {_BUILD_HINT}")

    required = (
        "ISAM2",
        "ISAM2Params",
        "ISAM2GaussNewtonParams",
        "ISAM2Result",
        "Similarity3",
        "BetweenFactorSimilarity3",
        "PriorFactorSimilarity3",
    )
    missing = tuple(name for name in required if not hasattr(gtsam, name))
    if missing or not hasattr(gtsam.ISAM2Result, "getNewFactorsIndices"):
        raise RuntimeError(f"GTSAM binding lacks required PGO APIs: {missing}. {_BUILD_HINT}")
    if not hasattr(native, "Selector"):
        raise RuntimeError(f"GTSAM binding lacks the Map2SLAM selector. {_BUILD_HINT}")

    identity = {
        **provenance,
        "python_distribution": installed.metadata["Name"],
        "python_distribution_version": installed.version,
    }

    return gtsam, native, identity


def require_gtsam_bindings():
    """Return validated modules and serializable build provenance."""
    gtsam, native, identity = _load_bindings()

    return gtsam, native, {
        **identity,
        "build_flags": dict(identity["build_flags"]),
    }


def _gtsam_similarity(value: CanonicalSimilarity3, gtsam):
    return gtsam.Similarity3(
        gtsam.Rot3(value.rotation),
        value.translation / value.scale,
        value.scale,
    )


def _canonical_similarity(value) -> CanonicalSimilarity3:
    return CanonicalSimilarity3.from_matrix(np.asarray(value.matrix(), dtype=np.float64))
