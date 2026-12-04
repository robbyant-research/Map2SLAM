"""Blockwise point-cloud I/O, centroid fusion and exact Euclidean search."""

from fractions import Fraction
import mmap
from pathlib import Path
import sqlite3

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial import cKDTree

from .alignment import _points, transform_points


def discard_pages(array, *, flush=False):
    """Release cached memmap pages on platforms that support memory advice."""
    if not isinstance(array, np.memmap):
        return
    if flush:
        array.flush()
    mapping = array._mmap
    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        try:
            mapping.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass


def _block_size(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("block_points must be a positive integer")
    return int(value)


def iter_chunks(points, block_points):
    """Yield the start index and finite float64 XYZ rows for each block."""
    size = _block_size(block_points)
    points = np.asanyarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected points with shape (N, 3)")

    for start in range(0, len(points), size):
        yield start, _points(points[start:start + size])


class VoxelFusion:
    """Accumulate centroids on a world-zero grid in a dedicated SQLite file."""

    def __init__(self, db_path, voxel_size_m=0.1, block_points=250_000):
        if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be finite and positive")
        self.voxel_size_m = float(voxel_size_m)
        self.block_points = _block_size(block_points)

        self._db = sqlite3.connect(db_path)
        try:
            self._db.execute(
                "CREATE TABLE voxels (x INTEGER, y INTEGER, z INTEGER, n INTEGER, "
                "sx REAL, sy REAL, sz REAL, PRIMARY KEY (x, y, z)) WITHOUT ROWID"
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self._db.close()

    def add(self, points):
        """Add one population atomically, combining repeated keys in each block."""
        with self._db:
            for _, chunk in iter_chunks(points, self.block_points):
                cells = np.floor(chunk / self.voxel_size_m)
                if np.any(cells < -(2**63)) or np.any(cells >= 2**63):
                    raise ValueError("Voxel key exceeds the signed 64-bit integer range")
                keys, inverse, counts = np.unique(
                    cells.astype(np.int64), axis=0, return_inverse=True, return_counts=True
                )
                sums = [np.bincount(inverse, weights=axis) for axis in chunk.T]
                rows = zip(*keys.T.tolist(), counts.tolist(), *sums, strict=True)
                self._db.executemany(
                    "INSERT INTO voxels VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (x, y, z) DO UPDATE SET "
                    "n=n+excluded.n, sx=sx+excluded.sx, "
                    "sy=sy+excluded.sy, sz=sz+excluded.sz",
                    rows,
                )

    def finish(self, output_npy_path):
        """Write centroids in lexicographic voxel order and close the database."""
        try:
            count = self._db.execute("SELECT COUNT(*) FROM voxels").fetchone()[0]
            if count == 0:
                raise ValueError("Cannot finish an empty fused cloud")

            centroids = open_memmap(output_npy_path, mode="w+", dtype="f8", shape=(count, 3))
            cursor = self._db.execute("SELECT sx/n, sy/n, sz/n FROM voxels ORDER BY x, y, z")
            start = 0
            while rows := cursor.fetchmany(self.block_points):
                stop = start + len(rows)
                centroids[start:stop] = rows
                start = stop

            discard_pages(centroids, flush=True)
            return centroids
        finally:
            self.close()


def _near_distances(first, second):
    tolerance = 8 * np.finfo(float).eps
    return np.isfinite(first) & np.isclose(first, second, rtol=tolerance, atol=0)


def _squared_distance(point, target):
    """Compare near ties exactly even when both lengths round to the same float."""
    squared = Fraction(0)
    for source_coord, target_coord in zip(point, target, strict=True):
        difference = Fraction(float(source_coord)) - Fraction(float(target_coord))
        squared += difference * difference
    return squared


def _tree_query(tree, points, bound, workers):
    """Resolve near ties exactly and break true ties by original target order."""
    distances, indices = tree.query(points, k=2, distance_upper_bound=bound, workers=workers)
    best = distances[:, 0].copy()
    nearest = indices[:, 0].copy()
    near = _near_distances(distances[:, 1], best)

    for row in np.flatnonzero(near):
        radius = np.nextafter(distances[row, 1] * (1 + 8 * np.finfo(float).eps), np.inf)
        candidates = sorted(tree.query_ball_point(points[row], radius))
        nearest[row] = min(
            candidates, key=lambda idx: _squared_distance(points[row], tree.data[idx])
        )

    matches = np.full(points.shape, np.nan)
    found = nearest != tree.n
    matches[found] = tree.data[nearest[found]]
    best[near] = np.linalg.norm(points[near] - matches[near], axis=1)
    return best, matches


class ExactNearestIndex:
    """Use one cKDTree when it fits, or search consecutive target blocks exactly."""

    def __init__(
        self, target, *, block_points=250_000, target_transform=None,
        max_tree_bytes=32 * 1024**3, workers=4,
    ):
        self.block_points = _block_size(block_points)
        self.target = np.asanyarray(target)
        if self.target.ndim != 2 or self.target.shape[1] != 3 or len(self.target) == 0:
            raise ValueError("Expected a nonempty (N, 3) target")
        if max_tree_bytes < 0:
            raise ValueError("max_tree_bytes must be nonnegative")
        if workers != -1 and workers < 1:
            raise ValueError("workers must be positive or -1")
        self.workers = workers
        self.target_transform = target_transform

        # Allow for float64 XYZ, indices, tree nodes and construction workspace.
        estimated_bytes = 96 * len(self.target)
        self._tree = None
        if estimated_bytes <= max_tree_bytes:
            self._tree = self._build_tree(self.target)

    def _build_tree(self, target):
        points = _points(target)
        if self.target_transform is not None:
            points = transform_points(points, self.target_transform)
        return cKDTree(points)

    def _blocked_query(self, points, bound):
        distances = np.full(len(points), np.inf)
        matches = np.full(points.shape, np.nan)
        for _, chunk in iter_chunks(self.target, self.block_points):
            tree = self._build_tree(chunk)
            local, neighbors = _tree_query(tree, points, bound, self.workers)
            closer = local < distances
            for row in np.flatnonzero(_near_distances(local, distances)):
                candidate = _squared_distance(points[row], neighbors[row])
                current = _squared_distance(points[row], matches[row])
                closer[row] = candidate < current
            distances[closer] = local[closer]
            matches[closer] = neighbors[closer]

        return distances, matches

    def query(self, points, *, distance_upper_bound=np.inf):
        """Return distances and target XYZ. Misses have +inf distance and NaN XYZ."""
        if np.isnan(distance_upper_bound) or distance_upper_bound < 0:
            raise ValueError("distance_upper_bound must be nonnegative")
        points = np.asanyarray(points)
        distances = np.empty(len(points), dtype=np.float64)
        matches = np.empty((len(points), 3), dtype=np.float64)

        for start, chunk in iter_chunks(points, self.block_points):
            if self._tree is None:
                local, neighbors = self._blocked_query(chunk, distance_upper_bound)
            else:
                local, neighbors = _tree_query(
                    self._tree, chunk, distance_upper_bound, self.workers
                )
            stop = start + len(chunk)
            distances[start:stop] = local
            matches[start:stop] = neighbors

        return distances, matches


def nearest_neighbors(
    source,
    target,
    output_prefix,
    *,
    block_points=250_000,
    source_transform=None,
    target_transform=None,
    index=None,
    distance_upper_bound=np.inf,
):
    """Write distance and matched XYZ arrays. A supplied index owns the target transform."""
    if index is None:
        index = ExactNearestIndex(
            target, block_points=block_points, target_transform=target_transform
        )
    size = _block_size(block_points)
    count = len(source)
    distances = open_memmap(f"{output_prefix}_distances.npy", mode="w+", dtype="f8", shape=(count,))
    matches = open_memmap(f"{output_prefix}_matches.npy", mode="w+", dtype="f8", shape=(count, 3))

    for start, chunk in iter_chunks(source, size):
        if source_transform is not None:
            chunk = transform_points(chunk, source_transform)
        local, neighbors = index.query(chunk, distance_upper_bound=distance_upper_bound)
        stop = start + len(chunk)
        distances[start:stop] = local
        matches[start:stop] = neighbors

    discard_pages(distances, flush=True)
    discard_pages(matches, flush=True)
    return distances, matches


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _ply_layout(stream):
    if stream.readline().strip() != b"ply":
        raise ValueError("Expected a PLY header")
    format_line = stream.readline().decode("ascii").split()
    if len(format_line) != 3 or format_line[0] != "format" or format_line[2] != "1.0":
        raise ValueError("Invalid PLY format declaration")
    if format_line[1] == "ascii":
        return None
    orders = {"binary_little_endian": "<", "binary_big_endian": ">"}
    if format_line[1] not in orders:
        raise ValueError("Unrecognized PLY encoding")
    order = orders[format_line[1]]

    elements = []
    for line in stream:
        fields = line.decode("ascii").split()
        if not fields or fields[0] in ("comment", "obj_info"):
            continue
        if fields == ["end_header"]:
            return order, elements
        if fields[0] == "element" and len(fields) == 3:
            count = int(fields[2])
            if count < 0:
                raise ValueError("Negative PLY element count")
            elements.append((fields[1], count, []))
        elif fields[0] == "property" and elements:
            elements[-1][2].append(fields[1:])
        else:
            raise ValueError("Invalid PLY header declaration")
    raise ValueError("Missing PLY end_header")


def _ply_dtype(name, order):
    if name not in _PLY_TYPES:
        raise ValueError(f"Unsupported PLY scalar type: {name}")
    return np.dtype(order + _PLY_TYPES[name])


def _vertex_layout(stream, order, elements):
    for element, count, properties in elements:
        if all(len(prop) == 2 for prop in properties):
            fields = [(name, _ply_dtype(kind, order)) for kind, name in properties]
            dtype = np.dtype(fields)
            if element == "vertex":
                if not {"x", "y", "z"}.issubset(dtype.names):
                    raise ValueError("PLY vertices must contain x, y and z")
                return count, dtype, stream.tell()
            stream.seek(count * dtype.itemsize, 1)
            continue

        if element == "vertex":
            raise ValueError("Binary PLY vertices require scalar properties")
        # Earlier elements with list properties have variable-length records.
        for _ in range(count):
            for prop in properties:
                if len(prop) == 2:
                    stream.seek(_ply_dtype(prop[0], order).itemsize, 1)
                elif len(prop) == 4 and prop[0] == "list":
                    length_type = _ply_dtype(prop[1], order)
                    if length_type.kind not in "iu":
                        raise ValueError("PLY list lengths must be integers")
                    raw = stream.read(length_type.itemsize)
                    length = int(np.frombuffer(raw, dtype=length_type, count=1)[0])
                    if length < 0:
                        raise ValueError("Negative PLY list length")
                    stream.seek(length * _ply_dtype(prop[2], order).itemsize, 1)
                else:
                    raise ValueError("Invalid PLY property declaration")
    raise ValueError("Missing PLY vertex element")


def iter_point_blocks(path, block_points=250_000):
    """Read XYZ from NPY or binary PLY, with optional Open3D for other formats."""
    path = Path(path)
    size = _block_size(block_points)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        points = np.load(path, mmap_mode="r", allow_pickle=False)
        for _, chunk in iter_chunks(points, size):
            yield chunk
        return

    if suffix == ".ply":
        with path.open("rb") as stream:
            layout = _ply_layout(stream)
            if layout is not None:
                count, dtype, offset = _vertex_layout(stream, *layout)
                if count == 0:
                    return
                vertices = np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=(count,))
                for start in range(0, count, size):
                    block = vertices[start:start + size]
                    xyz = np.column_stack((block["x"], block["y"], block["z"]))
                    yield _points(xyz)
                return

    try:
        import open3d
    except ImportError as error:
        raise ImportError(f"Reading {path.name} requires optional Open3D support") from error
    cloud = open3d.io.read_point_cloud(str(path))
    if cloud.is_empty():
        raise ValueError(f"Open3D could not read a nonempty point cloud from {path.name}")
    for _, chunk in iter_chunks(cloud.points, size):
        yield chunk
