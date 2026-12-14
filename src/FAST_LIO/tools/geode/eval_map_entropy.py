#!/usr/bin/env python3
"""Evaluate point cloud map sharpness via Mean Map Entropy (MME) and local surface thickness."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

TYPE_DTYPE = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "<i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("U", 1): "<u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
}


def load_pcd_xyz(path: Path) -> np.ndarray:
    """Load finite XYZ coordinates from a PCD file (DATA binary or DATA ascii)."""
    meta = {}
    with path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF in PCD header: {path}")
            line = raw.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            meta[key] = parts[1:]
            if key == "DATA":
                break

        mode = meta["DATA"][0].lower()
        fields = meta["FIELDS"]
        sizes = [int(s) for s in meta["SIZE"]]
        types = meta["TYPE"]
        counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
        n_points = int(meta["POINTS"][0])

        if mode == "binary":
            dtype_fields = []
            for name, typ, sz, cnt in zip(fields, types, sizes, counts):
                dt = TYPE_DTYPE[(typ, sz)]
                dtype_fields.append((name, dt) if cnt == 1 else (name, dt, (cnt,)))
            rec = np.dtype(dtype_fields)
            buf = f.read(n_points * rec.itemsize)
            arr = np.frombuffer(buf, dtype=rec)
            xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
        elif mode == "ascii":
            ix = fields.index("x")
            iy = fields.index("y")
            iz = fields.index("z")
            arr = np.loadtxt(f, usecols=(ix, iy, iz), dtype=np.float64)
            xyz = np.atleast_2d(arr)
        else:
            raise RuntimeError(f"Unsupported PCD DATA mode: {mode} in {path}")

    mask = np.isfinite(xyz).all(axis=1)
    return xyz[mask]


def voxel_downsample(pts: np.ndarray, leaf: float) -> np.ndarray:
    """Deterministic centroid-free first-hit voxel downsample at given leaf size."""
    if leaf <= 0.0 or len(pts) == 0:
        return pts
    coords = np.floor(pts / leaf).astype(np.int64)
    _, first_idx = np.unique(coords, axis=0, return_index=True)
    return pts[np.sort(first_idx)]


def evaluate_mme(
    xyz: np.ndarray,
    voxel_leaf: float = 0.05,
    radius: float = 0.35,
    min_neighbors: int = 12,
    max_queries: int = 4000,
    seed: int = 42,
) -> dict:
    """Compute Mean Map Entropy (MME), median surface thickness, and median planarity."""
    raw_count = int(len(xyz))
    pts = voxel_downsample(xyz, voxel_leaf)
    voxel_count = int(len(pts))
    if voxel_count < min_neighbors:
        return {
            "points_raw": raw_count,
            "points_voxel": voxel_count,
            "queries_valid": 0,
            "mme_mean": float("nan"),
            "mme_median": float("nan"),
            "thickness_median_m": float("nan"),
            "thickness_p90_m": float("nan"),
            "planarity_median": float("nan"),
        }

    cells = np.floor(pts / radius).astype(np.int64)
    grid = defaultdict(list)
    for idx, c in enumerate(cells):
        grid[(int(c[0]), int(c[1]), int(c[2]))].append(idx)
    grid_np = {k: np.asarray(v, dtype=np.int64) for k, v in grid.items()}

    rng = np.random.default_rng(seed)
    n_q = min(max_queries, voxel_count)
    q_indices = rng.choice(voxel_count, size=n_q, replace=False)

    r2 = radius * radius
    const_term = 0.5 * 3.0 * np.log(2.0 * np.pi * np.e)
    entropies = []
    thicknesses = []
    planarities = []

    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for qi in q_indices:
        q = pts[qi]
        cx, cy, cz = int(cells[qi, 0]), int(cells[qi, 1]), int(cells[qi, 2])
        cand_chunks = []
        for dx, dy, dz in offsets:
            arr = grid_np.get((cx + dx, cy + dy, cz + dz))
            if arr is not None:
                cand_chunks.append(arr)
        if not cand_chunks:
            continue
        cand_idx = np.concatenate(cand_chunks)
        if len(cand_idx) < min_neighbors:
            continue
        diffs = pts[cand_idx] - q
        d2 = np.einsum("ij,ij->i", diffs, diffs)
        nbrs = pts[cand_idx[d2 <= r2]]
        if len(nbrs) < min_neighbors:
            continue

        centered = nbrs - np.mean(nbrs, axis=0)
        cov = (centered.T @ centered) / float(len(nbrs))
        eigvals = np.linalg.eigvalsh(cov)  # ascending: l0 <= l1 <= l2
        l0 = float(max(eigvals[0], 1e-9))
        l1 = float(max(eigvals[1], 1e-9))
        l2 = float(max(eigvals[2], 1e-9))

        mme = const_term + 0.5 * np.log(l0 * l1 * l2)
        entropies.append(mme)
        thicknesses.append(np.sqrt(max(0.0, float(eigvals[0]))))
        planarities.append((l1 - l0) / max(l2, 1e-9))

    if not entropies:
        return {
            "points_raw": raw_count,
            "points_voxel": voxel_count,
            "queries_valid": 0,
            "mme_mean": float("nan"),
            "mme_median": float("nan"),
            "thickness_median_m": float("nan"),
            "thickness_p90_m": float("nan"),
            "planarity_median": float("nan"),
        }

    ent_arr = np.asarray(entropies, dtype=np.float64)
    thk_arr = np.asarray(thicknesses, dtype=np.float64)
    pln_arr = np.asarray(planarities, dtype=np.float64)
    return {
        "points_raw": raw_count,
        "points_voxel": voxel_count,
        "queries_valid": int(len(ent_arr)),
        "mme_mean": round(float(np.mean(ent_arr)), 4),
        "mme_median": round(float(np.median(ent_arr)), 4),
        "thickness_median_m": round(float(np.median(thk_arr)), 4),
        "thickness_p90_m": round(float(np.percentile(thk_arr, 90)), 4),
        "planarity_median": round(float(np.median(pln_arr)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Mean Map Entropy on PCD maps.")
    parser.add_argument("pcds", nargs="+", type=Path, help="Input .pcd file(s)")
    parser.add_argument("--voxel", type=float, default=0.05, help="Voxel leaf size [m]")
    parser.add_argument("--radius", type=float, default=0.35, help="Neighborhood radius [m]")
    parser.add_argument("--min-neighbors", type=int, default=12)
    parser.add_argument("--max-queries", type=int, default=4000)
    args = parser.parse_args()

    out = {}
    for p in args.pcds:
        xyz = load_pcd_xyz(p)
        out[str(p)] = evaluate_mme(
            xyz,
            voxel_leaf=args.voxel,
            radius=args.radius,
            min_neighbors=args.min_neighbors,
            max_queries=args.max_queries,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
