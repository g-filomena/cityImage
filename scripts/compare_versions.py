"""Compare two versions of cityImage on real cities, element by element.

usage:
    python scripts/compare_versions.py run <out dir> <expected version> [city ...]
    python scripts/compare_versions.py compare <old dir> <new dir> <report.md>

``run`` imports whichever cityImage comes first on the path (set ``PYTHONPATH`` to the version's
source folder), checks it is ``<expected version>``, and for each city of ``CITIES`` computes
``image_of_the_city`` with the default configuration. It writes ``<city>_<element>.pkl`` for every
element, and ``<city>.log`` with the timing and the warnings. Set ``CITYIMAGE_OVERPASS_URL`` to use
an Overpass instance of one's own; with the same OSMnx cache folder (``<out dir>/../cache``), both
versions read the same OSM answers.

``compare`` matches the rows of each element by geometry (snapped to a 1 mm grid, lines in either
direction) and, for every column, counts the matched rows whose values differ, the NaN on each side
and, for numbers, the rank correlation. Columns naming districts are compared as partitions (adjusted
Rand index); district polygons by their best overlap (IoU).
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = {
    "freiburg": {
        "place": "Münsterplatz, Freiburg im Breisgau, Germany",
        "download_method": "distance_from_address",
        "distance": 2000,
        "crs": "EPSG:32632",
    },
    "sarajevo": {
        "place": (43.858, 18.418),
        "download_method": "distance_from_point",
        "distance": 2500,
        "crs": "EPSG:32634",
    },
    "boston": {
        "place": (42.357, -71.064),
        "download_method": "distance_from_point",
        "distance": 1500,
        "crs": "EPSG:32619",
    },
}
ELEMENTS = ("paths", "nodes", "edges", "districts", "landmarks")


# ----------------------------------------------------------------------------------------- run


def run(out_dir: Path, expected: str, cities: list[str]) -> None:
    import osmnx as ox

    import cityImage as ci

    version = getattr(ci, "__version__", "?")
    source = Path(ci.__file__).resolve().parent
    if version != expected:
        sys.exit(f"cityImage {version} imported from {source}, expected {expected}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(out_dir.parent / "cache")
    if os.environ.get("CITYIMAGE_OVERPASS_URL"):
        ox.settings.overpass_url = os.environ["CITYIMAGE_OVERPASS_URL"]

    for city in cities or list(CITIES):
        log = out_dir / f"{city}.log"
        handler = logging.FileHandler(log, mode="w")
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        logging.getLogger("osmnx").setLevel(logging.WARNING)
        root.info("cityImage %s from %s", version, source)
        start = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                img = ci.image_of_the_city(**CITIES[city])
            for element, layer in img.layers().items():
                with open(out_dir / f"{city}_{element}.pkl", "wb") as f:
                    pickle.dump(layer, f)
            counts = Counter(f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught)
            for message, n in counts.most_common():
                root.info("warning x%d %s", n, message)
            root.info("done in %.0f s", time.perf_counter() - start)
        except Exception:
            root.error(
                "failed after %.0f s\n%s", time.perf_counter() - start, traceback.format_exc()
            )
        finally:
            root.removeHandler(handler)
            handler.close()


# ------------------------------------------------------------------------------------- compare


def _keys(gdf) -> pd.Series:
    """Each row's geometry as text, snapped to a 1 mm grid and in normal form."""
    import shapely

    geoms = shapely.normalize(shapely.set_precision(gdf.geometry.values, 0.001))
    return pd.Series(shapely.to_wkb(geoms, hex=True), index=gdf.index)


def _match(old, new):
    """The rows of ``old`` and ``new`` with the same geometry, side by side, and the counts."""
    ko, kn = _keys(old), _keys(new)
    dup_old, dup_new = int(ko.duplicated(keep=False).sum()), int(kn.duplicated(keep=False).sum())
    o = old.assign(_key=ko.to_numpy())[~ko.duplicated(keep=False).to_numpy()]
    n = new.assign(_key=kn.to_numpy())[~kn.duplicated(keep=False).to_numpy()]
    both = o.drop(columns=o.geometry.name).merge(
        n.drop(columns=n.geometry.name), on="_key", suffixes=("__old", "__new")
    )
    counts = {
        "rows old": len(old),
        "rows new": len(new),
        "matched": len(both),
        "only old": int((~o["_key"].isin(n["_key"])).sum()),
        "only new": int((~n["_key"].isin(o["_key"])).sum()),
        "same geometry repeated (old/new)": f"{dup_old}/{dup_new}",
    }
    return both, counts


def _ari(a: pd.Series, b: pd.Series) -> float:
    """Adjusted Rand index of two labellings (NaN as a label of its own)."""
    table = pd.crosstab(a.astype(str), b.astype(str)).to_numpy()

    def pairs(x):
        return float((x * (x - 1) / 2).sum())

    n = table.sum()
    index, rows, cols, total = (
        pairs(table),
        pairs(table.sum(1)),
        pairs(table.sum(0)),
        n * (n - 1) / 2,
    )
    expected = rows * cols / total if total else 0.0
    top = (rows + cols) / 2 - expected
    return 1.0 if top == 0 else (index - expected) / top


def _is_district(column: str) -> bool:
    return "district" in column.lower() or "region" in column.lower()


def _columns(both, old_cols, new_cols) -> pd.DataFrame:
    rows = []
    for column in sorted(set(old_cols) & set(new_cols)):
        a, b = both[f"{column}__old"], both[f"{column}__new"]
        row = {"column": column, "nan old": int(a.isna().sum()), "nan new": int(b.isna().sum())}
        numeric = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        if _is_district(column):
            ari = _ari(a, b)
            row["differ"] = 0 if ari > 1 - 1e-12 else "partition"
            row["note"] = f"ARI {ari:.3f}, groups {a.nunique()} -> {b.nunique()}"
        elif numeric:
            x, y = a.astype(float).to_numpy(), b.astype(float).to_numpy()
            same = np.isclose(x, y, rtol=1e-6, atol=1e-9) | (np.isnan(x) & np.isnan(y))
            row["differ"] = int((~same).sum())
            known = ~(np.isnan(x) | np.isnan(y))
            note = []
            if (~same & known).any():
                note.append(f"max abs diff {np.nanmax(np.abs(x[known] - y[known])):.4g}")
            if known.sum() > 2 and np.nanstd(x[known]) > 0 and np.nanstd(y[known]) > 0:
                rho = pd.Series(x[known]).corr(pd.Series(y[known]), method="spearman")
                note.append(f"spearman {rho:.4f}")
            row["note"] = ", ".join(note)
        else:
            # missing on both sides is the same (pandas' string dtype keeps NaN through astype)
            same = (a.astype(str) == b.astype(str)).fillna(False) | (a.isna() & b.isna())
            row["differ"] = int((~same).sum())
            row["note"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(none)\n"
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(False))


def _districts(old, new) -> str:
    import shapely

    lines = [f"- districts: {len(old)} -> {len(new)}"]
    if len(old) and len(new):
        go, gn = old.geometry.to_numpy(), new.geometry.to_numpy()
        best = []
        for g in gn:
            inter = shapely.area(shapely.intersection(g, go))
            union = shapely.area(shapely.union(g, go))
            best.append(float(np.max(np.where(union > 0, inter / union, 0))))
        best = np.array(best)
        lines.append(
            f"- each new district's best IoU with an old one: median {np.median(best):.2f}, "
            f"min {best.min():.2f}, at least 0.8: {(best >= 0.8).sum()} of {len(best)}"
        )
        lines.append(
            f"- total area (km2): {old.area.sum() / 1e6:.2f} -> {new.area.sum() / 1e6:.2f}"
        )
    return "\n".join(lines) + "\n"


def compare(old_dir: Path, new_dir: Path, report: Path) -> None:
    out = [f"# {old_dir.name} -> {new_dir.name}\n"]
    for city in CITIES:
        out.append(f"\n## {city}\n")
        for side in (old_dir, new_dir):
            log = side / f"{city}.log"
            text = log.read_text() if log.exists() else "(no log)"
            tail = [
                line for line in text.splitlines() if "done in" in line or "failed after" in line
            ]
            warns = [line for line in text.splitlines() if "warning x" in line]
            out.append(
                f"\n{side.name}: {' / '.join(tail[-1:]) or '(no end line)'}; "
                f"{len(warns)} kinds of warning\n"
            )
            out.extend(f"    {w.split('warning ', 1)[1]}\n" for w in warns)
        for element in ELEMENTS:
            po, pn = old_dir / f"{city}_{element}.pkl", new_dir / f"{city}_{element}.pkl"
            out.append(f"\n### {element}\n\n")
            if not (po.exists() and pn.exists()):
                out.append(f"missing: old {po.exists()}, new {pn.exists()}\n")
                continue
            old, new = pd.read_pickle(po), pd.read_pickle(pn)
            gtype = new.geom_type.mode().iat[0] if len(new) else "?"
            if "Line" in gtype:
                out.append(
                    f"- length (km): {old.length.sum() / 1e3:.3f} -> {new.length.sum() / 1e3:.3f}\n"
                )
            if element == "districts":
                out.append(_districts(old, new))
            both, counts = _match(old, new)
            out.append("- " + "; ".join(f"{k}: {v}" for k, v in counts.items()) + "\n")
            gone = sorted(set(old.columns) - set(new.columns))
            added = sorted(set(new.columns) - set(old.columns))
            if gone or added:
                out.append(f"- columns only old: {gone}; only new: {added}\n")
            if len(both):
                table = _columns(
                    both, old.columns.drop(old.geometry.name), new.columns.drop(new.geometry.name)
                )
                changed = table[(table["differ"] != 0) | (table["nan old"] != table["nan new"])]
                out.append(
                    f"\n{len(table) - len(changed)} common columns identical on matched rows; "
                    "the others:\n\n"
                )
                out.append(_table(changed))
    report.write_text("".join(out))


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif len(sys.argv) == 5 and sys.argv[1] == "compare":
        compare(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit(__doc__)
