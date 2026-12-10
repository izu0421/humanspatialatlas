"""Microns per coordinate unit of a standardised section, read from the h5ad itself.

Every catalogue consumer assumes obsm['spatial'] is in microns. That holds for every technology the
catalogue measured until 2026-12-10, but NOT for the 67 bin2cell Visium HD cell objects in
hsa/visium_hd_cells/: they keep full-resolution image pixels (0.27 um/px), so an unscaled
nearest-partner distance there is 3.7x too large and the full-data NN screen would read 22 "um"
spacing for 6 um cells. One function, imported by 01_sections.py and 04_measure.py, so the two can
never disagree on the scale.

Rule: a bin2cell object (uns/hsa/cell_calling starts "bin2cell"), or any file whose units say
pixels -> Space Ranger's microns_per_pixel from uns/spatial/*/scalefactors, falling back to
uns/hsa/coord_um_per_unit. Anything else -> 1.0. A file that needs a scale and has none raises:
a silent 1.0 is the bug this module exists to prevent.

Why bin2cell is keyed on the method and NOT on the units label: measured 2026-12-10 on all 67
objects, the label says "unknown" on 30 and "microns" on 4 of them, yet every one is in full-res
image pixels. Calibrated against the parent bin grid (pitch = bin size in um), the 33 objects that
share their parent's frame give microns_per_pixel to within 0.1% (2 of them sit on 8 um and 2 on
16 um parents, which is also exact); with that scale all 67 land at 5.8-13.4 um cell spacing and a
6.4-6.8 mm (11.1 mm for the one 11 mm capture) tissue width, which a Visium HD capture allows.
"""
import h5py


def _s(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def um_per_unit(h: h5py.File) -> float:
    uns = h.get("uns")
    hsa = uns.get("hsa") if uns is not None else None
    units = _s(hsa["coord_coord_units"][()]) if hsa is not None and "coord_coord_units" in hsa else ""
    calling = _s(hsa["cell_calling"][()]) if hsa is not None and "cell_calling" in hsa else ""
    if units.lower() not in ("pixel", "pixels", "px") and not calling.startswith("bin2cell"):
        return 1.0
    sp = uns.get("spatial")
    if sp is not None:
        for lib in sp:
            sf = sp[lib].get("scalefactors")
            if sf is not None and "microns_per_pixel" in sf:
                v = float(sf["microns_per_pixel"][()])
                if 0.05 < v < 5:
                    return v
    if "coord_um_per_unit" in hsa:
        try:
            v = float(_s(hsa["coord_um_per_unit"][()]))
        except ValueError:                      # stored as b'unknown' on some files
            v = float("nan")
        if 0.05 < v < 5:
            return v
    raise ValueError("coordinates are in pixels but the file carries no usable microns_per_pixel")


def um_per_unit_path(path: str) -> float:
    with h5py.File(path, "r") as h:
        return um_per_unit(h)
