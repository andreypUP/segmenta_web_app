import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops


def pore_table(labels: np.ndarray, exterior: np.ndarray = None):
    """Per-pore records: id, area_px, centroid, edge. (Feret caliper measures are
    computed separately, lazily, only for the pores actually reported — see
    core.feret / analysis — because measuring every labeled region is the
    dominant cost and most fall under the size floor.)

    A pore is ``edge`` if it touches the image array border (ImageJ's Exclude-on-edges,
    primary image-frame check), or — when ``exterior`` is given (the enhanced,
    region-of-interest mode) — if it is adjacent to an exterior (outside-ROI) pixel, so
    that pores cut by the boundary of the detected specimen region are flagged too.
    """
    height, width = labels.shape
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    if exterior is not None:
        border_mask |= ndi.binary_dilation(exterior)
    edge_labels = set(np.unique(labels[border_mask])) - {0}
    records = []
    for region in regionprops(labels):
        records.append({
            "id": int(region.label),
            "area_px": int(region.area),
            "centroid_row": float(region.centroid[0]),
            "centroid_col": float(region.centroid[1]),
            "edge": bool(region.label in edge_labels),
        })
    return records
