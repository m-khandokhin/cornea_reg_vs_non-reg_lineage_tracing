"""Fast centroids extraction from 3D labels using bounding boxes or C++ batch."""
import os, ctypes
import numpy as np
import pandas as pd
from scipy import ndimage

# Try to load C++ centroids DLL
_CENT_DLL = None

def _try_load_centroids_dll():
    global _CENT_DLL
    if _CENT_DLL is False:
        return None
    if _CENT_DLL is None:
        try:
            dll_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "cpp", "centroids_fast.dll")
            if not os.path.isfile(dll_path):
                _CENT_DLL = False
                return None
            dll = ctypes.CDLL(dll_path)
            dll.compute_centroids.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int64),
            ]
            dll.compute_centroids.restype = ctypes.c_int32
            _CENT_DLL = dll
        except Exception:
            _CENT_DLL = False
            return None
    return _CENT_DLL


def extract_centroids(labels: np.ndarray, use_cpp=True) -> pd.DataFrame:
    """Extract centroids from 3D labels.
    
    If use_cpp=True and centroids_fast.dll is available, uses C++ batch centroids.
    Otherwise uses Python bounding box method (slower for many labels).
    """
    max_id = int(labels.max())
    if max_id == 0:
        return pd.DataFrame(columns=["id", "centroid_z", "centroid_y", "centroid_x"])
    
    dll = _try_load_centroids_dll() if use_cpp else None
    
    if dll is not None:
        return _extract_centroids_cpp(labels, max_id, dll)
    else:
        return _extract_centroids_py(labels, max_id)


def _extract_centroids_cpp(labels, max_id, dll):
    """C++ batch centroid computation — single pass over full volume."""
    Z, Y, X = labels.shape
    
    out_z = np.zeros(max_id + 1, dtype=np.float32)
    out_y = np.zeros(max_id + 1, dtype=np.float32)
    out_x = np.zeros(max_id + 1, dtype=np.float32)
    out_c = np.zeros(max_id + 1, dtype=np.int64)
    
    # Avoid copy if already C-contiguous int32 (saves ~336 GB RAM)
    if labels.dtype != np.int32:
        labels = labels.astype(np.int32, copy=False)
    if not labels.flags['C_CONTIGUOUS']:
        labels = np.ascontiguousarray(labels)
    
    dll.compute_centroids(
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        Z, Y, X, max_id,
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    
    ids, zs, ys, xs = [], [], [], []
    for i in range(1, max_id + 1):
        if out_c[i] > 0:
            ids.append(i)
            zs.append(float(out_z[i]))
            ys.append(float(out_y[i]))
            xs.append(float(out_x[i]))
    
    return pd.DataFrame({"id": ids, "centroid_z": zs, "centroid_y": ys, "centroid_x": xs})


def _extract_centroids_py(labels, max_id):
    """Python bounding box method."""
    slices = ndimage.find_objects(labels)
    
    ids, zs, ys, xs = [], [], [], []
    
    for i in range(1, max_id + 1):
        slc = slices[i - 1]
        if slc is None:
            continue
        sub = labels[slc]
        mask = sub == i
        cz, cy, cx = ndimage.center_of_mass(mask)
        ids.append(i)
        zs.append(cz + slc[0].start)
        ys.append(cy + slc[1].start)
        xs.append(cx + slc[2].start)
    
    return pd.DataFrame({"id": ids, "centroid_z": zs, "centroid_y": ys, "centroid_x": xs})
