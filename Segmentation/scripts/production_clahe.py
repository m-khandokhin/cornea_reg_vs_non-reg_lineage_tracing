"""Fast CLAHE preprocessing for production stacks (parallel CPU or OpenCV CUDA)."""

import threading
import time

import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor


def _clahe_workers(config):
    workers = (config or {}).get("PRODUCTION_CLAHE_WORKERS")
    if workers is not None:
        return max(1, int(workers))
    workers = (config or {}).get("MAX_WORKERS")
    if workers is not None:
        return max(1, int(workers))
    return max(1, min(56, ((__import__("os").cpu_count() or 1)) - 1))


def _clahe_tile_grid(config):
    grid = (config or {}).get("PRODUCTION_CLAHE_TILE_GRID") or [8, 8]
    if isinstance(grid, (list, tuple)) and len(grid) >= 2:
        return max(2, int(grid[0])), max(2, int(grid[1]))
    return (8, 8)


def _clahe_clip_limit(config):
    return float((config or {}).get("PRODUCTION_CLAHE_CLIP_LIMIT") or 1.5)


def _cuda_available():
    try:
        return int(cv2.cuda.getCudaEnabledDeviceCount()) > 0
    except Exception:
        return False


def _resolve_backend(config):
    mode = str((config or {}).get("PRODUCTION_CLAHE_BACKEND") or "auto").lower()
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda" if _cuda_available() else "cpu"
    return "cuda" if _cuda_available() else "cpu"


def _ensure_uint8_slice(sl):
    if sl.dtype == np.uint8 and sl.flags["C_CONTIGUOUS"]:
        return sl
    return np.ascontiguousarray(sl, dtype=np.uint8)


def _apply_clahe_cpu_parallel(img, out, clip_limit, tile_grid, workers, log_fn=print):
    z_total = int(img.shape[0])
    local = threading.local()

    def _clahe():
        if not getattr(local, "clahe", None):
            local.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        return local.clahe

    def _process_z(z):
        out[z] = _clahe().apply(_ensure_uint8_slice(img[z]))

    t0 = time.time()
    if workers <= 1 or z_total < 4:
        for z in range(z_total):
            _process_z(z)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            executor.map(_process_z, range(z_total), chunksize=max(1, z_total // (workers * 8)))
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] CLAHE CPU done "
            f"{time.time() - t0:.1f}s ({z_total} slices, workers={workers})"
        )


def _apply_clahe_cuda_parallel(img, out, clip_limit, tile_grid, workers, log_fn=print):
    z_total = int(img.shape[0])
    local = threading.local()

    def _ctx():
        if not getattr(local, "ready", False):
            local.clahe = cv2.cuda.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
            local.stream = cv2.cuda.Stream()
            local.gpu_in = cv2.cuda_GpuMat()
            local.gpu_out = cv2.cuda_GpuMat()
            local.ready = True
        return local

    def _process_z(z):
        ctx = _ctx()
        sl = _ensure_uint8_slice(img[z])
        ctx.gpu_in.upload(sl, ctx.stream)
        ctx.gpu_out = ctx.clahe.apply(ctx.gpu_in, ctx.stream)
        out[z] = ctx.gpu_out.download(stream=ctx.stream)
        ctx.stream.waitForCompletion()

    t0 = time.time()
    if workers <= 1 or z_total < 4:
        for z in range(z_total):
            _process_z(z)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            executor.map(_process_z, range(z_total), chunksize=max(1, z_total // (workers * 4)))
    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] CLAHE CUDA done "
            f"{time.time() - t0:.1f}s ({z_total} slices, workers={workers})"
        )


def apply_production_clahe(img, config=None, out_path=None, log_fn=print):
    """Apply slice-wise CLAHE; writes to memmap when out_path is set."""
    config = config or {}
    img = np.asarray(img)
    if img.ndim != 3:
        raise ValueError(f"CLAHE expects 3D ZYX volume, got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"CLAHE expects uint8 input, got {img.dtype}")

    shape = tuple(int(s) for s in img.shape)
    clip_limit = _clahe_clip_limit(config)
    tile_grid = _clahe_tile_grid(config)
    workers = _clahe_workers(config)
    backend = _resolve_backend(config)

    if log_fn:
        log_fn(
            f"[{time.strftime('%H:%M:%S')}] CLAHE start shape={shape} "
            f"clip={clip_limit} grid={tile_grid} backend={backend} workers={workers}"
        )

    if out_path:
        out = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=shape)
    else:
        out = np.empty(shape, dtype=np.uint8)

    t0 = time.time()
    if backend == "cuda":
        try:
            _apply_clahe_cuda_parallel(img, out, clip_limit, tile_grid, workers, log_fn=log_fn)
        except Exception as exc:
            if log_fn:
                log_fn(
                    f"[{time.strftime('%H:%M:%S')}] CLAHE CUDA failed ({exc}); falling back to CPU"
                )
            _apply_clahe_cpu_parallel(img, out, clip_limit, tile_grid, workers, log_fn=log_fn)
    else:
        _apply_clahe_cpu_parallel(img, out, clip_limit, tile_grid, workers, log_fn=log_fn)

    if log_fn:
        log_fn(f"[{time.strftime('%H:%M:%S')}] CLAHE total {time.time() - t0:.1f}s")
    return out
