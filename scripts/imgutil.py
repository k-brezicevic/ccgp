"""Image helpers that run inside Blender's bundled Python (numpy only, no PIL)."""
import bpy
import numpy as np
from collections import deque


def load_rgb(path):
    """Return float32 array (H, W, 3) in 0..1, row 0 = TOP of image."""
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "sRGB"
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    arr = px.reshape(h, w, 4)[::-1, :, :3]  # Blender stores bottom-up
    return np.ascontiguousarray(arr)


def load_rgba(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return np.ascontiguousarray(px.reshape(h, w, 4)[::-1])


def downscale(a, f):
    h, w = a.shape[:2]
    h2, w2 = h // f, w // f
    a = a[:h2 * f, :w2 * f]
    return a.reshape(h2, f, w2, f, *a.shape[2:]).mean(axis=(1, 3))


def save_rgb(path, arr, alpha=None):
    """arr: (H, W, 3) or (H, W) float 0..1, row 0 = top; alpha: (H, W) 0..1 (RGBA PNG) or None (opaque)"""
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    h, w = arr.shape[:2]
    img = bpy.data.images.new("tmp_save", w, h, alpha=True)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = arr[::-1]
    if alpha is not None:
        rgba[:, :, 3] = alpha[::-1]
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def largest_component(mask):
    """Keep the largest 4-connected True region."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    best, best_n, cur = 0, 0, 0
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys, xs):
        if labels[sy, sx]:
            continue
        cur += 1
        n = 0
        q = deque([(sy, sx)])
        labels[sy, sx] = cur
        while q:
            y, x = q.popleft()
            n += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = cur
                    q.append((ny, nx))
        if n > best_n:
            best, best_n = cur, n
    return labels == best


def fill_holes(mask):
    """Fill background regions not connected to the image border."""
    h, w = mask.shape
    outside = np.zeros_like(mask)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not mask[y, x] and not outside[y, x]:
                outside[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                q.append((ny, nx))
    return ~outside


def box_blur(a, r):
    """Separable box blur, radius r, on 2D float array."""
    if r <= 0:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(p, axis=0)
    c = np.vstack([np.zeros((1, c.shape[1])), c])
    a = (c[k:] - c[:-k]) / k
    c = np.cumsum(a, axis=1)
    c = np.hstack([np.zeros((c.shape[0], 1)), c])
    return (c[:, k:] - c[:, :-k]) / k


def segment(rgb, thresh=0.10):
    """Foreground mask for a subject on a plain grey backdrop."""
    h, w, _ = rgb.shape
    # background model: per-row median of the left/right 4% borders (handles vertical gradients / floor)
    bw = max(8, int(w * 0.04))
    border = np.concatenate([rgb[:, :bw], rgb[:, -bw:]], axis=1)
    bg = np.median(border, axis=1)  # (H, 3)
    bg = np.stack([box_blur(bg[:, i:i + 1].repeat(3, 1), 15)[:, 1] for i in range(3)], axis=1)
    d = rgb - bg[:, None, :]
    lum = np.abs(d.mean(axis=2))
    # chroma: skin is warm, backdrop is neutral grey
    chroma = np.abs(d[:, :, 0] - d[:, :, 2])
    score = np.maximum(lum, chroma * 1.5)
    score = box_blur(score, 2)
    mask = score > thresh
    mask = largest_component(mask)
    mask = fill_holes(mask)
    # light smoothing of the edge
    mask = box_blur(mask.astype(np.float32), 2) > 0.5
    return mask
