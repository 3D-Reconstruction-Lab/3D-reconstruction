"""Input photo normalization (auto-framing) for Pixel2Mesh inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage


_REMBG_SESSION = None


def _get_rembg_session():
    """Lazily initialize and cache the rembg ONNX session."""
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        import rembg  # noqa: PLC0415

        _REMBG_SESSION = rembg.new_session("u2net")
    return _REMBG_SESSION


class FramingError(Exception):
    """Raised when an uploaded photo cannot be cleanly separated from its background."""


def load_framing(path: str | Path) -> Optional[dict]:
    """Load calibrated framing statistics from JSON, or return None if missing."""
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _estimate_border_bg(rgb: np.ndarray, border_px: int = 4) -> np.ndarray:
    """Estimate background RGB color as the median of a border frame."""
    h, w = rgb.shape[:2]
    b = min(border_px, max(1, h // 4), max(1, w // 4))
    top = rgb[:b, :, :].reshape(-1, 3)
    bottom = rgb[h - b :, :, :].reshape(-1, 3)
    left = rgb[b : h - b, :b, :].reshape(-1, 3)
    right = rgb[b : h - b, w - b :, :].reshape(-1, 3)
    border_pixels = np.concatenate([top, bottom, left, right], axis=0)
    return np.median(border_pixels, axis=0)


def normalize_photo(
    img: Image.Image,
    framing: dict,
    size: int = 224,
    bg_threshold: float = 30.0,
    use_rembg: bool = False,
    category: Optional[str] = None,
) -> tuple[Image.Image, dict]:
    """
    Re-frame an uploaded image to match ShapeNetP2M training render framing.

    Returns (224x224 RGB PIL.Image, info dict).
    Does not mutate the input image.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    rgb = arr[..., :3].astype(np.float32)

    has_transparency = float((alpha < 250).mean()) > 0.01
    bg_color: Optional[list[int]] = None

    if not has_transparency and float(rgb.std()) < 1.0:
        raise FramingError("No object found. Use a photo with a plain, uniform background.")

    rembg_alpha: Optional[np.ndarray] = None
    if use_rembg:
        try:
            import rembg  # noqa: PLC0415

            removed = rembg.remove(rgba, session=_get_rembg_session())
            rembg_arr = np.asarray(removed, dtype=np.uint8)
            rembg_alpha = rembg_arr[..., 3]
            raw_mask = rembg_alpha > 127
        except ImportError:
            # Fall back to standard mask if rembg is not installed
            use_rembg = False

    if not use_rembg:
        if has_transparency:
            raw_mask = alpha > 127
        else:
            bg_rgb = _estimate_border_bg(rgb, border_px=4)
            bg_color = [int(round(c)) for c in bg_rgb]
            dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=-1)
            raw_mask = dist > bg_threshold

    # Clean the mask: opening removes specks, closing + fill_holes smooths interior
    struct_3 = np.ones((3, 3), dtype=bool)
    cleaned = ndimage.binary_opening(raw_mask, structure=struct_3)
    cleaned = ndimage.binary_closing(cleaned, structure=struct_3)
    cleaned = ndimage.binary_fill_holes(cleaned)

    if not cleaned.any():
        raise FramingError("No object found. Use a photo with a plain, uniform background.")

    # Dilate a few pixels before connected-component labeling so thin detached parts stay grouped
    dilated = ndimage.binary_dilation(cleaned, structure=np.ones((7, 7), dtype=bool))
    labeled, num_features = ndimage.label(dilated)
    if num_features == 0:
        raise FramingError("No object found. Use a photo with a plain, uniform background.")

    # Pick the component with the largest number of un-dilated foreground pixels
    counts = np.bincount(labeled.ravel(), weights=cleaned.ravel().astype(np.int64))
    counts[0] = 0
    best_label = int(np.argmax(counts))
    kept_mask = cleaned & (labeled == best_label)

    fg_fraction = float(kept_mask.mean())
    if fg_fraction == 0.0:
        raise FramingError("No object found. Use a photo with a plain, uniform background.")
    if fg_fraction > 0.85:
        raise FramingError("The background isn't plain enough to separate the object.")

    warnings: list[str] = []
    touches = (
        int(kept_mask[0, :].any())
        + int(kept_mask[-1, :].any())
        + int(kept_mask[:, 0].any())
        + int(kept_mask[:, -1].any())
    )
    if touches >= 3:
        warnings.append("The object looks cropped by the photo edge.")

    ys, xs = np.where(kept_mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bbox = [x0, y0, x1, y1]

    # Composite cropped foreground onto pure white
    crop_rgb = rgb[y0:y1, x0:x1, :]
    if use_rembg and rembg_alpha is not None:
        crop_alpha = (
            rembg_alpha[y0:y1, x0:x1, None].astype(np.float32) / 255.0
        ) * kept_mask[y0:y1, x0:x1, None].astype(np.float32)
    elif has_transparency and not use_rembg:
        crop_alpha = (alpha[y0:y1, x0:x1, None].astype(np.float32) / 255.0) * kept_mask[y0:y1, x0:x1, None].astype(np.float32)
    else:
        crop_alpha = kept_mask[y0:y1, x0:x1, None].astype(np.float32)

    composited = crop_rgb * crop_alpha + 255.0 * (1.0 - crop_alpha)
    crop_img = Image.fromarray(np.clip(composited, 0, 255).astype(np.uint8), mode="RGB")

    # Use per-category framing if available so scaling matches gallery renders
    cat_key = category.lower() if category else None
    cat_framing = (
        framing.get("per_category", {}).get(cat_key, framing)
        if cat_key
        else framing
    )

    # Resize so larger side equals fraction * size
    crop_w, crop_h = x1 - x0, y1 - y0
    target_fraction = float(cat_framing.get("fraction", framing["fraction"]))
    scale = (target_fraction * size) / float(max(crop_w, crop_h))
    new_w = max(1, min(size, int(round(crop_w * scale))))
    new_h = max(1, min(size, int(round(crop_h * scale))))

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    resized = crop_img.resize((new_w, new_h), resample=resampling)

    # Paste onto white canvas centered at (0.5 + dx, 0.5 + dy), clamped so nothing is cut off
    dx = float(cat_framing.get("dx", framing.get("dx", 0.0)))
    dy = float(cat_framing.get("dy", framing.get("dy", 0.0)))
    cx = (0.5 + dx) * size
    cy = (0.5 + dy) * size
    paste_x = int(round(cx - new_w / 2.0))
    paste_y = int(round(cy - new_h / 2.0))
    paste_x = max(0, min(size - new_w, paste_x))
    paste_y = max(0, min(size - new_h, paste_y))

    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(resized, (paste_x, paste_y))

    info = {
        "applied": True,
        "bbox": bbox,
        "scale": float(scale),
        "bg_color": bg_color,
        "fg_fraction": fg_fraction,
        "warnings": warnings,
    }
    return canvas, info
