"""Unit tests for ml/framing.py using synthetic images."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.framing import FramingError, load_framing, normalize_photo

SAMPLE_FRAMING = {
    "fraction": 0.65,
    "dx": 0.0,
    "dy": 0.0,
}


def _foreground_bbox_on_white(img: Image.Image, thresh: int = 240):
    arr = np.asarray(img.convert("RGB"))
    fg = np.any(arr < thresh, axis=-1)
    ys, xs = np.where(fg)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def test_off_center_object_on_gray_background():
    # Small dark chair-like rectangle-with-legs shape in the top-left of a gray image
    img = Image.new("RGB", (300, 300), (180, 180, 180))
    draw = ImageDraw.Draw(img)
    # Seat + back + two legs
    draw.rectangle([20, 20, 60, 45], fill=(30, 30, 30))
    draw.rectangle([20, 45, 28, 70], fill=(30, 30, 30))
    draw.rectangle([52, 45, 60, 70], fill=(30, 30, 30))

    out, info = normalize_photo(img, SAMPLE_FRAMING, size=224)
    assert out.size == (224, 224)
    assert out.mode == "RGB"
    assert info["applied"] is True
    assert info["bg_color"] == [180, 180, 180]

    x0, y0, x1, y1 = _foreground_bbox_on_white(out)
    max_side = max(x1 - x0, y1 - y0)
    expected_side = SAMPLE_FRAMING["fraction"] * 224
    assert abs(max_side - expected_side) <= 2.0

    # Output centered near (112, 112)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    assert abs(cx - 112.0) <= 3.0
    assert abs(cy - 112.0) <= 3.0

    # Corners should be pure white
    out_arr = np.asarray(out)
    assert np.all(out_arr[0, 0] == 255)
    assert np.all(out_arr[-1, -1] == 255)


def test_uniform_image_raises_framing_error():
    img = Image.new("RGB", (200, 200), (120, 140, 160))
    with pytest.raises(FramingError, match="No object found"):
        normalize_photo(img, SAMPLE_FRAMING)


def test_noisy_busy_background_raises_or_warns_without_crash():
    rng = np.random.default_rng(42)
    # High-contrast random noise across the entire image
    arr = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    try:
        out, info = normalize_photo(img, SAMPLE_FRAMING)
        assert out.size == (224, 224)
        assert isinstance(info["warnings"], list)
    except FramingError as exc:
        assert len(str(exc)) > 10


def test_rgba_transparent_matches_plain_background():
    # Plain white RGB version
    rgb_img = Image.new("RGB", (240, 240), (255, 255, 255))
    draw_rgb = ImageDraw.Draw(rgb_img)
    draw_rgb.rectangle([40, 50, 120, 150], fill=(40, 60, 90))

    # RGBA transparent version
    rgba_img = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    draw_rgba = ImageDraw.Draw(rgba_img)
    draw_rgba.rectangle([40, 50, 120, 150], fill=(40, 60, 90, 255))

    out_rgb, info_rgb = normalize_photo(rgb_img, SAMPLE_FRAMING, size=224)
    out_rgba, info_rgba = normalize_photo(rgba_img, SAMPLE_FRAMING, size=224)

    assert info_rgb["bbox"] == info_rgba["bbox"]
    assert abs(info_rgb["scale"] - info_rgba["scale"]) < 1e-5
    assert _foreground_bbox_on_white(out_rgb) == _foreground_bbox_on_white(out_rgba)


def test_disconnected_thin_parts_kept():
    img = Image.new("RGB", (224, 224), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    # Main body: y in [40, 100], x in [70, 140]
    draw.rectangle([70, 40, 140, 100], fill=(20, 20, 20))
    # Thin leg separated by a 2-px gap: y in [103, 160], x in [75, 80]
    draw.rectangle([75, 103, 80, 160], fill=(20, 20, 20))

    out, info = normalize_photo(img, SAMPLE_FRAMING, size=224)
    # Bounding box must include the thin leg down to y=161
    x0, y0, x1, y1 = info["bbox"]
    assert y1 >= 160
    assert y0 <= 41


def test_idempotence_on_render_like_image():
    # Create an already-framed 224x224 render-like RGBA image matching SAMPLE_FRAMING
    img = Image.new("RGBA", (224, 224), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    side = int(round(SAMPLE_FRAMING["fraction"] * 224))  # 146
    x0 = (224 - side) // 2
    y0 = (224 - side) // 2
    draw.rectangle([x0, y0, x0 + side - 1, y0 + side - 1], fill=(60, 80, 110, 255))

    first, _ = normalize_photo(img, SAMPLE_FRAMING, size=224)
    second, _ = normalize_photo(first, SAMPLE_FRAMING, size=224)

    b1 = _foreground_bbox_on_white(first)
    b2 = _foreground_bbox_on_white(second)
    for c1, c2 in zip(b1, b2):
        assert abs(c1 - c2) < 3


def test_determinism_and_no_input_mutation():
    img = Image.new("RGBA", (200, 180), (220, 220, 220, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([30, 40, 110, 120], fill=(50, 50, 50, 255))
    before = np.asarray(img).copy()

    out1, info1 = normalize_photo(img, SAMPLE_FRAMING, size=224)
    out2, info2 = normalize_photo(img, SAMPLE_FRAMING, size=224)

    # Input image must not be mutated
    assert np.array_equal(before, np.asarray(img))
    # Deterministic output
    assert np.array_equal(np.asarray(out1), np.asarray(out2))
    assert info1 == info2


def test_load_framing_missing_returns_none(tmp_path):
    assert load_framing(tmp_path / "missing.json") is None
