"""automorph_stage.py: a photo that cannot be decoded is reported, not fatal."""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from automorph_stage import readable_fov_width  # noqa: E402


def _fundus(path, w=400, h=300):
    yy, xx = np.ogrid[:h, :w]
    disc = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= (0.45 * h) ** 2
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[disc] = (180, 80, 40)
    Image.fromarray(rgb).save(path, quality=95)


def test_readable_photo_gives_fov_width(tmp_path):
    p = tmp_path / "ok.jpg"
    _fundus(p)
    w, err = readable_fov_width(str(p))
    assert err is None
    assert 0.8 * 270 <= w <= 1.2 * 270          # the disc is 0.9 * 300 px wide


def test_truncated_photo_is_reported(tmp_path):
    from PIL import ImageFile
    p = tmp_path / "ok.jpg"
    _fundus(p)
    data = p.read_bytes()
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(data[: len(data) // 3])
    before = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True       # as dataset.py sets it on import
    try:
        w, err = readable_fov_width(str(bad))
        assert ImageFile.LOAD_TRUNCATED_IMAGES is True   # restored
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = before
    assert np.isnan(w) and err is not None


def test_non_image_is_reported(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"not a jpeg")
    w, err = readable_fov_width(str(p))
    assert np.isnan(w) and err is not None
