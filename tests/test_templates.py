import numpy as np
import pytest

from animgen.keyframes.templates import CAMERA, CAMERA_V2, make_template, make_template_v2


@pytest.mark.parametrize("make, cameras", [(make_template, CAMERA), (make_template_v2, CAMERA_V2)])
def test_every_camera_gives_a_512_rgb_map(make, cameras):
    for camera in cameras:
        for n_chars in (0, 1, 2):
            img = make(camera, n_chars=n_chars)
            assert img.size == (512, 512)
            assert img.mode == "RGB"


@pytest.mark.parametrize("make", [make_template, make_template_v2])
def test_characters_add_bright_foreground(make):
    empty = np.asarray(make("medium", n_chars=0), dtype=float)
    with_char = np.asarray(make("medium", n_chars=1), dtype=float)
    # Depth convention: bright = near. A character must make the map brighter somewhere.
    assert with_char.max() > empty.max()
