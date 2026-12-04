import unittest
from bsm.wgc import crop_bounds


class WgcCropTests(unittest.TestCase):
    def test_borderless(self):
        self.assertEqual(crop_bounds((1440, 2560, 4), (100, 200, 2560, 1440),
                                     dict(left=140, top=220, width=310, height=290), []),
                         (40, 20, 350, 310))

    def test_window_border(self):
        self.assertEqual(crop_bounds((1108, 1936, 4), (108, 128, 1920, 1080),
                                     dict(left=138, top=148, width=200, height=200),
                                     [(100, 100, 1936, 1108)]),
                         (38, 48, 238, 248))

    def test_unknown_dimensions(self):
        with self.assertRaises(ValueError):
            crop_bounds((600, 800, 4), (0, 0, 1920, 1080),
                        dict(left=40, top=20, width=200, height=200), [])

    def test_outside_client(self):
        with self.assertRaises(ValueError):
            crop_bounds((1080, 1920, 4), (0, 0, 1920, 1080),
                        dict(left=1800, top=900, width=200, height=200), [])
