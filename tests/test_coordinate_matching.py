"""Image-coordinate inputs through PyAutoGUI's public wrapper signatures."""
from collections import namedtuple
from types import SimpleNamespace
import unittest

from harness2.coordinate_runtime import install_image_coordinates


class CoordinateMatching(unittest.TestCase):
    def make_gui(self, size):
        events = []
        Point = namedtuple('Point', 'x y')
        Box = namedtuple('Box', 'left top width height')
        gui = SimpleNamespace()

        def locateOnScreen(*args, **kwargs):
            events.append(('region', kwargs.get('region'), kwargs.get('confidence')))
            return Box(300, 150, 60, 30)

        def locateCenterOnScreen(*args, **kwargs):
            box = gui.locateOnScreen(*args, **kwargs)
            return Point(box.left + box.width // 2, box.top + box.height // 2)

        def click(x=None, y=None):
            if isinstance(x, str):
                x = gui.locateOnScreen(x)
            if isinstance(x, tuple):
                x, y = (x[0] + x[2] // 2, x[1] + x[3] // 2) if len(x) == 4 else x
            events.append(('click', x, y))

        gui.locateOnScreen = locateOnScreen
        gui.locateCenterOnScreen = locateCenterOnScreen
        gui.click = click
        gui.size = lambda: (1920, 1080)
        gui.resolution = gui.size
        install_image_coordinates(gui, *size)
        return gui, events

    def test_matching_region_kwargs_and_results(self):
        for size in [(1920, 1080), (1280, 720)]:
            scale = 1920 / size[0]
            for name in ['locateOnScreen', 'locateCenterOnScreen']:
                gui, events = self.make_gui(size)
                region = [100, 60, 200, 100]
                result = getattr(gui, name)('template.png', region=region, confidence=0.9)
                self.assertEqual(events[0], ('region', tuple(int(v * scale) for v in region), 0.9))
                expected = (300 / scale, 150 / scale, 60 / scale, 30 / scale) if name == 'locateOnScreen' else (330 / scale, 165 / scale)
                self.assertEqual(result, expected)
                self.assertEqual(region, [100, 60, 200, 100])

    def test_click_accepts_returned_boxes_and_template_filenames(self):
        for size in [(1920, 1080), (1280, 720)]:
            for kind in ('box', 'point', 'filename'):
                gui, events = self.make_gui(size)
                target = (gui.locateOnScreen('template.png') if kind == 'box' else
                          gui.locateCenterOnScreen('template.png') if kind == 'point' else 'template.png')
                gui.click(target)
                # Nested template lookup must not divide coordinates twice.
                self.assertEqual(events[-1], ('click', 330, 165))

    def test_malformed_targets_and_regions_are_not_silently_truncated(self):
        gui, events = self.make_gui((1280, 720))
        for region in [(1, 2, 3), (1, 2, 3, 4, 5), '1234']:
            with self.assertRaises(ValueError):
                gui.locateOnScreen('template.png', region=region)
        for target in [(1, 2, 3), (1, 2, 3, 4, 5)]:
            with self.assertRaises(ValueError):
                gui.click(target)
        with self.assertRaises(ValueError):
            gui.click((1, 2, 3, 4), y=5)
        self.assertEqual(events, [])

    def test_resolution_alias_uses_the_same_canvas(self):
        for size in [(1920, 1080), (1280, 720)]:
            gui, _ = self.make_gui(size)
            self.assertEqual(gui.size(), size)
            self.assertEqual(gui.resolution(), size)


if __name__ == '__main__':
    unittest.main()
