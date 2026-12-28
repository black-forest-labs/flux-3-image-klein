from io import BytesIO
from unittest import TestCase

from PIL import Image

from flux3.pipeline import prepare_multi_reference, prepare_reference
from flux3.pup import policy_reference


class ReferenceTests(TestCase):
    def assert_reference_matches(self, image, expected):
        self.assertEqual(policy_reference(image, 1), policy_reference(expected, 1))
        self.assertEqual(prepare_reference(image), prepare_reference(expected))
        self.assertEqual(prepare_multi_reference(image), prepare_multi_reference(expected))

    def test_transparent_reference_matches_white_background(self):
        image = Image.new("RGBA", (96, 64), (0, 0, 0, 0))
        image.paste((0, 0, 0, 128), (32, 0, 64, 64))
        image.paste((0, 0, 0, 255), (64, 0, 96, 64))

        expected = Image.new("RGB", image.size, "white")
        expected.paste((127, 127, 127), (32, 0, 64, 64))
        expected.paste("black", (64, 0, 96, 64))

        self.assert_reference_matches(image, expected)

    def test_transparent_palette_entry(self):
        image = Image.new("P", (64, 64))
        image.putpalette([0, 0, 0])
        image.info["transparency"] = 0
        self.assert_reference_matches(image, Image.new("RGB", image.size, "white"))

    def test_rgb_png_with_transparent_color(self):
        color = (5, 41, 34)
        source = Image.new("RGB", (65, 65), (5, 41, 35))
        source.paste(color, (0, 0, 32, 65))
        expected = source.copy()
        expected.paste("white", (0, 0, 32, 65))

        png = BytesIO()
        source.save(png, format="PNG", transparency=color)
        png.seek(0)
        with Image.open(png) as image:
            self.assert_reference_matches(image, expected)
