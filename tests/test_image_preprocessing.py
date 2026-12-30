
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_preprocessing import (
    AVAILABLE_METHODS,
    adaptive_threshold,
    apply_otsu,
    enhance_contrast,
    enhance_local_contrast,
    generate_preprocessing_preview,
    image_statistics,
    otsu_threshold,
    preprocess_image,
    reduce_noise,
    to_grayscale,
)


class TestImagePreprocessing(unittest.TestCase):

    def setUp(self):
        self.image = Image.new(
            "RGB",
            (400, 300),
            (220, 220, 220),
        )

        draw = ImageDraw.Draw(self.image)

        draw.rectangle(
            (40, 40, 180, 65),
            fill=(70, 70, 70),
        )

        draw.rectangle(
            (40, 90, 250, 110),
            fill=(100, 100, 100),
        )

    def test_grayscale_mode(self):
        result = to_grayscale(self.image)

        self.assertEqual(result.mode, "L")

    def test_grayscale_dimensions(self):
        result = to_grayscale(self.image)

        self.assertEqual(
            result.size,
            self.image.size,
        )

    def test_transparent_background(self):
        image = Image.new(
            "RGBA",
            (20, 20),
            (0, 0, 0, 0),
        )

        result = to_grayscale(image)

        self.assertEqual(
            result.getpixel((0, 0)),
            255,
        )

    def test_all_methods_preserve_dimensions(self):
        for method in AVAILABLE_METHODS:
            with self.subTest(method=method):
                result = preprocess_image(
                    self.image,
                    method,
                )

                self.assertEqual(
                    result.size,
                    self.image.size,
                )

    def test_original_image_unchanged(self):
        before = self.image.tobytes()

        for method in AVAILABLE_METHODS:
            preprocess_image(self.image, method)

        self.assertEqual(
            self.image.tobytes(),
            before,
        )

    def test_original_method_returns_copy(self):
        result = preprocess_image(
            self.image,
            "original",
        )

        self.assertIsNot(result, self.image)

        self.assertEqual(
            result.tobytes(),
            self.image.tobytes(),
        )

    def test_autocontrast(self):
        result = enhance_contrast(self.image)

        self.assertEqual(
            result.getextrema(),
            (0, 255),
        )

    def test_invalid_contrast_cutoff(self):
        with self.assertRaises(ValueError):
            enhance_contrast(
                self.image,
                cutoff=60,
            )

    def test_noise_reduction(self):
        image = Image.new(
            "L",
            (21, 21),
            255,
        )

        image.putpixel((10, 10), 0)

        result = reduce_noise(image)

        self.assertEqual(
            result.getpixel((10, 10)),
            255,
        )

    def test_invalid_median_size(self):
        with self.assertRaises(ValueError):
            reduce_noise(self.image, size=4)

    def test_local_contrast_dimensions(self):
        result = enhance_local_contrast(
            self.image
        )

        self.assertEqual(
            result.size,
            self.image.size,
        )

    def test_invalid_local_window(self):
        with self.assertRaises(ValueError):
            enhance_local_contrast(
                self.image,
                window_size=4,
            )

    def test_invalid_local_strength(self):
        with self.assertRaises(ValueError):
            enhance_local_contrast(
                self.image,
                strength=-1,
            )

    def test_otsu_threshold_range(self):
        threshold = otsu_threshold(
            self.image
        )

        self.assertGreaterEqual(threshold, 0)
        self.assertLessEqual(threshold, 255)

    def test_otsu_binary_output(self):
        result = apply_otsu(self.image)

        values = set(
            np.unique(np.asarray(result))
        )

        self.assertTrue(
            values.issubset({0, 255})
        )

    def test_otsu_separates_two_intensities(self):
        pixels = np.array(
            [[40, 40, 220, 220]],
            dtype=np.uint8,
        )

        image = Image.fromarray(pixels)

        result = np.asarray(
            apply_otsu(image)
        )

        self.assertEqual(
            result.tolist(),
            [[0, 0, 255, 255]],
        )

    def test_otsu_uniform_image(self):
        image = Image.new(
            "L",
            (20, 20),
            255,
        )

        result = apply_otsu(image)

        self.assertEqual(
            result.getextrema(),
            (255, 255),
        )

    def test_adaptive_binary_output(self):
        result = adaptive_threshold(
            self.image
        )

        values = set(
            np.unique(np.asarray(result))
        )

        self.assertTrue(
            values.issubset({0, 255})
        )

    def test_adaptive_uniform_image(self):
        image = Image.new(
            "L",
            (20, 20),
            255,
        )

        result = adaptive_threshold(image)

        self.assertEqual(
            result.getextrema(),
            (255, 255),
        )

    def test_invalid_adaptive_window(self):
        with self.assertRaises(ValueError):
            adaptive_threshold(
                self.image,
                window_size=4,
            )

    def test_invalid_adaptive_offset(self):
        with self.assertRaises(ValueError):
            adaptive_threshold(
                self.image,
                offset=-1,
            )

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            preprocess_image(
                self.image,
                "invalid_method",
            )

    def test_invalid_image_type(self):
        with self.assertRaises(TypeError):
            preprocess_image(None)

    def test_image_statistics(self):
        stats = image_statistics(
            self.image
        )

        self.assertEqual(
            stats["width"],
            400,
        )

        self.assertEqual(
            stats["height"],
            300,
        )

        self.assertGreaterEqual(
            stats["dark_pixel_fraction"],
            0,
        )

        self.assertLessEqual(
            stats["dark_pixel_fraction"],
            1,
        )

    def test_deterministic_preprocessing(self):
        for method in AVAILABLE_METHODS:
            with self.subTest(method=method):
                first = preprocess_image(
                    self.image,
                    method,
                )

                second = preprocess_image(
                    self.image,
                    method,
                )

                self.assertEqual(
                    first.tobytes(),
                    second.tobytes(),
                )

    @patch(
        "image_preprocessing.load_development_ids",
        return_value={"dev_document"},
    )
    def test_non_development_document_rejected(
        self,
        mock_ids,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "Only development documents",
        ):
            generate_preprocessing_preview(
                "held_out_document"
            )


if __name__ == "__main__":
    unittest.main()
