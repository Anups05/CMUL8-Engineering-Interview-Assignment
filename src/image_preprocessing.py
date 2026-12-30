
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import uniform_filter


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
IMAGE_ROOT = ROOT / "data" / "images"
OUTPUT_ROOT = ROOT / "evidence" / "preprocessing"

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

PREPROCESSING_VERSION = "1.0"

AVAILABLE_METHODS = (
    "original",
    "grayscale",
    "autocontrast",
    "denoise",
    "local_contrast",
    "otsu",
    "adaptive",
    "sharpen",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development_ids() -> set[str]:
    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    if sha256_file(SPLIT_PATH) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("Frozen dataset split has changed.")

    split = json.loads(
        SPLIT_PATH.read_text(encoding="utf-8-sig")
    )

    development = split["development"]
    test = split["test"]

    if len(development) != 200 or len(test) != 150:
        raise RuntimeError("Unexpected dataset split sizes.")

    dev_ids = set(development)
    test_ids = set(test)

    if len(dev_ids) != 200 or len(test_ids) != 150:
        raise RuntimeError("Duplicate document IDs detected.")

    if dev_ids.intersection(test_ids):
        raise RuntimeError("Dataset leakage detected.")

    return dev_ids


def validate_image(image: Image.Image) -> None:
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a Pillow Image.")

    if image.width <= 0 or image.height <= 0:
        raise ValueError("Image dimensions must be positive.")


def to_grayscale(image: Image.Image) -> Image.Image:
    validate_image(image)

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba.size,
            (255, 255, 255, 255),
        )

        background.alpha_composite(rgba)
        return background.convert("L")

    return image.convert("L")


def enhance_contrast(
    image: Image.Image,
    cutoff: float = 1.0,
) -> Image.Image:
    if not 0 <= cutoff < 50:
        raise ValueError("Invalid contrast cutoff.")

    return ImageOps.autocontrast(
        to_grayscale(image),
        cutoff=cutoff,
    )


def reduce_noise(
    image: Image.Image,
    size: int = 3,
) -> Image.Image:
    if size < 3 or size % 2 == 0:
        raise ValueError(
            "Median filter size must be odd and >= 3."
        )

    return to_grayscale(image).filter(
        ImageFilter.MedianFilter(size=size)
    )


def enhance_local_contrast(
    image: Image.Image,
    window_size: int = 41,
    strength: float = 0.6,
) -> Image.Image:
    """
    Local contrast enhancement using neighborhood statistics.

    This is not a full CLAHE implementation.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(
            "Window size must be odd and >= 3."
        )

    if not 0 <= strength <= 2:
        raise ValueError("Invalid enhancement strength.")

    gray = to_grayscale(image)

    pixels = np.asarray(
        gray,
        dtype=np.float32,
    )

    local_mean = uniform_filter(
        pixels,
        size=window_size,
        mode="reflect",
    )

    local_mean_square = uniform_filter(
        pixels * pixels,
        size=window_size,
        mode="reflect",
    )

    variance = np.maximum(
        local_mean_square - local_mean * local_mean,
        0,
    )

    local_std = np.sqrt(variance)

    gain = np.clip(
        32.0 / np.maximum(local_std, 8.0),
        1.0,
        3.0,
    )

    enhanced = pixels + (
        strength
        * (gain - 1.0)
        * (pixels - local_mean)
    )

    enhanced = np.clip(
        enhanced,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(enhanced)


def otsu_threshold(image: Image.Image) -> int:
    gray = to_grayscale(image)

    pixels = np.asarray(
        gray,
        dtype=np.uint8,
    )

    histogram = np.bincount(
        pixels.ravel(),
        minlength=256,
    ).astype(np.float64)

    if np.count_nonzero(histogram) <= 1:
        return int(pixels.flat[0])

    intensity = np.arange(
        256,
        dtype=np.float64,
    )

    total = histogram.sum()

    cumulative_weight = np.cumsum(histogram)

    cumulative_sum = np.cumsum(
        histogram * intensity
    )

    foreground_weight = total - cumulative_weight

    valid = (
        (cumulative_weight > 0)
        & (foreground_weight > 0)
    )

    variance = np.full(
        256,
        -1.0,
        dtype=np.float64,
    )

    numerator = (
        cumulative_sum[-1] * cumulative_weight
        - cumulative_sum * total
    ) ** 2

    denominator = (
        cumulative_weight * foreground_weight
    )

    variance[valid] = (
        numerator[valid] / denominator[valid]
    )

    return int(np.argmax(variance))


def apply_otsu(image: Image.Image) -> Image.Image:
    gray = to_grayscale(image)

    pixels = np.asarray(
        gray,
        dtype=np.uint8,
    )

    if pixels.min() == pixels.max():
        return gray.copy()

    threshold = otsu_threshold(gray)

    binary = np.where(
        pixels > threshold,
        255,
        0,
    ).astype(np.uint8)

    return Image.fromarray(binary)


def adaptive_threshold(
    image: Image.Image,
    window_size: int = 41,
    offset: float = 12.0,
) -> Image.Image:
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(
            "Window size must be odd and >= 3."
        )

    if not 0 < offset <= 255:
        raise ValueError("Invalid threshold offset.")

    gray = to_grayscale(image)

    pixels = np.asarray(
        gray,
        dtype=np.float32,
    )

    if pixels.min() == pixels.max():
        return gray.copy()

    local_mean = uniform_filter(
        pixels,
        size=window_size,
        mode="reflect",
    )

    binary = np.where(
        pixels > local_mean - offset,
        255,
        0,
    ).astype(np.uint8)

    return Image.fromarray(binary)


def sharpen_image(
    image: Image.Image,
) -> Image.Image:
    gray = enhance_contrast(image)

    return gray.filter(
        ImageFilter.UnsharpMask(
            radius=1.5,
            percent=120,
            threshold=3,
        )
    )


def preprocess_image(
    image: Image.Image,
    method: str = "autocontrast",
) -> Image.Image:
    validate_image(image)

    methods = {
        "original": lambda img: img.copy(),
        "grayscale": to_grayscale,
        "autocontrast": enhance_contrast,
        "denoise": reduce_noise,
        "local_contrast": enhance_local_contrast,
        "otsu": apply_otsu,
        "adaptive": adaptive_threshold,
        "sharpen": sharpen_image,
    }

    if method not in methods:
        raise ValueError(
            f"Unknown preprocessing method: {method}"
        )

    result = methods[method](image)

    if result.size != image.size:
        raise RuntimeError(
            "Preprocessing changed image dimensions."
        )

    return result


def image_statistics(image: Image.Image) -> dict:
    pixels = np.asarray(
        to_grayscale(image),
        dtype=np.float32,
    )

    return {
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "mean_intensity": round(
            float(pixels.mean()), 4
        ),
        "intensity_std": round(
            float(pixels.std()), 4
        ),
        "minimum_intensity": int(pixels.min()),
        "maximum_intensity": int(pixels.max()),
        "dark_pixel_fraction": round(
            float(np.mean(pixels < 128)), 6
        ),
    }


def generate_preprocessing_preview(
    document_id: str,
) -> dict:
    development_ids = load_development_ids()

    if document_id not in development_ids:
        raise ValueError(
            "Only development documents are permitted."
        )

    source_path = (
        IMAGE_ROOT
        / document_id
        / "page_001.png"
    )

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    original_hash = sha256_file(source_path)

    output_dir = OUTPUT_ROOT / document_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    with Image.open(source_path) as source:
        source.load()

        original_size = source.size

        for method in AVAILABLE_METHODS:
            result = preprocess_image(
                source,
                method,
            )

            output_path = (
                output_dir / f"{method}.png"
            )

            result.save(output_path)

            results.append({
                "method": method,
                "image_path": str(
                    output_path.relative_to(ROOT)
                ),
                "sha256": sha256_file(output_path),
                "dimensions_preserved": (
                    result.size == original_size
                ),
                "statistics": image_statistics(result),
            })

    if sha256_file(source_path) != original_hash:
        raise RuntimeError(
            "Original source image was modified."
        )

    summary = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_split": "development",
        "document_id": document_id,
        "page_number": 1,
        "source_path": str(
            source_path.relative_to(ROOT)
        ),
        "source_sha256": original_hash,
        "original_width": original_size[0],
        "original_height": original_size[1],
        "methods_generated": len(results),
        "original_image_unchanged": True,
        "all_dimensions_preserved": all(
            item["dimensions_preserved"]
            for item in results
        ),
        "ocr_cache_modified": False,
        "results": results,
    }

    summary_path = output_dir / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate development-only "
            "image preprocessing previews."
        )
    )

    parser.add_argument(
        "--document-id",
        required=True,
    )

    args = parser.parse_args()

    summary = generate_preprocessing_preview(
        args.document_id
    )

    print("\nIMAGE PREPROCESSING SUMMARY")
    print("=" * 50)

    print(
        f"Document: {summary['document_id']}"
    )

    print(
        f"Methods generated: "
        f"{summary['methods_generated']}"
    )

    print(
        f"Dimensions: "
        f"{summary['original_width']} x "
        f"{summary['original_height']}"
    )

    print(
        f"Dimensions preserved: "
        f"{summary['all_dimensions_preserved']}"
    )

    print(
        f"Original image unchanged: "
        f"{summary['original_image_unchanged']}"
    )

    print(
        f"OCR cache modified: "
        f"{summary['ocr_cache_modified']}"
    )

    print("\nMETHOD STATISTICS")

    for result in summary["results"]:
        stats = result["statistics"]

        print(
            f"{result['method']:16s} "
            f"mean={stats['mean_intensity']:8.2f} "
            f"std={stats['intensity_std']:8.2f} "
            f"dark={stats['dark_pixel_fraction']:.4f}"
        )

    print(
        f"\nSaved to: "
        f"{OUTPUT_ROOT / args.document_id}"
    )


if __name__ == "__main__":
    main()
