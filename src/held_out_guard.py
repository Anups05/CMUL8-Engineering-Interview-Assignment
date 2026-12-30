
"""Authorization and integrity checks for held-out inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = Path("artifacts/dataset_split.json")

FINAL_FREEZE_PATH = Path(
    "artifacts/freezes/final_pipeline_v1.json"
)

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_DEVELOPMENT_COUNT = 200
EXPECTED_TEST_COUNT = 150

EXPECTED_OCR_MODE = "field_policy"

EXPECTED_FIELD_POLICY = {
    "invoice_date": "control+sparse_text",
    "invoice_number": "control+sparse_text",
    "total_amount": "control",
    "amount_due": "control",
    "purchase_order": "control",
}


class HeldOutAccessError(RuntimeError):
    """Raised when held-out access cannot be authorized."""


def sha256_file(path: Path) -> str:
    """Calculate a file fingerprint without loading it into memory."""

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object and reject invalid input."""

    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError) as exc:
        raise HeldOutAccessError(
            f"Unable to read JSON: {path}"
        ) from exc

    if not isinstance(data, dict):
        raise HeldOutAccessError(
            f"Expected JSON object: {path}"
        )

    return data


def require(condition: bool, message: str) -> None:
    """Enforce an authorization condition."""

    if not condition:
        raise HeldOutAccessError(message)


def resolve_project_file(
    root: Path,
    relative_path: str | Path,
) -> Path:
    """Resolve a file while preventing paths outside the project."""

    root = root.resolve()
    relative_path = Path(relative_path)

    require(
        not relative_path.is_absolute(),
        f"Absolute path rejected: {relative_path}",
    )

    path = (root / relative_path).resolve()

    require(
        path.is_relative_to(root),
        f"Path outside project rejected: {relative_path}",
    )

    require(
        path.is_file(),
        f"Required file missing: {relative_path}",
    )

    return path


def load_split(
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load and verify the original frozen dataset partition."""

    path = resolve_project_file(root, SPLIT_PATH)

    require(
        sha256_file(path) == EXPECTED_SPLIT_SHA256,
        "Frozen dataset split fingerprint mismatch.",
    )

    split = read_json(path)

    development = split.get("development")
    test = split.get("test")

    require(
        isinstance(development, list)
        and isinstance(test, list),
        "Invalid dataset partition structure.",
    )

    require(
        all(
            isinstance(item, str) and bool(item.strip())
            for item in development + test
        ),
        "Invalid document identifier.",
    )

    require(
        len(development) == EXPECTED_DEVELOPMENT_COUNT,
        "Unexpected development document count.",
    )

    require(
        len(test) == EXPECTED_TEST_COUNT,
        "Unexpected held-out document count.",
    )

    development_ids = set(development)
    test_ids = set(test)

    require(
        len(development_ids) == len(development),
        "Duplicate development identifiers.",
    )

    require(
        len(test_ids) == len(test),
        "Duplicate test identifiers.",
    )

    require(
        development_ids.isdisjoint(test_ids),
        "Development and test partitions overlap.",
    )

    return split


def verify_fingerprints(
    fingerprints: dict[str, str],
    root: Path = PROJECT_ROOT,
) -> int:
    """Verify every declared file fingerprint."""

    require(
        isinstance(fingerprints, dict)
        and bool(fingerprints),
        "Missing file fingerprints.",
    )

    verified = 0

    for relative_path, expected_hash in fingerprints.items():

        require(
            isinstance(relative_path, str)
            and isinstance(expected_hash, str)
            and len(expected_hash) == 64
            and all(
                char in "0123456789abcdef"
                for char in expected_hash.lower()
            ),
            "Invalid fingerprint record.",
        )

        path = resolve_project_file(
            root,
            relative_path,
        )

        require(
            sha256_file(path) == expected_hash.lower(),
            f"Fingerprint mismatch: {relative_path}",
        )

        verified += 1

    return verified


class HeldOutGuard:
    """Fail-closed authorization for the held-out partition."""

    def __init__(
        self,
        root: Path = PROJECT_ROOT,
    ) -> None:

        self.root = Path(root).resolve()

        split = load_split(self.root)

        self.development_ids = frozenset(
            split["development"]
        )

        self.test_ids = frozenset(
            split["test"]
        )

    def verify_final_freeze(self) -> dict[str, Any]:
        """Require a valid final freeze before test inference."""

        freeze_path = resolve_project_file(
            self.root,
            FINAL_FREEZE_PATH,
        )

        freeze = read_json(freeze_path)

        require(
            freeze.get("freeze_id") == "final_pipeline_v1",
            "Unexpected final freeze identifier.",
        )

        require(
            freeze.get("freeze_type") == "final_pipeline",
            "Development candidate freeze is not sufficient.",
        )

        require(
            freeze.get("final_test_freeze") is True,
            "Final test freeze has not been completed.",
        )

        require(
            freeze.get("freeze_validation_passed") is True,
            "Final freeze validation did not pass.",
        )

        require(
            freeze.get("human_annotation_review_completed")
            is True,
            "Development human review is incomplete.",
        )

        require(
            freeze.get("held_out_test_accessed") is False,
            "Freeze must precede held-out inference.",
        )

        require(
            freeze.get("dataset_split_sha256")
            == EXPECTED_SPLIT_SHA256,
            "Freeze references a different dataset split.",
        )

        require(
            freeze.get("development_document_count")
            == EXPECTED_DEVELOPMENT_COUNT,
            "Freeze development count mismatch.",
        )

        require(
            freeze.get("held_out_document_count")
            == EXPECTED_TEST_COUNT,
            "Freeze held-out count mismatch.",
        )

        require(
            freeze.get("selected_ocr_mode")
            == EXPECTED_OCR_MODE,
            "Frozen OCR mode mismatch.",
        )

        require(
            freeze.get("field_policy")
            == EXPECTED_FIELD_POLICY,
            "Frozen field policy mismatch.",
        )

        for group in (
            "source_and_configuration_hashes",
            "input_artifact_hashes",
            "baseline_cache_hashes",
        ):
            verify_fingerprints(
                freeze.get(group),
                self.root,
            )

        require(
            len(freeze["baseline_cache_hashes"])
            == EXPECTED_DEVELOPMENT_COUNT,
            "Development OCR cache count mismatch.",
        )

        return freeze

    def authorize_document(
        self,
        document_id: str,
        dataset_split: str = "development",
    ) -> None:
        """Authorize a document without reading its image."""

        require(
            dataset_split in {"development", "test"},
            f"Unsupported dataset split: {dataset_split}",
        )

        if dataset_split == "development":

            require(
                document_id in self.development_ids,
                f"Not a development document: {document_id}",
            )

            return

        require(
            document_id in self.test_ids,
            f"Not a held-out document: {document_id}",
        )

        self.verify_final_freeze()

    def authorize_complete_test_batch(
        self,
        document_ids: list[str],
    ) -> dict[str, Any]:
        """Authorize only the complete held-out partition."""

        require(
            len(document_ids) == EXPECTED_TEST_COUNT,
            "Held-out inference requires exactly 150 documents.",
        )

        require(
            len(set(document_ids)) == len(document_ids),
            "Duplicate held-out document identifiers.",
        )

        require(
            set(document_ids) == self.test_ids,
            "Held-out batch does not match the frozen partition.",
        )

        return self.verify_final_freeze()
