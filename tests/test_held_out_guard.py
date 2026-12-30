
"""Authorization and integrity tests for held-out inference."""

import sys
import json

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
    sha256_file,
    read_json,
    require,
    resolve_project_file,
    verify_fingerprints,
)


@pytest.fixture
def guard():

    return HeldOutGuard()


class TestFrozenDatasetSplit:

    def test_development_count(self, guard):

        assert len(guard.development_ids) == 200

    def test_held_out_count(self, guard):

        assert len(guard.test_ids) == 150

    def test_partitions_disjoint(self, guard):

        assert not (
            guard.development_ids
            & guard.test_ids
        )

    def test_total_document_count(self, guard):

        assert len(
            guard.development_ids
            | guard.test_ids
        ) == 350

    def test_development_document_authorized(
        self,
        guard,
    ):

        document_id = sorted(
            guard.development_ids
        )[0]

        guard.authorize_document(
            document_id,
            "development",
        )

    def test_test_document_rejected_as_development(
        self,
        guard,
    ):

        document_id = sorted(
            guard.test_ids
        )[0]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_document(
                document_id,
                "development",
            )

    def test_development_document_rejected_as_test(
        self,
        guard,
    ):

        document_id = sorted(
            guard.development_ids
        )[0]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_document(
                document_id,
                "test",
            )

    @pytest.mark.parametrize(
        "document_id",
        [
            "",
            "unknown_document",
            "../invalid_document",
            "synthetic_missing_document",
        ],
    )
    def test_unknown_document_rejected(
        self,
        guard,
        document_id,
    ):

        with pytest.raises(HeldOutAccessError):

            guard.authorize_document(
                document_id,
                "development",
            )

    @pytest.mark.parametrize(
        "split",
        [
            "",
            "validation",
            "training",
            "unknown",
        ],
    )
    def test_invalid_split_rejected(
        self,
        guard,
        split,
    ):

        document_id = sorted(
            guard.development_ids
        )[0]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_document(
                document_id,
                split,
            )


class TestPreFreezeAuthorization:

    def test_missing_final_freeze_rejected(
        self,
        tmp_path,
    ):

        # Use an isolated project containing only
        # the frozen split manifest.
        split_directory = (
            tmp_path / "artifacts"
        )

        split_directory.mkdir()

        source = (
            ROOT
            / "artifacts"
            / "dataset_split.json"
        )

        destination = (
            split_directory
            / "dataset_split.json"
        )

        destination.write_bytes(
            source.read_bytes()
        )

        isolated_guard = HeldOutGuard(
            root=tmp_path
        )

        document_id = sorted(
            isolated_guard.test_ids
        )[0]

        with pytest.raises(HeldOutAccessError):

            isolated_guard.authorize_document(
                document_id,
                "test",
            )

    def test_incomplete_batch_rejected(
        self,
        guard,
    ):

        document_ids = sorted(
            guard.test_ids
        )[:-1]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_complete_test_batch(
                document_ids
            )

    def test_duplicate_batch_rejected(
        self,
        guard,
    ):

        document_ids = sorted(
            guard.test_ids
        )

        document_ids[-1] = document_ids[0]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_complete_test_batch(
                document_ids
            )

    def test_mixed_partition_batch_rejected(
        self,
        guard,
    ):

        document_ids = sorted(
            guard.test_ids
        )

        document_ids[-1] = sorted(
            guard.development_ids
        )[0]

        with pytest.raises(HeldOutAccessError):

            guard.authorize_complete_test_batch(
                document_ids
            )

    def test_empty_batch_rejected(
        self,
        guard,
    ):

        with pytest.raises(HeldOutAccessError):

            guard.authorize_complete_test_batch([])


class TestIntegrityHelpers:

    def test_require_accepts_true(self):

        require(True, "Valid condition")

    def test_require_rejects_false(self):

        with pytest.raises(HeldOutAccessError):

            require(False, "Invalid condition")

    def test_sha256_is_stable(self, tmp_path):

        path = tmp_path / "sample.txt"

        path.write_text(
            "original",
            encoding="utf-8",
        )

        first = sha256_file(path)

        second = sha256_file(path)

        assert first == second

        assert len(first) == 64

    def test_sha256_detects_changes(
        self,
        tmp_path,
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "original",
            encoding="utf-8",
        )

        before = sha256_file(path)

        path.write_text(
            "modified",
            encoding="utf-8",
        )

        assert sha256_file(path) != before

    def test_valid_fingerprint_accepted(
        self,
        tmp_path,
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "frozen content",
            encoding="utf-8",
        )

        verify_fingerprints(
            {
                "sample.txt": sha256_file(path),
            },
            tmp_path,
        )

    def test_modified_fingerprint_rejected(
        self,
        tmp_path,
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "original",
            encoding="utf-8",
        )

        expected = sha256_file(path)

        path.write_text(
            "modified",
            encoding="utf-8",
        )

        with pytest.raises(HeldOutAccessError):

            verify_fingerprints(
                {"sample.txt": expected},
                tmp_path,
            )

    def test_missing_fingerprint_file_rejected(
        self,
        tmp_path,
    ):

        with pytest.raises(HeldOutAccessError):

            verify_fingerprints(
                {"missing.txt": "a" * 64},
                tmp_path,
            )

    def test_empty_fingerprint_mapping_rejected(
        self,
        tmp_path,
    ):

        with pytest.raises(HeldOutAccessError):

            verify_fingerprints(
                {},
                tmp_path,
            )

    def test_valid_relative_path(
        self,
        tmp_path,
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "content",
            encoding="utf-8",
        )

        resolved = resolve_project_file(
            tmp_path,
            "sample.txt",
        )

        assert resolved == path.resolve()

    def test_absolute_path_rejected(
        self,
        tmp_path,
    ):

        path = tmp_path / "sample.txt"

        path.write_text(
            "content",
            encoding="utf-8",
        )

        with pytest.raises(HeldOutAccessError):

            resolve_project_file(
                tmp_path,
                str(path.resolve()),
            )

    def test_path_traversal_rejected(
        self,
        tmp_path,
    ):

        project = tmp_path / "project"

        project.mkdir()

        outside = tmp_path / "outside.txt"

        outside.write_text(
            "outside project",
            encoding="utf-8",
        )

        with pytest.raises(HeldOutAccessError):

            resolve_project_file(
                project,
                "../outside.txt",
            )

    def test_json_object_accepted(
        self,
        tmp_path,
    ):

        path = tmp_path / "valid.json"

        path.write_text(
            json.dumps({"valid": True}),
            encoding="utf-8",
        )

        assert read_json(path) == {
            "valid": True,
        }

    @pytest.mark.parametrize(
        "value",
        [
            [],
            [1, 2],
            "invalid",
            123,
            None,
        ],
    )
    def test_non_object_json_rejected(
        self,
        tmp_path,
        value,
    ):

        path = tmp_path / "invalid.json"

        path.write_text(
            json.dumps(value),
            encoding="utf-8",
        )

        with pytest.raises(HeldOutAccessError):

            read_json(path)
