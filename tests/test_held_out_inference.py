
"""Functional safeguard tests for held-out inference adapters."""

import sys
import io
import copy

from pathlib import Path
from types import SimpleNamespace

import pytest

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


from ocr_engine import CONFIG

from enhanced_ocr import build_variants

from image_preprocessing import preprocess_image

from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
)

from held_out_ocr import (
    configuration_for_source,
    prepare_ocr_input,
    HeldOutOCREngine,
)

from held_out_baseline import (
    HeldOutBaselineExtractor,
)

from held_out_improved import (
    HeldOutImprovedExtractor,
    build_test_prediction,
)

from run_held_out import (
    validate_run_id,
    verify_batch_coverage,
    build_failed_prediction,
)

from validate_predictions import PredictionValidator


@pytest.fixture
def synthetic_image():

    image = Image.new(
        "RGB",
        (300, 200),
        "white",
    )

    yield image

    image.close()


class TestFrozenOCRConfiguration:

    def test_control_configuration(self):

        assert configuration_for_source(
            "control"
        ) == CONFIG

    def test_sparse_configuration(self):

        variants = {
            variant.name: variant
            for variant in build_variants(
                CONFIG["psm"]
            )
        }

        variant = variants["sparse_text"]

        expected = {
            **CONFIG,
            "psm": variant.psm,
            "preprocessing": variant.preprocessing,
        }

        assert configuration_for_source(
            "sparse_text"
        ) == expected

    def test_configuration_returns_copy(self):

        original = copy.deepcopy(CONFIG)

        configuration = configuration_for_source(
            "control"
        )

        configuration["psm"] = 99

        assert CONFIG == original

    @pytest.mark.parametrize(
        "source",
        [
            "",
            "contrast",
            "adaptive",
            "otsu",
            "sharpen",
            "uniform_text",
            "unknown",
        ],
    )
    def test_unselected_sources_rejected(
        self,
        source,
    ):

        with pytest.raises(ValueError):

            configuration_for_source(source)

    def test_control_input_bytes(
        self,
        synthetic_image,
    ):

        buffer = io.BytesIO()

        synthetic_image.save(
            buffer,
            format="PNG",
        )

        actual = prepare_ocr_input(
            synthetic_image,
            "control",
        )

        assert actual == buffer.getvalue()

    def test_sparse_input_bytes(
        self,
        synthetic_image,
    ):

        processed = preprocess_image(
            synthetic_image,
            "original",
        )

        try:

            buffer = io.BytesIO()

            processed.save(
                buffer,
                format="PNG",
            )

            actual = prepare_ocr_input(
                synthetic_image,
                "sparse_text",
            )

            assert actual == buffer.getvalue()

        finally:

            if processed is not synthetic_image:

                processed.close()

    @pytest.mark.parametrize(
        "source",
        ["control", "sparse_text"],
    )
    def test_image_dimensions_preserved(
        self,
        synthetic_image,
        source,
    ):

        input_bytes = prepare_ocr_input(
            synthetic_image,
            source,
        )

        with Image.open(
            io.BytesIO(input_bytes)
        ) as result:

            assert result.size == (300, 200)


class TestAuthorizationBeforeOCR:

    @pytest.mark.parametrize(
        "adapter",
        [
            HeldOutOCREngine,
            HeldOutBaselineExtractor,
            HeldOutImprovedExtractor,
        ],
    )
    def test_constructor_requires_final_freeze(
        self,
        monkeypatch,
        adapter,
    ):

        def reject_freeze(self):

            raise HeldOutAccessError(
                "Synthetic missing freeze"
            )

        monkeypatch.setattr(
            HeldOutGuard,
            "verify_final_freeze",
            reject_freeze,
        )

        with pytest.raises(HeldOutAccessError):

            adapter()

    def test_ocr_rejects_unknown_document(self):

        adapter = HeldOutOCREngine.__new__(
            HeldOutOCREngine
        )

        adapter.guard = SimpleNamespace(
            test_ids=frozenset(
                {"synthetic_allowed"}
            )
        )

        with pytest.raises(HeldOutAccessError):

            adapter.validate_document(
                "synthetic_unknown",
                1,
            )

    @pytest.mark.parametrize(
        "page_number",
        [0, 2, -1, True, "1", None],
    )
    def test_ocr_rejects_invalid_page(
        self,
        page_number,
    ):

        adapter = HeldOutOCREngine.__new__(
            HeldOutOCREngine
        )

        adapter.guard = SimpleNamespace(
            test_ids=frozenset(
                {"synthetic_allowed"}
            )
        )

        with pytest.raises(HeldOutAccessError):

            adapter.validate_document(
                "synthetic_allowed",
                page_number,
            )


class TestPredictionConstruction:

    @pytest.fixture
    def document_id(self):

        # Only read the frozen membership manifest.
        # No document image or annotation is opened.
        return sorted(
            HeldOutGuard().test_ids
        )[0]

    def test_success_prediction(
        self,
        document_id,
    ):

        prediction = build_test_prediction(
            document_id=document_id,
            fields=[],
            elapsed_seconds=0.1,
            errors=[],
            page_processed=True,
        )

        assert prediction["status"] == "success"

        assert prediction["dataset_split"] == "test"

        assert prediction["method"] == "improved"

        assert prediction["pages_processed"] == [1]

        PredictionValidator().validate_or_raise(
            prediction
        )

    def test_partial_prediction(
        self,
        document_id,
    ):

        prediction = build_test_prediction(
            document_id=document_id,
            fields=[],
            elapsed_seconds=0.1,
            errors=["Synthetic sparse OCR failure"],
            page_processed=True,
        )

        assert prediction["status"] == "partial"

        PredictionValidator().validate_or_raise(
            prediction
        )

    def test_failed_prediction(
        self,
        document_id,
    ):

        prediction = build_test_prediction(
            document_id=document_id,
            fields=[],
            elapsed_seconds=0.1,
            errors=["Synthetic execution failure"],
            page_processed=False,
            failed=True,
        )

        assert prediction["status"] == "failed"

        assert prediction["fields"] == []

        assert prediction["errors"]

        PredictionValidator().validate_or_raise(
            prediction
        )

    def test_failure_requires_error(
        self,
        document_id,
    ):

        with pytest.raises(HeldOutAccessError):

            build_test_prediction(
                document_id=document_id,
                fields=[],
                elapsed_seconds=0.1,
                errors=[],
                page_processed=False,
                failed=True,
            )

    def test_success_requires_processed_page(
        self,
        document_id,
    ):

        with pytest.raises(HeldOutAccessError):

            build_test_prediction(
                document_id=document_id,
                fields=[],
                elapsed_seconds=0.1,
                errors=[],
                page_processed=False,
            )


class TestImprovedFailureHandling:

    @pytest.fixture
    def extractor(self):

        extractor = (
            HeldOutImprovedExtractor.__new__(
                HeldOutImprovedExtractor
            )
        )

        extractor.guard = SimpleNamespace(
            test_ids=frozenset(
                {"synthetic_allowed"}
            )
        )

        return extractor

    def test_missing_control_cache_is_execution_failure(
        self,
        extractor,
    ):

        extractor.engine = SimpleNamespace(
            collect_ocr=lambda document_id: (
                {
                    "control": {
                        "document_id": document_id,
                        "cache_hit": False,
                        "words": [],
                    },
                },
                {},
                [],
            )
        )

        with pytest.raises(RuntimeError) as error:

            extractor.collect_ocr(
                "synthetic_allowed"
            )

        assert not isinstance(
            error.value,
            HeldOutAccessError,
        )

        assert "cache hit missing" in str(
            error.value
        )

    def test_wrong_control_identity_rejected(
        self,
        extractor,
    ):

        extractor.engine = SimpleNamespace(
            collect_ocr=lambda document_id: (
                {
                    "control": {
                        "document_id": "wrong_document",
                        "cache_hit": True,
                        "words": [],
                    },
                },
                {},
                [],
            )
        )

        with pytest.raises(HeldOutAccessError):

            extractor.collect_ocr(
                "synthetic_allowed"
            )

    def test_missing_control_source_rejected(
        self,
        extractor,
    ):

        extractor.engine = SimpleNamespace(
            collect_ocr=lambda document_id: (
                {},
                {},
                [],
            )
        )

        with pytest.raises(HeldOutAccessError):

            extractor.collect_ocr(
                "synthetic_allowed"
            )


class TestSyntheticBatchCoverage:

    @pytest.fixture
    def document_ids(self):

        return sorted(
            HeldOutGuard().test_ids
        )

    @pytest.fixture
    def predictions(self, document_ids):

        return [
            build_failed_prediction(
                document_id,
                "baseline",
                "Synthetic execution failure",
                0.1,
            )
            for document_id in document_ids
        ]

    def test_complete_batch_accepted(
        self,
        predictions,
        document_ids,
    ):

        verify_batch_coverage(
            predictions,
            document_ids,
            "baseline",
        )

        assert len(predictions) == 150

    def test_failed_documents_retained(
        self,
        predictions,
    ):

        assert len(predictions) == 150

        for prediction in predictions:

            assert prediction["status"] == "failed"

            assert prediction["fields"] == []

            assert prediction["errors"]

    def test_missing_document_rejected(
        self,
        predictions,
        document_ids,
    ):

        with pytest.raises(HeldOutAccessError):

            verify_batch_coverage(
                predictions[:-1],
                document_ids,
                "baseline",
            )

    def test_duplicate_document_rejected(
        self,
        predictions,
        document_ids,
    ):

        predictions[-1] = copy.deepcopy(
            predictions[0]
        )

        with pytest.raises(HeldOutAccessError):

            verify_batch_coverage(
                predictions,
                document_ids,
                "baseline",
            )

    def test_wrong_method_rejected(
        self,
        predictions,
        document_ids,
    ):

        predictions[0]["method"] = "improved"

        with pytest.raises(HeldOutAccessError):

            verify_batch_coverage(
                predictions,
                document_ids,
                "baseline",
            )

    def test_wrong_split_rejected(
        self,
        predictions,
        document_ids,
    ):

        predictions[0]["dataset_split"] = (
            "development"
        )

        with pytest.raises(HeldOutAccessError):

            verify_batch_coverage(
                predictions,
                document_ids,
                "baseline",
            )


class TestRunIdentifiers:

    @pytest.mark.parametrize(
        "run_id",
        [
            "held_out_v1",
            "test-run-01",
            "A123",
        ],
    )
    def test_valid_run_id(self, run_id):

        validate_run_id(run_id)

    @pytest.mark.parametrize(
        "run_id",
        [
            "",
            "../outside",
            "invalid/name",
            "invalid name",
            ".hidden",
            "a" * 81,
        ],
    )
    def test_invalid_run_id(self, run_id):

        with pytest.raises(
            (HeldOutAccessError, ValueError)
        ):

            validate_run_id(run_id)
