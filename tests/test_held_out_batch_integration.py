
"""Synthetic integration tests for the complete held-out batch runner."""

from __future__ import annotations

import json
import sys

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

import run_held_out as runner

from held_out_guard import HeldOutAccessError


DOCUMENT_IDS = [
    f"synthetic_invoice_{index:03d}"
    for index in range(150)
]

RUN_ID = "synthetic_batch_v1"


def read_json(path):
    """Read a generated synthetic artifact."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def make_prediction(document_id, method):
    """Construct a deterministic synthetic prediction."""

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "test",
        "method": method,
        "status": "success",
        "processing_time_seconds": 0.01,
        "pages_processed": [1],
        "fields": [
            {
                "field_name": "invoice_number",
                "raw_text": "INV-001",
                "normalized_text": "INV-001",
                "page_number": 1,
                "bbox": {
                    "xmin": 10,
                    "ymin": 20,
                    "xmax": 100,
                    "ymax": 40,
                },
                "confidence": 0.95,
            }
        ],
        "errors": [],
    }


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Isolate all batch execution from the real dataset."""

    output_root = (
        tmp_path
        / "artifacts"
        / "predictions"
        / "held_out"
    )

    freeze_path = (
        tmp_path
        / "artifacts"
        / "freezes"
        / "synthetic_freeze.json"
    )

    freeze_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create real temporary cache files so the
    # runner performs actual fingerprint checks.
    cache_root = (
        tmp_path
        / "artifacts"
        / "ocr_cache"
        / "development"
    )

    cache_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index in range(200):

        path = cache_root / f"cache_{index:03d}.json"

        path.write_text(
            json.dumps({
                "synthetic": True,
                "index": index,
            }),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        runner,
        "ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        runner,
        "OUTPUT_ROOT",
        output_root,
    )

    monkeypatch.setattr(
        runner,
        "FINAL_FREEZE_PATH",
        freeze_path,
    )

    original_cache = runner.cache_snapshot()

    assert len(original_cache) == 200

    freeze = {
        "synthetic_fixture": True,
        "baseline_cache_hashes": original_cache,
    }

    freeze_path.write_text(
        json.dumps(freeze),
        encoding="utf-8",
    )

    guard = Mock()

    guard.test_ids = frozenset(
        DOCUMENT_IDS
    )

    guard.authorize_complete_test_batch.return_value = (
        freeze
    )

    guard.verify_final_freeze.return_value = (
        freeze
    )

    guard_factory = Mock(
        return_value=guard
    )

    monkeypatch.setattr(
        runner,
        "HeldOutGuard",
        guard_factory,
    )

    events = []

    def recognize(
        document_id,
        page_number=1,
        source="control",
    ):

        assert document_id in DOCUMENT_IDS
        assert page_number == 1
        assert source == "control"

        events.append(
            ("baseline_ocr", document_id)
        )

        return {
            "document_id": document_id,
            "dataset_split": "test",
            "status": "completed",
            "words": [],
            "cache_status": "miss",
            "elapsed_seconds": 0.01,
        }

    ocr_engine = Mock()

    ocr_engine.recognize.side_effect = (
        recognize
    )

    ocr_factory = Mock(
        return_value=ocr_engine
    )

    monkeypatch.setattr(
        runner,
        "HeldOutOCREngine",
        ocr_factory,
    )

    def baseline_predict(ocr_result):

        document_id = ocr_result["document_id"]

        events.append(
            ("baseline_prediction", document_id)
        )

        return make_prediction(
            document_id,
            "baseline",
        )

    baseline = Mock()

    baseline.predict.side_effect = (
        baseline_predict
    )

    monkeypatch.setattr(
        runner,
        "HeldOutBaselineExtractor",
        Mock(return_value=baseline),
    )

    enhanced = Mock()

    enhanced_factory = Mock(
        return_value=enhanced
    )

    monkeypatch.setattr(
        runner,
        "HeldOutEnhancedOCR",
        enhanced_factory,
    )

    def improved_predict(document_id):

        assert document_id in DOCUMENT_IDS

        events.append(
            ("improved_prediction", document_id)
        )

        prediction = make_prediction(
            document_id,
            "improved",
        )

        diagnostics = {
            "document_id": document_id,
            "dataset_split": "test",
            "method": "improved",
            "status": "success",
            "ground_truth_used": False,
        }

        return prediction, diagnostics

    improved = Mock()

    improved.predict.side_effect = (
        improved_predict
    )

    improved_factory = Mock(
        return_value=improved
    )

    monkeypatch.setattr(
        runner,
        "HeldOutImprovedExtractor",
        improved_factory,
    )

    # Mock dataset-aware validation because the
    # identifiers are intentionally synthetic.
    # Real schema validation is tested separately.
    validator = Mock()

    def validate_record(prediction):

        assert prediction["document_id"] in DOCUMENT_IDS

        assert prediction["dataset_split"] == "test"

        assert prediction["method"] in {
            "baseline",
            "improved",
        }

        assert prediction["status"] in {
            "success",
            "partial",
            "failed",
        }

        if prediction["status"] == "failed":

            assert prediction["fields"] == []
            assert prediction["errors"]

    validator.validate_or_raise.side_effect = (
        validate_record
    )

    def validate_batch(
        predictions,
        expected_split,
        expected_method,
        require_complete,
    ):

        assert expected_split == "test"
        assert require_complete is True

        runner.verify_batch_coverage(
            predictions,
            DOCUMENT_IDS,
            expected_method,
        )

        return []

    validator.validate_batch.side_effect = (
        validate_batch
    )

    validator_factory = Mock(
        return_value=validator
    )

    monkeypatch.setattr(
        runner,
        "PredictionValidator",
        validator_factory,
    )

    # Disable progress bars during automated tests.
    monkeypatch.setattr(
        runner,
        "tqdm",
        lambda iterable, **kwargs: iterable,
    )

    return SimpleNamespace(
        root=tmp_path,
        output_root=output_root,
        freeze_path=freeze_path,
        freeze=freeze,
        cache_root=cache_root,
        original_cache=original_cache,
        guard=guard,
        guard_factory=guard_factory,
        ocr_engine=ocr_engine,
        ocr_factory=ocr_factory,
        baseline=baseline,
        enhanced=enhanced,
        enhanced_factory=enhanced_factory,
        improved=improved,
        improved_factory=improved_factory,
        validator=validator,
        validator_factory=validator_factory,
        events=events,
        recognize=recognize,
        baseline_predict=baseline_predict,
        improved_predict=improved_predict,
    )


def assert_no_published_run(environment):
    """Ensure an aborted batch leaves no output."""

    assert not (
        environment.output_root / RUN_ID
    ).exists()

    if environment.output_root.exists():

        assert list(
            environment.output_root.iterdir()
        ) == []


class TestCompleteBatchIntegration:

    def test_complete_batch_publication(
        self,
        environment,
    ):

        manifest = runner.run_held_out(RUN_ID)

        output = (
            environment.output_root / RUN_ID
        )

        assert output.is_dir()

        assert manifest["document_count"] == 150

        assert manifest[
            "prediction_record_count"
        ] == 300

        assert manifest["methods"] == [
            "baseline",
            "improved",
        ]

        assert manifest[
            "complete_coverage_verified"
        ] is True

        assert manifest[
            "batch_validation_passed"
        ] is True

        assert manifest[
            "predictions_finalized"
        ] is True

        assert manifest[
            "ground_truth_used"
        ] is False

        assert manifest[
            "test_annotations_accessed"
        ] is False

        assert manifest[
            "development_cache_unchanged"
        ] is True

        assert manifest[
            "frozen_inputs_unchanged"
        ] is True

        assert manifest[
            "development_cache_count"
        ] == 200

        for method in (
            "baseline",
            "improved",
        ):

            predictions = read_json(
                output / method / "predictions.json"
            )

            assert len(predictions) == 150

            assert {
                item["document_id"]
                for item in predictions
            } == set(DOCUMENT_IDS)

            assert all(
                item["method"] == method
                for item in predictions
            )

            summary = read_json(
                output / method / "summary.json"
            )

            assert summary["document_count"] == 150

            assert summary["total_fields"] == 150

            assert summary["status_counts"] == {
                "success": 150,
                "partial": 0,
                "failed": 0,
            }

            diagnostics = list(
                (
                    output
                    / method
                    / "diagnostics"
                ).glob("*.json")
            )

            assert len(diagnostics) == 150

            assert {
                path.stem for path in diagnostics
            } == set(DOCUMENT_IDS)

            assert manifest[
                f"{method}_prediction_sha256"
            ] == runner.sha256_file(
                output / method / "predictions.json"
            )

        saved_manifest = read_json(
            output / "inference_manifest.json"
        )

        assert saved_manifest == manifest

        assert manifest[
            "final_freeze_sha256"
        ] == runner.sha256_file(
            environment.freeze_path
        )

        assert len(
            list(output.rglob("*.json"))
        ) == 305

        assert list(
            environment.output_root.iterdir()
        ) == [output]

        assert runner.cache_snapshot() == (
            environment.original_cache
        )

        environment.guard.authorize_complete_test_batch \
            .assert_called_once_with(
                sorted(DOCUMENT_IDS)
            )

        assert (
            environment.guard.verify_final_freeze
            .call_count == 2
        )

        assert (
            environment.ocr_engine.recognize
            .call_count == 150
        )

        assert (
            environment.baseline.predict
            .call_count == 150
        )

        assert (
            environment.improved.predict
            .call_count == 150
        )

        assert (
            environment.validator.validate_or_raise
            .call_count == 300
        )

        assert (
            environment.validator.validate_batch
            .call_count == 2
        )

        environment.enhanced_factory.assert_called_once_with(
            engine=environment.ocr_engine
        )

        environment.improved_factory.assert_called_once_with(
            engine=environment.enhanced
        )

    def test_baseline_completes_before_improved(
        self,
        environment,
    ):

        runner.run_held_out(RUN_ID)

        expected = []

        for document_id in sorted(DOCUMENT_IDS):

            expected.extend([
                ("baseline_ocr", document_id),
                ("baseline_prediction", document_id),
            ])

        expected.extend([
            ("improved_prediction", document_id)
            for document_id in sorted(DOCUMENT_IDS)
        ])

        assert environment.events == expected

    def test_execution_failures_are_retained(
        self,
        environment,
    ):

        baseline_failure_id = DOCUMENT_IDS[0]

        improved_failure_id = DOCUMENT_IDS[1]

        def baseline_with_failure(ocr_result):

            if (
                ocr_result["document_id"]
                == baseline_failure_id
            ):

                raise RuntimeError(
                    "Synthetic baseline failure"
                )

            return environment.baseline_predict(
                ocr_result
            )

        def improved_with_failure(document_id):

            if document_id == improved_failure_id:

                raise RuntimeError(
                    "Synthetic improved failure"
                )

            return environment.improved_predict(
                document_id
            )

        environment.baseline.predict.side_effect = (
            baseline_with_failure
        )

        environment.improved.predict.side_effect = (
            improved_with_failure
        )

        manifest = runner.run_held_out(RUN_ID)

        output = (
            environment.output_root / RUN_ID
        )

        assert manifest[
            "prediction_record_count"
        ] == 300

        for method, failure_id in (
            ("baseline", baseline_failure_id),
            ("improved", improved_failure_id),
        ):

            predictions = read_json(
                output / method / "predictions.json"
            )

            failed = [
                item for item in predictions
                if item["status"] == "failed"
            ]

            assert len(predictions) == 150

            assert len(failed) == 1

            assert failed[0]["document_id"] == failure_id

            assert failed[0]["fields"] == []

            assert failed[0]["errors"]

            summary = manifest[
                f"{method}_summary"
            ]

            assert summary["status_counts"] == {
                "success": 149,
                "partial": 0,
                "failed": 1,
            }

            assert summary["total_fields"] == 149

            diagnostics = read_json(
                output
                / method
                / "diagnostics"
                / f"{failure_id}.json"
            )

            assert diagnostics["status"] == "failed"

    def test_existing_run_cannot_be_overwritten(
        self,
        environment,
    ):

        runner.run_held_out(RUN_ID)

        output = (
            environment.output_root / RUN_ID
        )

        before = {
            path.relative_to(output).as_posix():
                runner.sha256_file(path)
            for path in output.rglob("*.json")
        }

        with pytest.raises(
            HeldOutAccessError,
            match="Output already exists",
        ):

            runner.run_held_out(RUN_ID)

        after = {
            path.relative_to(output).as_posix():
                runner.sha256_file(path)
            for path in output.rglob("*.json")
        }

        assert before == after

        assert environment.ocr_factory.call_count == 1


class TestAuthorizationAndRollback:

    def test_authorization_precedes_ocr_initialization(
        self,
        environment,
    ):

        environment.guard \
            .authorize_complete_test_batch \
            .side_effect = HeldOutAccessError(
                "Synthetic authorization failure"
            )

        with pytest.raises(
            HeldOutAccessError,
            match="Synthetic authorization failure",
        ):

            runner.run_held_out(RUN_ID)

        environment.ocr_factory.assert_not_called()

        environment.validator_factory.assert_not_called()

        assert not environment.output_root.exists()

    def test_invalid_run_id_precedes_authorization(
        self,
        environment,
    ):

        with pytest.raises(HeldOutAccessError):

            runner.run_held_out("../invalid")

        environment.guard_factory.assert_not_called()

        environment.ocr_factory.assert_not_called()

        assert not environment.output_root.exists()

    @pytest.mark.parametrize(
        "phase",
        ["baseline", "improved"],
    )
    def test_integrity_failure_aborts_entire_run(
        self,
        environment,
        phase,
    ):

        error = HeldOutAccessError(
            "Synthetic integrity violation"
        )

        if phase == "baseline":

            environment.ocr_engine.recognize.side_effect = (
                error
            )

        else:

            environment.improved.predict.side_effect = (
                error
            )

        with pytest.raises(
            HeldOutAccessError,
            match="Synthetic integrity violation",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

        assert runner.cache_snapshot() == (
            environment.original_cache
        )

    def test_modified_cache_before_execution_rejected(
        self,
        environment,
    ):

        cache_file = (
            environment.cache_root / "cache_000.json"
        )

        cache_file.write_text(
            '{"modified": true}',
            encoding="utf-8",
        )

        with pytest.raises(
            HeldOutAccessError,
            match="Development cache differs",
        ):

            runner.run_held_out(RUN_ID)

        environment.ocr_factory.assert_not_called()

        assert not environment.output_root.exists()

    def test_modified_cache_during_execution_rejected(
        self,
        environment,
    ):

        def modify_cache(document_id):

            if document_id == DOCUMENT_IDS[0]:

                path = (
                    environment.cache_root
                    / "cache_000.json"
                )

                path.write_text(
                    '{"modified": true}',
                    encoding="utf-8",
                )

            return environment.improved_predict(
                document_id
            )

        environment.improved.predict.side_effect = (
            modify_cache
        )

        with pytest.raises(
            HeldOutAccessError,
            match="Development OCR cache was modified",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_modified_freeze_during_execution_rejected(
        self,
        environment,
    ):

        def modify_freeze(document_id):

            if document_id == DOCUMENT_IDS[0]:

                environment.freeze_path.write_text(
                    '{"modified": true}',
                    encoding="utf-8",
                )

            return environment.improved_predict(
                document_id
            )

        environment.improved.predict.side_effect = (
            modify_freeze
        )

        with pytest.raises(
            HeldOutAccessError,
            match="Final freeze changed",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_final_authorization_failure_rolls_back(
        self,
        environment,
    ):

        environment.guard.verify_final_freeze.side_effect = [
            environment.freeze,
            HeldOutAccessError(
                "Synthetic final integrity failure"
            ),
        ]

        with pytest.raises(
            HeldOutAccessError,
            match="Synthetic final integrity failure",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_batch_validation_failure_rolls_back(
        self,
        environment,
    ):

        environment.validator.validate_batch.side_effect = None

        environment.validator.validate_batch.return_value = [
            "Synthetic batch validation error"
        ]

        with pytest.raises(
            HeldOutAccessError,
            match="batch validation failed",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_record_validation_failure_rolls_back(
        self,
        environment,
    ):

        environment.validator.validate_or_raise.side_effect = (
            ValueError(
                "Synthetic invalid prediction"
            )
        )

        with pytest.raises(
            ValueError,
            match="Synthetic invalid prediction",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_artifact_write_failure_rolls_back(
        self,
        environment,
        monkeypatch,
    ):

        original_save = runner.save_json

        def failing_save(path, payload):

            if path.name == "inference_manifest.json":

                raise OSError(
                    "Synthetic output write failure"
                )

            return original_save(
                path,
                payload,
            )

        monkeypatch.setattr(
            runner,
            "save_json",
            failing_save,
        )

        with pytest.raises(
            OSError,
            match="Synthetic output write failure",
        ):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)

    def test_interrupted_run_rolls_back(
        self,
        environment,
    ):

        environment.improved.predict.side_effect = (
            KeyboardInterrupt()
        )

        with pytest.raises(KeyboardInterrupt):

            runner.run_held_out(RUN_ID)

        assert_no_published_run(environment)
