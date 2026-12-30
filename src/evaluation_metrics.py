
import math

from normalize_fields import comparison_text


METRIC_NAMES = (
    "text",
    "localization",
    "joint",
)

BBOX_KEYS = (
    "xmin",
    "ymin",
    "xmax",
    "ymax",
)


def bbox_coordinates(bbox):
    if not isinstance(bbox, dict):
        return None

    if not all(key in bbox for key in BBOX_KEYS):
        return None

    values = tuple(bbox[key] for key in BBOX_KEYS)

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in values
    ):
        return None

    xmin, ymin, xmax, ymax = values

    if xmin < 0 or ymin < 0:
        return None

    if xmax <= xmin or ymax <= ymin:
        return None

    return values


def bbox_iou(first, second):
    first_coordinates = bbox_coordinates(first)
    second_coordinates = bbox_coordinates(second)

    if first_coordinates is None or second_coordinates is None:
        return 0.0

    ax1, ay1, ax2, ay2 = first_coordinates
    bx1, by1, bx2, by2 = second_coordinates

    intersection_width = max(
        0,
        min(ax2, bx2) - max(ax1, bx1),
    )

    intersection_height = max(
        0,
        min(ay2, by2) - max(ay1, by1),
    )

    intersection = intersection_width * intersection_height

    first_area = (ax2 - ax1) * (ay2 - ay1)
    second_area = (bx2 - bx1) * (by2 - by1)

    union = first_area + second_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def text_matches(prediction, ground_truth):
    if prediction["field_name"] != ground_truth["field_name"]:
        return False

    field_name = prediction["field_name"]

    predicted_text = comparison_text(
        field_name,
        prediction["raw_text"],
    )

    expected_text = comparison_text(
        field_name,
        ground_truth["raw_text"],
    )

    return (
        predicted_text is not None
        and expected_text is not None
        and predicted_text == expected_text
    )


def localization_matches(
    prediction,
    ground_truth,
    threshold=0.5,
):
    if prediction["field_name"] != ground_truth["field_name"]:
        return False

    if prediction["page_number"] != ground_truth["page_number"]:
        return False

    if not ground_truth.get("bbox_valid", True):
        return False

    if not ground_truth.get("dimensions_match", True):
        return False

    if bbox_coordinates(prediction.get("bbox")) is None:
        return False

    if bbox_coordinates(ground_truth.get("bbox")) is None:
        return False

    return bbox_iou(
        prediction["bbox"],
        ground_truth["bbox"],
    ) >= threshold


def maximum_bipartite_matching(
    adjacency,
    ground_truth_count,
):
    matched_ground_truth = [-1] * ground_truth_count

    def augment(prediction_index, visited):
        for ground_truth_index in adjacency[prediction_index]:
            if not 0 <= ground_truth_index < ground_truth_count:
                raise ValueError("Invalid matching graph index")

            if ground_truth_index in visited:
                continue

            visited.add(ground_truth_index)

            previous_prediction = matched_ground_truth[
                ground_truth_index
            ]

            if previous_prediction == -1 or augment(
                previous_prediction,
                visited,
            ):
                matched_ground_truth[
                    ground_truth_index
                ] = prediction_index

                return True

        return False

    for prediction_index in range(len(adjacency)):
        augment(prediction_index, set())

    return sorted(
        (prediction_index, ground_truth_index)
        for ground_truth_index, prediction_index
        in enumerate(matched_ground_truth)
        if prediction_index != -1
    )


def calculate_metrics(tp, fp, fn):
    if any(
        type(value) is not int or value < 0
        for value in (tp, fp, fn)
    ):
        raise ValueError("Metric counts must be non-negative integers")

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "prediction_support": tp + fp,
        "ground_truth_support": tp + fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def match_occurrences(
    predictions,
    ground_truth,
    metric,
    threshold=0.5,
):
    if metric not in METRIC_NAMES:
        raise ValueError(f"Unsupported metric: {metric}")

    if not 0 < threshold <= 1:
        raise ValueError("Invalid IoU threshold")

    field_names = {
        item["field_name"]
        for item in predictions + ground_truth
    }

    if len(field_names) > 1:
        raise ValueError("Matching requires a single field group")

    document_ids = {
        item["document_id"]
        for item in predictions + ground_truth
        if "document_id" in item
    }

    if len(document_ids) > 1:
        raise ValueError("Cross-document matching is prohibited")

    adjacency = []

    for prediction in predictions:
        valid_matches = []

        for gt_index, expected in enumerate(ground_truth):
            text_ok = text_matches(prediction, expected)

            localization_ok = localization_matches(
                prediction,
                expected,
                threshold,
            )

            if metric == "text":
                valid = text_ok
            elif metric == "localization":
                valid = localization_ok
            else:
                valid = text_ok and localization_ok

            if valid:
                valid_matches.append(gt_index)

        adjacency.append(valid_matches)

    pairs = maximum_bipartite_matching(
        adjacency,
        len(ground_truth),
    )

    matched_predictions = {
        prediction_index
        for prediction_index, _ in pairs
    }

    matched_ground_truth = {
        gt_index
        for _, gt_index in pairs
    }

    matches = []

    for prediction_index, gt_index in pairs:
        prediction = predictions[prediction_index]
        expected = ground_truth[gt_index]

        matches.append({
            "prediction_index": prediction_index,
            "ground_truth_index": gt_index,
            "text_match": text_matches(
                prediction,
                expected,
            ),
            "iou": bbox_iou(
                prediction.get("bbox"),
                expected.get("bbox"),
            ) if (
                expected.get("bbox_valid", True)
                and expected.get("dimensions_match", True)
                and prediction["page_number"]
                == expected["page_number"]
            ) else None,
        })

    tp = len(pairs)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    return {
        "excluded": False,
        "metrics": calculate_metrics(tp, fp, fn),
        "matches": matches,
        "unmatched_prediction_indices": [
            index
            for index in range(len(predictions))
            if index not in matched_predictions
        ],
        "unmatched_ground_truth_indices": [
            index
            for index in range(len(ground_truth))
            if index not in matched_ground_truth
        ],
    }


def evaluate_field_group(
    predictions,
    ground_truth,
    exclusion_reasons=None,
    threshold=0.5,
):
    reasons = sorted(set(exclusion_reasons or []))

    if any(
        not item.get("bbox_valid", True)
        for item in ground_truth
    ):
        reasons = sorted(set(
            reasons + ["invalid_ground_truth_bbox"]
        ))

    if any(
        not item.get("dimensions_match", True)
        for item in ground_truth
    ):
        reasons = sorted(set(
            reasons + ["unresolved_coordinate_mismatch"]
        ))

    result = {}

    for metric in METRIC_NAMES:
        if metric != "text" and reasons:
            result[metric] = {
                "excluded": True,
                "exclusion_reasons": reasons,
                "excluded_ground_truth_count": len(
                    ground_truth
                ),
                "excluded_prediction_count": len(
                    predictions
                ),
                "metrics": None,
                "matches": [],
            }
        else:
            result[metric] = match_occurrences(
                predictions,
                ground_truth,
                metric,
                threshold,
            )

    return result


def aggregate_field_results(field_results):
    return calculate_metrics(
        sum(item["tp"] for item in field_results),
        sum(item["fp"] for item in field_results),
        sum(item["fn"] for item in field_results),
    )


def calculate_macro_average(per_field_metrics):
    values = list(per_field_metrics.values())

    if not values:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fields_included": 0,
        }

    return {
        metric: sum(
            item[metric] for item in values
        ) / len(values)
        for metric in ("precision", "recall", "f1")
    } | {
        "fields_included": len(values),
    }
