
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import imagehash
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "images"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

SOURCE_IDS_PATH = ARTIFACT_DIR / "source_ids.txt"
METADATA_PATH = ARTIFACT_DIR / "image_metadata.json"
SPLIT_PATH = ARTIFACT_DIR / "dataset_split.json"
CANDIDATE_PATH = ARTIFACT_DIR / "duplicate_candidates.json"
REVIEW_PATH = ARTIFACT_DIR / "duplicate_review.json"

EXPECTED_DOCUMENTS = 350
DEV_SIZE = 200
TEST_SIZE = 150

SEED = 42
HASH_THRESHOLD = 5
HASH_SIZE = 8
SPLIT_ATTEMPTS = 100


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def calculate_checksum(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_documents():
    source_ids = [
        line.strip()
        for line in SOURCE_IDS_PATH.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    expected_ids = set(source_ids)

    if (
        len(source_ids) != EXPECTED_DOCUMENTS
        or len(expected_ids) != EXPECTED_DOCUMENTS
    ):
        raise RuntimeError("Invalid official document IDs.")

    metadata = load_json(METADATA_PATH)

    metadata_ids = [
        item["document_id"]
        for item in metadata
    ]

    if (
        len(metadata_ids) != EXPECTED_DOCUMENTS
        or set(metadata_ids) != expected_ids
    ):
        raise RuntimeError(
            "Image metadata does not match official document IDs."
        )

    actual_ids = {
        folder.name
        for folder in IMAGE_DIR.iterdir()
        if folder.is_dir()
    }

    if actual_ids != expected_ids:
        raise RuntimeError(
            f"Missing folders: {sorted(expected_ids - actual_ids)}\n"
            f"Unexpected folders: {sorted(actual_ids - expected_ids)}"
        )

    documents = {}

    for item in sorted(
        metadata,
        key=lambda value: value["document_id"]
    ):
        doc_id = item["document_id"]

        pages = sorted(
            (IMAGE_DIR / doc_id).glob("page_*.png")
        )

        expected_page_count = item["page_count"]

        expected_names = [
            f"page_{number:03d}.png"
            for number in range(
                1, expected_page_count + 1
            )
        ]

        if (
            len(pages) != expected_page_count
            or [page.name for page in pages] != expected_names
        ):
            raise RuntimeError(
                f"Invalid page images for {doc_id}"
            )

        documents[doc_id] = {
            "pages": pages,
            "page_count": expected_page_count,
            "sha256": item["sha256"]
        }

    return documents


def calculate_hashes(documents):
    hashes = {}

    for doc_id, document in tqdm(
        documents.items(),
        desc="Calculating perceptual hashes",
        unit="document"
    ):
        page_hashes = []

        for page in document["pages"]:
            with Image.open(page) as image:

                page_hashes.append(
                    imagehash.phash(
                        image.convert("L"),
                        hash_size=HASH_SIZE
                    )
                )

        hashes[doc_id] = page_hashes

    return hashes


def find_exact_groups(documents):
    hash_groups = defaultdict(list)

    for doc_id, document in documents.items():
        hash_groups[
            document["sha256"]
        ].append(doc_id)

    return sorted(
        [
            sorted(group)
            for group in hash_groups.values()
            if len(group) > 1
        ],
        key=lambda group: group[0]
    )


def find_candidate_pairs(hashes, documents):
    candidates = []

    document_pairs = list(
        combinations(sorted(hashes), 2)
    )

    for first, second in tqdm(
        document_pairs,
        desc="Comparing documents",
        unit="pair"
    ):
        if (
            documents[first]["sha256"]
            == documents[second]["sha256"]
        ):
            continue

        first_pages = hashes[first]
        second_pages = hashes[second]

        first_page_distance = (
            first_pages[0] - second_pages[0]
        )

        comparisons = [
            (
                first_hash - second_hash,
                first_index,
                second_index
            )
            for first_index, first_hash in enumerate(
                first_pages, start=1
            )
            for second_index, second_hash in enumerate(
                second_pages, start=1
            )
        ]

        minimum_distance, first_page, second_page = min(
            comparisons
        )

        average_distance = None
        maximum_distance = None

        if len(first_pages) == len(second_pages):

            aligned_distances = [
                first_hash - second_hash
                for first_hash, second_hash in zip(
                    first_pages, second_pages
                )
            ]

            average_distance = round(
                sum(aligned_distances)
                / len(aligned_distances),
                2
            )

            maximum_distance = max(aligned_distances)

        if minimum_distance <= HASH_THRESHOLD:

            candidates.append({
                "pair_id": f"{first}__{second}",
                "document_1": first,
                "document_2": second,
                "page_count_1": len(first_pages),
                "page_count_2": len(second_pages),
                "first_page_distance": first_page_distance,
                "minimum_page_distance": minimum_distance,
                "average_aligned_distance": average_distance,
                "maximum_aligned_distance": maximum_distance,
                "closest_page_1": first_page,
                "closest_page_2": second_page,
                "image_1": documents[first]["pages"][
                    first_page - 1
                ].relative_to(ROOT).as_posix(),
                "image_2": documents[second]["pages"][
                    second_page - 1
                ].relative_to(ROOT).as_posix()
            })

    return sorted(
        candidates,
        key=lambda item: (
            item["minimum_page_distance"],
            item["pair_id"]
        )
    )


def scan_documents():
    if SPLIT_PATH.exists():
        raise RuntimeError(
            "Dataset split is already frozen."
        )

    if REVIEW_PATH.exists():
        raise RuntimeError(
            "A duplicate review file already exists. "
            "Refusing to overwrite it."
        )

    documents = load_documents()

    hashes = calculate_hashes(documents)

    exact_groups = find_exact_groups(documents)

    candidate_pairs = find_candidate_pairs(
        hashes, documents
    )

    save_json(
        ARTIFACT_DIR / "perceptual_hashes.json",
        {
            doc_id: [
                str(value)
                for value in page_hashes
            ]
            for doc_id, page_hashes in hashes.items()
        }
    )

    save_json(
        CANDIDATE_PATH,
        {
            "method": "all_page_perceptual_hash_comparison",
            "hash_size": HASH_SIZE,
            "hash_threshold": HASH_THRESHOLD,
            "metadata_sha256": calculate_checksum(
                METADATA_PATH
            ),
            "exact_duplicate_groups": exact_groups,
            "candidate_pair_count": len(candidate_pairs),
            "candidate_pairs": candidate_pairs
        }
    )

    save_json(
        REVIEW_PATH,
        {
            pair["pair_id"]: None
            for pair in candidate_pairs
        }
    )

    print("\nDUPLICATE SCAN SUMMARY")
    print("Documents:", len(documents))

    print(
        "Total pages:",
        sum(
            document["page_count"]
            for document in documents.values()
        )
    )

    print("Exact duplicate groups:", len(exact_groups))
    print("Candidate pairs:", len(candidate_pairs))
    print("\nReports generated:")
    print("artifacts/perceptual_hashes.json")
    print("artifacts/duplicate_candidates.json")
    print("artifacts/duplicate_review.json")


def build_groups(documents, candidate_report, reviews):
    parent = {
        doc_id: doc_id
        for doc_id in documents
    }

    def find(doc_id):
        while parent[doc_id] != doc_id:
            parent[doc_id] = parent[parent[doc_id]]
            doc_id = parent[doc_id]

        return doc_id

    def union(first, second):
        root_first = find(first)
        root_second = find(second)

        if root_first != root_second:
            parent[root_second] = root_first

    for group in find_exact_groups(documents):

        for doc_id in group[1:]:
            union(group[0], doc_id)

    candidate_pairs = candidate_report["candidate_pairs"]

    expected_review_ids = {
        pair["pair_id"]
        for pair in candidate_pairs
    }

    if set(reviews) != expected_review_ids:
        raise RuntimeError(
            "Review entries do not match candidate pairs."
        )

    unresolved = [
        pair_id
        for pair_id, decision in reviews.items()
        if decision not in {"duplicate", "different"}
    ]

    if unresolved:
        raise RuntimeError(
            f"{len(unresolved)} candidate pairs "
            "still need review."
        )

    for pair in candidate_pairs:

        if reviews[pair["pair_id"]] == "duplicate":
            union(
                pair["document_1"],
                pair["document_2"]
            )

    for pair in candidate_pairs:

        if (
            reviews[pair["pair_id"]] == "different"
            and find(pair["document_1"])
            == find(pair["document_2"])
        ):
            raise RuntimeError(
                f"Conflicting group decisions: {pair['pair_id']}"
            )

    groups = defaultdict(list)

    for doc_id in sorted(documents):
        groups[find(doc_id)].append(doc_id)

    return sorted(
        groups.values(),
        key=lambda group: group[0]
    )


def create_candidate_split(groups, rng):
    shuffled_groups = [
        list(group)
        for group in groups
    ]

    rng.shuffle(shuffled_groups)

    reachable = {0: []}

    for index, group in enumerate(shuffled_groups):

        for total, selected in list(reachable.items()):

            new_total = total + len(group)

            if new_total > DEV_SIZE:
                continue

            if new_total not in reachable:
                reachable[new_total] = selected + [index]

        if DEV_SIZE in reachable:
            break

    if DEV_SIZE not in reachable:
        return None

    selected_indices = set(
        reachable[DEV_SIZE]
    )

    development = []
    test = []

    for index, group in enumerate(shuffled_groups):

        if index in selected_indices:
            development.extend(group)

        else:
            test.extend(group)

    return sorted(development), sorted(test)


def get_statistics(document_ids, documents):
    page_counts = [
        documents[doc_id]["page_count"]
        for doc_id in document_ids
    ]

    return {
        "documents": len(document_ids),
        "total_pages": sum(page_counts),
        "single_page_documents": sum(
            count == 1
            for count in page_counts
        ),
        "multi_page_documents": sum(
            count > 1
            for count in page_counts
        ),
        "page_count_distribution": dict(
            sorted(Counter(page_counts).items())
        )
    }


def calculate_balance_score(
    development, documents
):
    dataset_stats = get_statistics(
        list(documents), documents
    )

    dev_stats = get_statistics(
        development, documents
    )

    target_ratio = DEV_SIZE / EXPECTED_DOCUMENTS

    page_error = abs(
        dev_stats["total_pages"]
        / dataset_stats["total_pages"]
        - target_ratio
    )

    distribution_error = sum(
        abs(
            dev_stats["page_count_distribution"].get(
                page_count, 0
            )
            - total_count * target_ratio
        )
        for page_count, total_count
        in dataset_stats["page_count_distribution"].items()
    ) / EXPECTED_DOCUMENTS

    return page_error + distribution_error


def create_balanced_split(groups, documents):
    rng = random.Random(SEED)

    best_split = None
    best_score = float("inf")

    for _ in tqdm(
        range(SPLIT_ATTEMPTS),
        desc="Finding balanced split",
        unit="attempt"
    ):
        candidate = create_candidate_split(
            groups, rng
        )

        if candidate is None:
            continue

        development, test = candidate

        score = calculate_balance_score(
            development, documents
        )

        if score < best_score:
            best_score = score
            best_split = (development, test)

    if best_split is None:
        raise RuntimeError(
            "Unable to create an exact group-aware "
            "200/150 split."
        )

    return (
        best_split[0],
        best_split[1],
        round(best_score, 6)
    )


def validate_split(
    development, test, documents, groups
):
    dev_set = set(development)
    test_set = set(test)

    if (
        len(development) != DEV_SIZE
        or len(dev_set) != DEV_SIZE
    ):
        raise RuntimeError(
            "Invalid development document count."
        )

    if (
        len(test) != TEST_SIZE
        or len(test_set) != TEST_SIZE
    ):
        raise RuntimeError(
            "Invalid test document count."
        )

    if dev_set & test_set:
        raise RuntimeError(
            "Development and test sets overlap."
        )

    if dev_set | test_set != set(documents):
        raise RuntimeError(
            "Documents are missing or unexpectedly included."
        )

    for group in groups:
        group_set = set(group)

        if (
            group_set & dev_set
            and group_set & test_set
        ):
            raise RuntimeError(
                f"Duplicate group crosses split: {group}"
            )


def freeze_split():
    if SPLIT_PATH.exists():
        raise RuntimeError(
            "Dataset split already exists. "
            "Refusing to overwrite the frozen split."
        )

    documents = load_documents()

    candidate_report = load_json(CANDIDATE_PATH)
    reviews = load_json(REVIEW_PATH)

    if (
        candidate_report["metadata_sha256"]
        != calculate_checksum(METADATA_PATH)
    ):
        raise RuntimeError(
            "Image metadata changed after duplicate scanning."
        )

    groups = build_groups(
        documents, candidate_report, reviews
    )

    development, test, balance_score = (
        create_balanced_split(groups, documents)
    )

    validate_split(
        development, test, documents, groups
    )

    duplicate_groups = [
        group
        for group in groups
        if len(group) > 1
    ]

    exact_groups = find_exact_groups(documents)

    dataset_stats = get_statistics(
        list(documents), documents
    )

    development_stats = get_statistics(
        development, documents
    )

    test_stats = get_statistics(
        test, documents
    )

    save_json(
        ARTIFACT_DIR / "document_groups.json",
        {
            "total_groups": len(groups),
            "exact_duplicate_groups": exact_groups,
            "combined_duplicate_groups": duplicate_groups,
            "groups": groups
        }
    )

    manifest = {
        "method": "balanced_group_aware_subset_sum",
        "seed": SEED,
        "split_attempts": SPLIT_ATTEMPTS,
        "total_documents": len(documents),
        "development_count": len(development),
        "test_count": len(test),
        "balance_score": balance_score,
        "development": development,
        "test": test
    }

    manifest_text = json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False
    )

    manifest_bytes = manifest_text.encode("utf-8")

    split_checksum = hashlib.sha256(
        manifest_bytes
    ).hexdigest()

    save_json(
        REPORT_DIR / "split_validation.json",
        {
            "dataset": dataset_stats,
            "development": development_stats,
            "test": test_stats,
            "total_groups": len(groups),
            "exact_duplicate_groups": len(exact_groups),
            "combined_duplicate_groups": len(
                duplicate_groups
            ),
            "candidate_pairs_reviewed": len(reviews),
            "confirmed_near_duplicate_pairs": sum(
                decision == "duplicate"
                for decision in reviews.values()
            ),
            "overlap_count": 0,
            "unassigned_count": 0,
            "cross_split_duplicate_groups": 0,
            "random_seed": SEED,
            "hash_threshold": HASH_THRESHOLD,
            "balance_score": balance_score,
            "annotation_values_inspected": False,
            "vendor_coverage_verified": False,
            "scan_quality_coverage_verified": False,
            "split_sha256": split_checksum,
            "validation_passed": True
        }
    )

    with SPLIT_PATH.open("xb") as file:
        file.write(manifest_bytes)

    print("\nDATASET SPLIT SUMMARY")
    print("Total documents:", len(documents))
    print("Total pages:", dataset_stats["total_pages"])
    print("Development documents:", len(development))
    print("Test documents:", len(test))
    print("Development pages:", development_stats["total_pages"])
    print("Test pages:", test_stats["total_pages"])

    print(
        "Development single-page documents:",
        development_stats["single_page_documents"]
    )

    print(
        "Development multi-page documents:",
        development_stats["multi_page_documents"]
    )

    print(
        "Test single-page documents:",
        test_stats["single_page_documents"]
    )

    print(
        "Test multi-page documents:",
        test_stats["multi_page_documents"]
    )

    print("Exact duplicate groups:", len(exact_groups))
    print("Combined duplicate groups:", len(duplicate_groups))
    print("Development/test overlap: 0")
    print("Cross-split duplicate groups: 0")
    print("Unassigned documents: 0")
    print("Balance score:", balance_score)
    print("Split SHA-256:", split_checksum)
    print("\nDataset split frozen successfully.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["scan", "freeze"]
    )

    args = parser.parse_args()

    if args.mode == "scan":
        scan_documents()

    else:
        freeze_split()


if __name__ == "__main__":
    main()
