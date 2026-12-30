
"""Package selected submission artifacts without modifying their bytes."""

from pathlib import Path
import argparse
import hashlib
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]

MAX_FILE_SIZE = 50 * 1024 * 1024

# Aggregate reports and integrity artifacts.
PUBLIC_PATHS = [
    "artifacts/freezes/development_candidate_v1.json",
    "artifacts/freezes/final_pipeline_v1.json",
    "artifacts/page_coverage_extension/extension_freeze_v1.json",
    "reports/final_freeze",
    "reports/comparison",
    "reports/ablation",
    "reports/visualizations/final_results_v1",
    "reports/page_coverage_extension",
]

# These artifacts may contain extracted invoice information.
# Include only after reviewing redistribution permissions
# and the contents for sensitive information.
REVIEW_REQUIRED_PATHS = [
    "artifacts/predictions",
    "artifacts/enhanced_ocr",
    "artifacts/ocr_cache",
    "artifacts/page_coverage_extension/development",
    "artifacts/page_coverage_extension/test",
    "artifacts/label_studio/imports",
    "artifacts/label_studio/exports",
    "artifacts/label_studio/reviewed",
    "reports/evaluation",
    "reports/failure_analysis",
    "reports/human_review",
]

ALLOWED_SUFFIXES = {
    ".json",
    ".jsonl",
    ".csv",
    ".md",
    ".txt",
    ".png",
}

BLOCKED_SUFFIXES = {
    ".sqlite",
    ".sqlite3",
    ".db",
    ".pdf",
    ".zip",
    ".pem",
    ".key",
    ".env",
}

BLOCKED_PARTS = {
    ".venv",
    "__pycache__",
    "server",
    "images",
    "media",
    "uploads",
    "data",
}

ATTRIBUTE_HEADER = (
    "# Final submission: preserve generated artifact bytes"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Git command failed: {' '.join(args)}\n"
            + result.stderr.decode(
                "utf-8", errors="replace"
            )
        )

    return result.stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def validate_path(path):
    require(
        not path.is_symlink(),
        f"Symbolic link rejected: {path}",
    )

    require(
        path.resolve().is_relative_to(ROOT),
        f"Path outside repository: {path}",
    )

    rel = relative(path)

    require(
        not any(
            part.lower() in BLOCKED_PARTS
            for part in Path(rel).parts
        ),
        f"Blocked directory: {rel}",
    )

    require(
        path.suffix.lower() not in BLOCKED_SUFFIXES,
        f"Blocked file type: {rel}",
    )

    require(
        path.suffix.lower() in ALLOWED_SUFFIXES,
        f"Unsupported file type: {rel}",
    )

    require(
        0 < path.stat().st_size <= MAX_FILE_SIZE,
        f"Invalid file size: {rel}",
    )

    return rel


def collect(paths):
    files = set()

    for name in paths:
        path = ROOT / name

        require(
            path.exists(),
            f"Required path missing: {name}",
        )

        candidates = (
            [path]
            if path.is_file()
            else sorted(path.rglob("*"))
        )

        for candidate in candidates:
            if not candidate.is_file():
                continue

            # Do not automatically include source imagery.
            if candidate.suffix.lower() == ".png":
                if not relative(candidate).startswith(
                    "reports/visualizations/"
                ):
                    continue

            if (
                candidate.suffix.lower()
                not in ALLOWED_SUFFIXES
            ):
                continue

            files.add(validate_path(candidate))

    return sorted(files)


def check_attributes():
    path = ROOT / ".gitattributes"

    require(
        path.is_file(),
        ".gitattributes does not exist",
    )

    return path


def preserve_attributes(files):
    path = check_attributes()
    original = path.read_bytes()

    lines = set(
        original.decode("utf-8-sig").splitlines()
    )

    additions = []

    for name in files:
        # Current allowlisted artifact names contain no spaces.
        require(
            not any(
                character.isspace()
                or character in "*?[]\\"
                for character in name
            ),
            f"Unsupported Git attribute path: {name}",
        )

        rule = f"/{name} -text -filter -ident"

        if rule not in lines:
            additions.append(rule)

    if not additions:
        return

    suffix = (
        "\n"
        + ATTRIBUTE_HEADER
        + "\n"
        + "\n".join(additions)
        + "\n"
    ).encode("utf-8")

    path.write_bytes(original + suffix)


def chunks(items, size=40):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def verify_staged(files, expected):
    verified = 0

    for name in files:
        blob = git("show", f":{name}")

        require(
            digest(blob) == expected[name],
            f"Staged bytes differ: {name}",
        )

        require(
            digest((ROOT / name).read_bytes())
            == expected[name],
            f"Working file changed: {name}",
        )

        verified += 1

    print("Exact staged fingerprints verified:", verified)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Stage the selected artifacts.",
    )

    parser.add_argument(
        "--include-reviewed-data",
        action="store_true",
        help=(
            "Include data-bearing artifacts after manual "
            "privacy and redistribution review."
        ),
    )

    args = parser.parse_args()

    paths = list(PUBLIC_PATHS)

    if args.include_reviewed_data:
        paths.extend(REVIEW_REQUIRED_PATHS)

    files = collect(paths)

    expected = {
        name: digest((ROOT / name).read_bytes())
        for name in files
    }

    total_size = sum(
        (ROOT / name).stat().st_size
        for name in files
    )

    print("SUBMISSION PACKAGING")
    print("=" * 65)
    print("Selected files:", len(files))
    print(
        "Selected size:",
        round(total_size / 1024**2, 2),
        "MB",
    )
    print(
        "Include reviewed data:",
        args.include_reviewed_data,
    )

    for name in paths:
        count = sum(
            item == name
            or item.startswith(name.rstrip("/") + "/")
            for item in files
        )
        print(f"{count:>5}  {name}")

    if not args.apply:
        print("\nINSPECTION PASSED")
        print("No files modified or staged.")
        return

    require(
        not git(
            "diff", "--cached", "--name-only"
        ).strip(),
        "Commit or unstage existing staged changes first.",
    )

    require(
        not git(
            "diff", "--name-only"
        ).strip(),
        "Resolve existing tracked modifications first.",
    )

    preserve_attributes(files)

    git("add", "--", ".gitattributes")

    for batch in chunks(files):
        git("add", "-f", "--", *batch)

    verify_staged(files, expected)

    print("\nPACKAGING STAGING: PASSED")
    print("Selected artifact bytes preserved.")
    print("No OCR or evaluation performed.")
    print("No commit or push performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"PACKAGING FAILED: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
