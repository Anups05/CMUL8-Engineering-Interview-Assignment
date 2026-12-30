
"""Preserve fingerprint-protected experiment files in Git.

Supports Windows and POSIX manifest paths.

The utility preserves original file bytes without modifying
predictions, frozen source code, annotations, caches,
dependencies, or existing SHA256 fingerprints.

Modes:
    Default          Read-only audit against HEAD.
    --apply          Configure attributes and repair Git index.
    --verify-staged  Verify protected Git index entries.
    --verify-head    Verify protected committed Git blobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys

from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ATTRIBUTES_PATH = PROJECT_ROOT / ".gitattributes"

VERSION = "1.1"

BEGIN_MARKER = (
    "# BEGIN FINGERPRINT-PROTECTED FILES"
)

END_MARKER = (
    "# END FINGERPRINT-PROTECTED FILES"
)

FINAL_FREEZE_PATH = (
    "artifacts/freezes/final_pipeline_v1.json"
)

EXTENSION_FREEZE_PATH = (
    "artifacts/page_coverage_extension/"
    "extension_freeze_v1.json"
)

EXPORT_MANIFEST_PATH = (
    "artifacts/submission/"
    "export_manifest_v1.json"
)

VALIDATION_REPORT_PATH = (
    "artifacts/submission/"
    "validation_report_v1.json"
)

EXPECTED_FINAL_FREEZE_SHA256 = (
    "5bc262be0cfc425a14906782800a5f699"
    "e43d4ee84d8bf1306b97278c027d88f"
)

EXPECTED_EXTENSION_FREEZE_SHA256 = (
    "93aca95ff45ea7a7a14077de63a2b8945"
    "66a69c4efe96eab38e01e838019812a"
)

EXPECTED_VALIDATION_REPORT_SHA256 = (
    "bd624a0b0d3375f340935033dabc19eda"
    "097a68c7eb43a944c53f963a3440307"
)

SHA256_PATTERN = re.compile(
    r"^[0-9a-f]{64}$"
)

SAFE_PATH_PATTERN = re.compile(
    r"^[A-Za-z0-9_./-]+$"
)


class PreservationError(RuntimeError):
    """Raised when preservation cannot proceed safely."""


def require(condition, message):

    if not condition:
        raise PreservationError(message)


def git(*args, input_bytes=None):

    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:

        error = result.stderr.decode(
            "utf-8",
            errors="replace",
        ).strip()

        raise PreservationError(
            f"Git command failed: git {' '.join(args)}"
            f"\n{error}"
        )

    return result.stdout


def git_paths(*args):

    return {
        item.decode("utf-8")
        for item in git(*args).split(b"\0")
        if item
    }


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def sha256_file(path):

    return sha256(path.read_bytes())


def normalize_line_endings(data):

    return data.replace(b"\r\n", b"\n")


def canonical_path(relative_path):

    """Normalize a manifest path without changing file bytes."""

    require(
        isinstance(relative_path, str)
        and bool(relative_path),
        "Protected path must be a nonempty string",
    )

    windows_path = PureWindowsPath(
        relative_path
    )

    require(
        not windows_path.drive
        and not windows_path.root,
        f"Absolute or drive-relative path: {relative_path}",
    )

    normalized = relative_path.replace(
        "\\",
        "/",
    )

    posix_path = PurePosixPath(
        normalized
    )

    require(
        not posix_path.is_absolute(),
        f"Absolute path: {relative_path}",
    )

    require(
        ".." not in posix_path.parts,
        f"Path traversal detected: {relative_path}",
    )

    canonical = posix_path.as_posix()

    require(
        canonical not in ("", "."),
        f"Invalid repository path: {relative_path}",
    )

    require(
        SAFE_PATH_PATTERN.fullmatch(canonical)
        is not None,
        f"Unsupported Git attribute path: {relative_path}",
    )

    return canonical


def project_file(relative_path):

    canonical = canonical_path(
        relative_path
    )

    path = (
        PROJECT_ROOT / canonical
    ).resolve()

    require(
        path.is_relative_to(
            PROJECT_ROOT
        ),
        f"Unsafe resolved path: {relative_path}",
    )

    require(
        path.relative_to(
            PROJECT_ROOT
        ).as_posix() == canonical,
        f"Unexpected resolved path: {relative_path}",
    )

    require(
        path.is_file(),
        f"Missing protected file: {canonical}",
    )

    return path


def read_json(relative_path):

    return json.loads(
        project_file(
            relative_path
        ).read_text(
            encoding="utf-8-sig"
        )
    )


def register(
    fingerprints,
    relative_path,
    digest,
):

    canonical = canonical_path(
        relative_path
    )

    require(
        isinstance(digest, str)
        and SHA256_PATTERN.fullmatch(digest)
        is not None,
        f"Invalid SHA256: {canonical}",
    )

    project_file(canonical)

    if canonical in fingerprints:

        require(
            fingerprints[canonical] == digest,
            f"Conflicting fingerprints: {canonical}",
        )

    fingerprints[canonical] = digest


def register_group(
    fingerprints,
    group,
    prefix=None,
):

    require(
        isinstance(group, dict),
        "Fingerprint group must be a dictionary",
    )

    for name, digest in group.items():

        canonical = canonical_path(name)

        if prefix:

            canonical = (
                f"{canonical_path(prefix)}/"
                f"{canonical}"
            )

        register(
            fingerprints,
            canonical,
            digest,
        )


def verify_registered_file(
    relative_path,
    expected,
):

    path = project_file(
        relative_path
    )

    actual = sha256_file(path)

    require(
        actual == expected,
        f"Protected manifest changed: {relative_path}",
    )


def load_protected_fingerprints():

    fingerprints = {}

    trusted_manifests = {
        FINAL_FREEZE_PATH:
            EXPECTED_FINAL_FREEZE_SHA256,

        EXTENSION_FREEZE_PATH:
            EXPECTED_EXTENSION_FREEZE_SHA256,

        VALIDATION_REPORT_PATH:
            EXPECTED_VALIDATION_REPORT_SHA256,
    }

    # Verify trusted manifest bytes before reading
    # fingerprint groups from them.
    for name, digest in trusted_manifests.items():

        verify_registered_file(
            name,
            digest,
        )

        register(
            fingerprints,
            name,
            digest,
        )

    final_freeze = read_json(
        FINAL_FREEZE_PATH
    )

    extension_freeze = read_json(
        EXTENSION_FREEZE_PATH
    )

    validation = read_json(
        VALIDATION_REPORT_PATH
    )

    require(
        final_freeze["freeze_validation_passed"]
        is True,
        "Original pipeline freeze is invalid",
    )

    require(
        validation["validation_passed"]
        is True,
        "Submission validation did not pass",
    )

    verify_registered_file(
        EXPORT_MANIFEST_PATH,
        validation["export_manifest_sha256"],
    )

    manifest = read_json(
        EXPORT_MANIFEST_PATH
    )

    register(
        fingerprints,
        EXPORT_MANIFEST_PATH,
        validation["export_manifest_sha256"],
    )

    for group_name in (
        "source_and_configuration_hashes",
        "input_artifact_hashes",
        "baseline_cache_hashes",
    ):

        register_group(
            fingerprints,
            final_freeze[group_name],
        )

    register_group(
        fingerprints,
        extension_freeze["protected_hashes"],
    )

    register_group(
        fingerprints,
        manifest["input_sha256"],
    )

    register_group(
        fingerprints,
        manifest["output_sha256"],
        prefix="artifacts/submission",
    )

    register(
        fingerprints,
        "src/validate_submission_exports.py",
        validation["validator_sha256"],
    )

    # Development extension outputs are registered
    # relative to the extension run directory or
    # the repository root, depending on the manifest.
    extension_run_root = (
        "artifacts/page_coverage_extension/"
        "development/"
        f"{extension_freeze['development_run_id']}"
    )

    for name, digest in extension_freeze[
        "development_output_hashes"
    ].items():

        canonical = canonical_path(name)

        if canonical.startswith(
            "artifacts/"
        ):

            full_path = canonical

        else:

            full_path = (
                f"{extension_run_root}/"
                f"{canonical}"
            )

        register(
            fingerprints,
            full_path,
            digest,
        )

    return dict(
        sorted(fingerprints.items())
    )


def verify_local_files(fingerprints):

    for name, expected in fingerprints.items():

        actual = sha256_file(
            project_file(name)
        )

        require(
            actual == expected,
            f"Local fingerprint mismatch: {name}",
        )

    return len(fingerprints)


def audit(
    fingerprints,
    staged=False,
):

    tracked = git_paths(
        "ls-files",
        "-z",
    )

    counts = Counter()

    line_ending_mismatches = []

    other_mismatches = []

    untracked_paths = []

    for name, expected in fingerprints.items():

        local = project_file(
            name
        ).read_bytes()

        require(
            sha256(local) == expected,
            f"Local fingerprint mismatch: {name}",
        )

        counts["local_verified"] += 1

        if name not in tracked:

            counts["not_tracked"] += 1

            untracked_paths.append(name)

            continue

        reference = (
            f":{name}"
            if staged
            else f"HEAD:{name}"
        )

        try:

            stored = git(
                "cat-file",
                "blob",
                reference,
            )

        except PreservationError:

            counts["other_mismatch"] += 1

            other_mismatches.append(name)

            print(
                f"MISSING GIT BLOB: {name}"
            )

            continue

        if sha256(stored) == expected:

            counts["exact_match"] += 1

        elif (
            normalize_line_endings(local)
            == normalize_line_endings(stored)
        ):

            counts["line_ending_mismatch"] += 1

            line_ending_mismatches.append(
                name
            )

            print(
                f"LINE ENDING MISMATCH: {name}"
            )

        else:

            counts["other_mismatch"] += 1

            other_mismatches.append(
                name
            )

            print(
                f"OTHER MISMATCH: {name}"
            )

    print()
    print("PROTECTED BYTE AUDIT")
    print("=" * 65)

    print(
        "Reference:",
        "Git index" if staged else "HEAD",
    )

    print(
        "Registered fingerprints:",
        len(fingerprints),
    )

    for key in (
        "local_verified",
        "exact_match",
        "line_ending_mismatch",
        "other_mismatch",
        "not_tracked",
    ):

        print(
            f"{key}: {counts[key]}"
        )

    require(
        counts["local_verified"]
        == len(fingerprints),
        "Incomplete local fingerprint verification",
    )

    require(
        (
            counts["exact_match"]
            + counts["line_ending_mismatch"]
            + counts["other_mismatch"]
            + counts["not_tracked"]
        )
        == len(fingerprints),
        "Fingerprint accounting mismatch",
    )

    require(
        not other_mismatches,
        "Non-line-ending differences detected",
    )

    return {
        "counts": counts,
        "line_ending_mismatches":
            line_ending_mismatches,
        "untracked_paths":
            untracked_paths,
    }


def build_attributes(fingerprints):

    require(
        ATTRIBUTES_PATH.is_file(),
        "Existing .gitattributes is missing",
    )

    existing = ATTRIBUTES_PATH.read_bytes()

    text = existing.decode("utf-8")

    require(
        BEGIN_MARKER not in text
        and END_MARKER not in text,
        "Protected attribute block already exists",
    )

    lines = [
        BEGIN_MARKER,
        "# Preserve original SHA256-protected bytes.",
        "# Do not normalize frozen experiment files.",
    ]

    for name in fingerprints:

        canonical = canonical_path(
            name
        )

        lines.append(
            f"/{canonical} -text"
        )

    lines.append(
        END_MARKER
    )

    block = (
        "\n".join(lines) + "\n"
    )

    separator = (
        b"\n"
        if existing.endswith(b"\n")
        else b"\n\n"
    )

    return (
        existing
        + separator
        + block.encode("utf-8")
    )


def verify_attributes(fingerprints):

    """Verify all protected paths in one Git invocation."""

    payload = b"".join(
        name.encode("utf-8") + b"\0"
        for name in fingerprints
    )

    output = git(
        "check-attr",
        "-z",
        "--stdin",
        "text",
        input_bytes=payload,
    )

    parts = output.split(b"\0")

    if parts and parts[-1] == b"":
        parts.pop()

    require(
        len(parts) % 3 == 0,
        "Invalid Git attribute response",
    )

    attributes = {}

    for index in range(
        0,
        len(parts),
        3,
    ):

        name = parts[index].decode(
            "utf-8"
        )

        attribute = parts[index + 1].decode(
            "utf-8"
        )

        value = parts[index + 2].decode(
            "utf-8"
        )

        require(
            attribute == "text",
            f"Unexpected Git attribute: {attribute}",
        )

        require(
            name not in attributes,
            f"Duplicate Git attribute result: {name}",
        )

        attributes[name] = value

    require(
        set(attributes) == set(fingerprints),
        "Incomplete Git attribute verification",
    )

    for name, value in attributes.items():

        require(
            value == "unset",
            f"Exact-byte attribute not active: {name}",
        )

    print(
        "Exact-byte attributes verified:",
        len(attributes),
    )


def stage_exact_bytes(name):

    """Stage a tracked file using its exact raw bytes.

    Git's hash-object --no-filters bypasses text conversion.
    The existing Git index file mode is preserved.
    """

    canonical = canonical_path(
        name
    )

    raw = project_file(
        canonical
    ).read_bytes()

    entries = git(
        "ls-files",
        "--stage",
        "-z",
        "--",
        canonical,
    ).split(b"\0")

    entries = [
        entry
        for entry in entries
        if entry
    ]

    require(
        len(entries) == 1,
        f"Unexpected Git index entries: {canonical}",
    )

    metadata, indexed_path = (
        entries[0].split(
            b"\t",
            1,
        )
    )

    mode, old_oid, stage = (
        metadata.decode("ascii").split()
    )

    require(
        indexed_path.decode("utf-8")
        == canonical,
        f"Git index path mismatch: {canonical}",
    )

    require(
        stage == "0",
        f"Unmerged Git index entry: {canonical}",
    )

    require(
        mode in ("100644", "100755"),
        f"Unsupported Git file mode: {canonical}",
    )

    oid = git(
        "hash-object",
        "-w",
        "--no-filters",
        "--stdin",
        input_bytes=raw,
    ).decode("ascii").strip()

    stored = git(
        "cat-file",
        "blob",
        oid,
    )

    require(
        stored == raw,
        f"Git object byte mismatch: {canonical}",
    )

    git(
        "update-index",
        "--cacheinfo",
        f"{mode},{oid},{canonical}",
    )

    indexed = git(
        "cat-file",
        "blob",
        f":{canonical}",
    )

    require(
        indexed == raw,
        f"Staged byte mismatch: {canonical}",
    )

    print(
        f"PRESERVED: {canonical}"
    )


def apply_preservation(fingerprints):

    require(
        not git(
            "diff",
            "--cached",
            "--name-only",
        ).strip(),
        "Git index contains existing staged changes",
    )

    require(
        not git(
            "diff",
            "--name-only",
        ).strip(),
        "Tracked working-tree changes exist",
    )

    before = audit(
        fingerprints
    )

    mismatches = before[
        "line_ending_mismatches"
    ]

    original_attributes = (
        ATTRIBUTES_PATH.read_bytes()
    )

    replacement = build_attributes(
        fingerprints
    )

    staged_paths = [
        ".gitattributes",
        *mismatches,
    ]

    try:

        ATTRIBUTES_PATH.write_bytes(
            replacement
        )

        verify_attributes(
            fingerprints
        )

        git(
            "add",
            "--",
            ".gitattributes",
        )

        for name in mismatches:

            stage_exact_bytes(name)

        verify_local_files(
            fingerprints
        )

        after = audit(
            fingerprints,
            staged=True,
        )

        require(
            not after[
                "line_ending_mismatches"
            ],
            "Protected Git index still has mismatches",
        )

        require(
            before["untracked_paths"]
            == after["untracked_paths"],
            "Previously untracked artifact was staged",
        )

        actual_staged = git_paths(
            "diff",
            "--cached",
            "--name-only",
            "-z",
        )

        require(
            actual_staged
            == set(staged_paths),
            "Unexpected staged files",
        )

        require(
            not git(
                "diff",
                "--name-only",
            ).strip(),
            "Unexpected unstaged changes after repair",
        )

    except BaseException:

        ATTRIBUTES_PATH.write_bytes(
            original_attributes
        )

        git(
            "reset",
            "HEAD",
            "--",
            *staged_paths,
        )

        raise

    print()
    print(
        "EXACT-BYTE PRESERVATION: PASSED"
    )

    print(
        "Protected files configured:",
        len(fingerprints),
    )

    print(
        "Tracked files repaired:",
        len(mismatches),
    )

    print(
        "Staged files:",
        len(staged_paths),
    )

    print(
        "Protected local files modified: 0"
    )

    print(
        "Previously untracked artifacts staged: 0"
    )


def verify_preserved(
    fingerprints,
    staged=False,
):

    verify_attributes(
        fingerprints
    )

    result = audit(
        fingerprints,
        staged=staged,
    )

    require(
        not result[
            "line_ending_mismatches"
        ],
        "Protected Git byte mismatch remains",
    )

    print()

    if staged:

        print(
            "STAGED BYTE VERIFICATION: PASSED"
        )

    else:

        print(
            "COMMITTED BYTE VERIFICATION: PASSED"
        )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Preserve exact original bytes of "
            "fingerprint-protected experiment files."
        )
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--apply",
        action="store_true",
    )

    modes.add_argument(
        "--verify-staged",
        action="store_true",
    )

    modes.add_argument(
        "--verify-head",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        print(
            f"Byte preservation utility v{VERSION}"
        )

        fingerprints = (
            load_protected_fingerprints()
        )

        verified = verify_local_files(
            fingerprints
        )

        print(
            "Local fingerprints verified:",
            verified,
        )

        if args.apply:

            apply_preservation(
                fingerprints
            )

        elif args.verify_staged:

            verify_preserved(
                fingerprints,
                staged=True,
            )

        elif args.verify_head:

            verify_preserved(
                fingerprints,
                staged=False,
            )

        else:

            audit(
                fingerprints
            )

            print()
            print(
                "READ-ONLY AUDIT: COMPLETED"
            )

            print(
                "Files modified: 0"
            )

        return 0

    except Exception as exc:

        print(
            f"BYTE PRESERVATION FAILED: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
