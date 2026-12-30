
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]

REPORT_ROOT = ROOT / "reports" / "failure_analysis"
EVIDENCE_ROOT = ROOT / "evidence" / "baseline_failures"

CSV_COLUMNS = (
    "case_id",
    "document_id",
    "field_name",
    "observed_category",
    "review_status",
    "root_cause",
    "secondary_cause",
    "ocr_value_available",
    "evidence_notes",
    "proposed_improvement",
)

IDENTITY_COLUMNS = (
    "case_id",
    "document_id",
    "field_name",
    "observed_category",
)

ROOT_CAUSES = (
    "ocr_missed_value",
    "ocr_character_error",
    "ocr_fragmentation",
    "label_not_detected",
    "wrong_field_association",
    "candidate_ranking_error",
    "candidate_validation_rejection",
    "bbox_coverage_error",
    "normalization_difference",
    "annotation_issue",
    "coordinate_mismatch",
    "ambiguous_document",
    "unknown",
    "no_extraction_error",
)

CAUSE_DESCRIPTIONS = {
    "ocr_missed_value":
        "The annotated value is visible but absent from OCR.",

    "ocr_character_error":
        "OCR recognized one or more characters incorrectly.",

    "ocr_fragmentation":
        "The value is fragmented across OCR tokens or lines.",

    "label_not_detected":
        "Evidence indicates that the field label was missed.",

    "wrong_field_association":
        "The extracted value belongs to another field or region.",

    "candidate_ranking_error":
        "The correct candidate was generated but ranked lower.",

    "candidate_validation_rejection":
        "Evidence confirms that a valid candidate was rejected.",

    "bbox_coverage_error":
        "The predicted box covers too much or too little text.",

    "normalization_difference":
        "Text transformation contributes to the discrepancy.",

    "annotation_issue":
        "The original annotation appears incorrect or incomplete.",

    "coordinate_mismatch":
        "Annotation and rendered-image coordinates do not align.",

    "ambiguous_document":
        "The document layout or field meaning is ambiguous.",

    "unknown":
        "Available evidence is insufficient to confirm a cause.",

    "no_extraction_error":
        "The reviewed diagnostic difference is not an actual error.",
}

OCR_AVAILABILITY = (
    "yes",
    "no",
    "partial",
    "unknown",
)

REQUIRED_EVIDENCE = (
    "original.png",
    "overlay.png",
    "ocr_text.txt",
    "ocr_words.json",
    "case_details.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return json.load(file)


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_run_id(run_id):
    require(
        isinstance(run_id, str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id),
        "Invalid run ID",
    )

    return run_id


def read_review_csv(path):
    with Path(path).open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        require(
            tuple(reader.fieldnames or ()) == CSV_COLUMNS,
            "Unexpected manual review CSV columns",
        )

        rows = list(reader)

    require(bool(rows), "Manual review CSV is empty")

    ids = [row["case_id"] for row in rows]

    require(
        len(ids) == len(set(ids)),
        "Duplicate case IDs in manual review CSV",
    )

    for row in rows:
        require(
            set(row) == set(CSV_COLUMNS),
            "Malformed CSV row",
        )

        require(
            all(isinstance(value, str) for value in row.values()),
            "Missing CSV column value",
        )

        require(
            row["review_status"] in ("pending", "reviewed"),
            "Invalid review status",
        )

    return rows


def validate_review_fields(row):
    require(
        row["root_cause"] in ROOT_CAUSES,
        "Select a valid primary root cause.",
    )

    secondary = row["secondary_cause"]

    require(
        not secondary or secondary in ROOT_CAUSES,
        "Invalid secondary root cause.",
    )

    require(
        not secondary or secondary != row["root_cause"],
        "Primary and secondary causes must be different.",
    )

    require(
        row["ocr_value_available"] in OCR_AVAILABILITY,
        "Select OCR value availability.",
    )

    require(
        bool(row["evidence_notes"].strip()),
        "Enter evidence notes before saving.",
    )


def load_context(run_id):
    validate_run_id(run_id)

    report_dir = REPORT_ROOT / run_id
    evidence_dir = EVIDENCE_ROOT / run_id

    summary_path = report_dir / "summary.json"
    cases_path = report_dir / "review_cases.json"
    csv_path = report_dir / "manual_review.csv"
    manifest_path = evidence_dir / "manifest.json"

    summary = load_json(summary_path)
    manifest = load_json(manifest_path)

    require(
        summary["analysis_passed"] is True,
        "Source failure analysis did not pass",
    )

    require(
        summary["dataset_split"] == "development",
        "Only development reviews are allowed",
    )

    require(
        summary["method"] == "baseline",
        "Unexpected extraction method",
    )

    require(
        summary["test_annotations_accessed"] is False,
        "Source analysis accessed held-out annotations",
    )

    require(
        manifest["evidence_generation_passed"] is True,
        "Evidence generation did not pass",
    )

    require(
        manifest["dataset_split"] == "development",
        "Unexpected evidence dataset split",
    )

    require(
        manifest["test_documents_processed"] is False,
        "Held-out documents detected in evidence",
    )

    require(
        summary["run_id"] == manifest["run_id"] == run_id,
        "Run ID mismatch",
    )

    require(
        sha256_file(cases_path)
        == summary["review_cases_sha256"],
        "Review cases checksum mismatch",
    )

    cases = load_json(cases_path)["cases"]
    rows = read_review_csv(csv_path)

    case_map = {
        case["case_id"]: case
        for case in cases
    }

    require(
        len(case_map) == len(cases),
        "Duplicate source review cases",
    )

    require(
        set(case_map) == {row["case_id"] for row in rows},
        "Review CSV coverage mismatch",
    )

    require(
        len(rows)
        == summary["review_cases_selected"]
        == manifest["cases_generated"],
        "Review case count mismatch",
    )

    manifest_ids = [
        case["case_id"]
        for case in manifest["cases"]
    ]

    require(
        len(manifest_ids) == len(set(manifest_ids))
        and set(manifest_ids) == set(case_map),
        "Evidence manifest coverage mismatch",
    )

    split_path = ROOT / "artifacts" / "dataset_split.json"
    split = load_json(split_path)

    development_ids = set(split["development"])
    test_ids = set(split["test"])

    require(
        len(development_ids) == 200
        and len(test_ids) == 150
        and not development_ids & test_ids,
        "Invalid frozen dataset split",
    )

    expected_split_hash = (
        "3cfb4042ec3fd46377c82493ef660a91b"
        "143ef08fd5f610a8b0fa296021c8879"
    )

    require(
        sha256_file(split_path) == expected_split_hash,
        "Frozen dataset split checksum mismatch",
    )

    details_map = {}

    for row in rows:
        case_id = row["case_id"]
        case = case_map[case_id]

        require(
            re.fullmatch(r"[A-Za-z0-9_-]+", case_id),
            "Invalid case ID",
        )

        require(
            row["document_id"] in development_ids,
            "Non-development review document detected",
        )

        require(
            row["document_id"] not in test_ids,
            "Held-out review document detected",
        )

        require(
            row["document_id"] == case["document_id"]
            and row["field_name"] == case["field_name"]
            and row["observed_category"] == case["category"],
            "Review identity mismatch",
        )

        case_dir = evidence_dir / case_id

        for filename in REQUIRED_EVIDENCE:
            require(
                (case_dir / filename).is_file(),
                f"Missing evidence file: {case_id}/{filename}",
            )

        details = load_json(
            case_dir / "case_details.json"
        )

        for key, value in case.items():
            require(
                details.get(key) == value,
                f"Case evidence differs from source: {case_id}",
            )

        require(
            details["ocr_rerun"] is False,
            "Unexpected OCR rerun",
        )

        if row["review_status"] == "reviewed":
            validate_review_fields(row)

        details_map[case_id] = details

    return {
        "run_id": run_id,
        "rows": rows,
        "csv_path": csv_path,
        "evidence_dir": evidence_dir,
        "case_map": case_map,
        "details_map": details_map,
        "source_hashes": {
            path: sha256_file(path)
            for path in (
                summary_path,
                cases_path,
                manifest_path,
                split_path,
            )
        },
        "csv_sha256": sha256_file(csv_path),
    }


def save_review_csv(context, rows):
    csv_path = context["csv_path"]

    require(
        sha256_file(csv_path) == context["csv_sha256"],
        "CSV changed outside the reviewer. "
        "Close and reopen the application.",
    )

    for path, expected_hash in context["source_hashes"].items():
        require(
            sha256_file(path) == expected_hash,
            f"Source artifact changed: {path.name}",
        )

    require(
        len(rows) == len(context["case_map"]),
        "Review row count changed",
    )

    require(
        len({row["case_id"] for row in rows}) == len(rows),
        "Duplicate review rows",
    )

    require(
        {row["case_id"] for row in rows}
        == set(context["case_map"]),
        "Review case coverage changed",
    )

    for row in rows:
        case = context["case_map"][row["case_id"]]

        require(
            row["document_id"] == case["document_id"]
            and row["field_name"] == case["field_name"]
            and row["observed_category"] == case["category"],
            "Immutable review identity changed",
        )

        if row["review_status"] == "reviewed":
            validate_review_fields(row)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".manual_review_",
        suffix=".tmp",
        dir=csv_path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS,
            )

            writer.writeheader()
            writer.writerows(rows)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, csv_path)

        context["csv_sha256"] = sha256_file(csv_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class ImageViewer(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.source_image = None
        self.photo = None
        self.scale = 1.0

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(0, 5))

        ttk.Button(
            toolbar,
            text="Fit",
            command=self.fit_image,
        ).pack(side="left", padx=2)

        ttk.Button(
            toolbar,
            text="Zoom +",
            command=lambda: self.zoom(1.25),
        ).pack(side="left", padx=2)

        ttk.Button(
            toolbar,
            text="Zoom -",
            command=lambda: self.zoom(0.8),
        ).pack(side="left", padx=2)

        ttk.Button(
            toolbar,
            text="100%",
            command=self.actual_size,
        ).pack(side="left", padx=2)

        self.zoom_label = ttk.Label(
            toolbar,
            text="100%",
        )

        self.zoom_label.pack(side="right", padx=5)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            body,
            background="#d1d5db",
            highlightthickness=0,
        )

        self.canvas.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        vertical = ttk.Scrollbar(
            body,
            orient="vertical",
            command=self.canvas.yview,
        )

        horizontal = ttk.Scrollbar(
            body,
            orient="horizontal",
            command=self.canvas.xview,
        )

        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")

        self.canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        self.canvas.bind(
            "<MouseWheel>",
            self.on_mousewheel,
        )

        self.canvas.bind(
            "<ButtonPress-1>",
            lambda event: self.canvas.scan_mark(
                event.x, event.y
            ),
        )

        self.canvas.bind(
            "<B1-Motion>",
            lambda event: self.canvas.scan_dragto(
                event.x, event.y, gain=1
            ),
        )

    def load_image(self, path):
        if self.source_image is not None:
            self.source_image.close()

        with Image.open(path) as image:
            self.source_image = image.convert("RGB")

        self.update_idletasks()
        self.fit_image()

    def render(self):
        if self.source_image is None:
            return

        width, height = self.source_image.size

        size = (
            max(1, round(width * self.scale)),
            max(1, round(height * self.scale)),
        )

        resized = self.source_image.resize(
            size,
            Image.Resampling.LANCZOS,
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")

        self.canvas.create_image(
            0,
            0,
            anchor="nw",
            image=self.photo,
        )

        self.canvas.configure(
            scrollregion=(0, 0, *size)
        )

        self.zoom_label.configure(
            text=f"{self.scale * 100:.0f}%"
        )

    def fit_image(self):
        if self.source_image is None:
            return

        self.update_idletasks()

        width, height = self.source_image.size

        canvas_width = max(
            100, self.canvas.winfo_width() - 8
        )

        canvas_height = max(
            100, self.canvas.winfo_height() - 8
        )

        self.scale = min(
            canvas_width / width,
            canvas_height / height,
            1.0,
        )

        self.render()

        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def actual_size(self):
        self.scale = 1.0
        self.render()

    def zoom(self, factor):
        if self.source_image is None:
            return

        self.scale = max(
            0.05,
            min(3.0, self.scale * factor),
        )

        self.render()

    def on_mousewheel(self, event):
        self.canvas.yview_scroll(
            int(-event.delta / 120),
            "units",
        )


class FailureReviewer:
    def __init__(self, window, context):
        self.window = window
        self.context = context
        self.rows = context["rows"]

        self.index = next(
            (
                index
                for index, row in enumerate(self.rows)
                if row["review_status"] == "pending"
            ),
            0,
        )

        self.loaded = False

        self.window.title(
            "CMUL8 - Baseline Failure Reviewer"
        )

        self.window.geometry("1450x900")
        self.window.minsize(1000, 700)

        try:
            self.window.state("zoomed")
        except tk.TclError:
            pass

        self.root_cause = tk.StringVar()
        self.secondary_cause = tk.StringVar()
        self.ocr_available = tk.StringVar()
        self.image_mode = tk.StringVar(value="overlay")

        self.build_interface()

        self.window.protocol(
            "WM_DELETE_WINDOW",
            self.on_close,
        )

        self.window.bind(
            "<Control-s>",
            lambda event: self.save_current(),
        )

        self.window.after(100, self.load_current)

    def build_interface(self):
        header = ttk.Frame(
            self.window,
            padding=10,
        )

        header.pack(fill="x")

        ttk.Label(
            header,
            text="Baseline Failure Reviewer",
            font=("Segoe UI", 17, "bold"),
        ).pack(side="left")

        self.progress_label = ttk.Label(
            header,
            font=("Segoe UI", 11),
        )

        self.progress_label.pack(side="right")

        self.progress = ttk.Progressbar(
            self.window,
            maximum=len(self.rows),
            mode="determinate",
        )

        self.progress.pack(
            fill="x",
            padx=10,
            pady=(0, 6),
        )

        self.case_label = ttk.Label(
            self.window,
            font=("Segoe UI", 12, "bold"),
            padding=(10, 5),
        )

        self.case_label.pack(fill="x")

        self.category_label = ttk.Label(
            self.window,
            padding=(10, 0, 10, 8),
        )

        self.category_label.pack(fill="x")

        main = ttk.Panedwindow(
            self.window,
            orient="horizontal",
        )

        main.pack(
            fill="both",
            expand=True,
            padx=10,
        )

        left = ttk.Frame(main, padding=5)
        right = ttk.Frame(main, padding=5)

        main.add(left, weight=3)
        main.add(right, weight=2)

        image_controls = ttk.Frame(left)
        image_controls.pack(fill="x", pady=(0, 5))

        ttk.Radiobutton(
            image_controls,
            text="Overlay",
            variable=self.image_mode,
            value="overlay",
            command=self.load_image,
        ).pack(side="left", padx=5)

        ttk.Radiobutton(
            image_controls,
            text="Original",
            variable=self.image_mode,
            value="original",
            command=self.load_image,
        ).pack(side="left", padx=5)

        ttk.Label(
            left,
            text=(
                "Green: Ground truth | Red: Prediction | "
                "Blue: OCR tokens"
            ),
        ).pack(fill="x", pady=(0, 5))

        self.viewer = ImageViewer(left)
        self.viewer.pack(fill="both", expand=True)

        tabs = ttk.Notebook(right)

        tabs.pack(
            fill="both",
            expand=True,
        )

        self.details_text = self.create_text_tab(
            tabs, "Field details"
        )

        self.ocr_text = self.create_text_tab(
            tabs, "OCR text"
        )

        self.diagnostics_text = self.create_text_tab(
            tabs, "Matching diagnostics"
        )

        self.raw_details_text = self.create_text_tab(
            tabs, "Full case JSON"
        )

        form = ttk.LabelFrame(
            right,
            text="Manual review",
            padding=8,
        )

        form.pack(
            fill="x",
            pady=(8, 0),
        )

        form.columnconfigure(1, weight=1)

        ttk.Label(
            form,
            text="Primary cause",
        ).grid(
            row=0,
            column=0,
            sticky="w",
            pady=3,
        )

        root_combo = ttk.Combobox(
            form,
            textvariable=self.root_cause,
            values=ROOT_CAUSES,
            state="readonly",
        )

        root_combo.grid(
            row=0,
            column=1,
            sticky="ew",
            padx=5,
        )

        root_combo.bind(
            "<<ComboboxSelected>>",
            self.update_cause_description,
        )

        self.cause_description = ttk.Label(
            form,
            wraplength=400,
            foreground="#475569",
        )

        self.cause_description.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(0, 6),
        )

        ttk.Label(
            form,
            text="Secondary cause",
        ).grid(
            row=2,
            column=0,
            sticky="w",
            pady=3,
        )

        ttk.Combobox(
            form,
            textvariable=self.secondary_cause,
            values=("", *ROOT_CAUSES),
            state="readonly",
        ).grid(
            row=2,
            column=1,
            sticky="ew",
            padx=5,
        )

        ttk.Label(
            form,
            text="OCR value available",
        ).grid(
            row=3,
            column=0,
            sticky="w",
            pady=3,
        )

        ttk.Combobox(
            form,
            textvariable=self.ocr_available,
            values=OCR_AVAILABILITY,
            state="readonly",
        ).grid(
            row=3,
            column=1,
            sticky="ew",
            padx=5,
        )

        ttk.Label(
            form,
            text="Evidence notes (required)",
        ).grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(8, 3),
        )

        self.notes_text = tk.Text(
            form,
            height=4,
            wrap="word",
            font=("Segoe UI", 10),
        )

        self.notes_text.grid(
            row=5,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        ttk.Label(
            form,
            text="Proposed improvement",
        ).grid(
            row=6,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(8, 3),
        )

        self.improvement_text = tk.Text(
            form,
            height=3,
            wrap="word",
            font=("Segoe UI", 10),
        )

        self.improvement_text.grid(
            row=7,
            column=0,
            columnspan=2,
            sticky="ew",
        )

        navigation = ttk.Frame(
            self.window,
            padding=10,
        )

        navigation.pack(fill="x")

        ttk.Button(
            navigation,
            text="Previous",
            command=lambda: self.navigate(-1),
        ).pack(side="left", padx=3)

        ttk.Button(
            navigation,
            text="Next",
            command=lambda: self.navigate(1),
        ).pack(side="left", padx=3)

        ttk.Button(
            navigation,
            text="Next Pending",
            command=self.next_pending,
        ).pack(side="left", padx=3)

        ttk.Button(
            navigation,
            text="Save & Next",
            command=self.save_and_next,
        ).pack(side="right", padx=3)

        ttk.Button(
            navigation,
            text="Save (Ctrl+S)",
            command=self.save_current,
        ).pack(side="right", padx=3)

        self.status_label = ttk.Label(
            self.window,
            padding=(10, 0, 10, 8),
        )

        self.status_label.pack(fill="x")

    def create_text_tab(self, notebook, title):
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title)

        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        widget = tk.Text(
            frame,
            wrap="word",
            font=("Consolas", 10),
            height=12,
            state="disabled",
        )

        widget.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        scrollbar = ttk.Scrollbar(
            frame,
            orient="vertical",
            command=widget.yview,
        )

        scrollbar.grid(
            row=0,
            column=1,
            sticky="ns",
        )

        widget.configure(
            yscrollcommand=scrollbar.set,
        )

        return widget

    @staticmethod
    def set_text(widget, value, readonly=False):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.yview_moveto(0)

        if readonly:
            widget.configure(state="disabled")

    def current_row(self):
        return self.rows[self.index]

    def current_case_dir(self):
        return (
            self.context["evidence_dir"]
            / self.current_row()["case_id"]
        )

    def load_image(self):
        filename = (
            "overlay.png"
            if self.image_mode.get() == "overlay"
            else "original.png"
        )

        self.viewer.load_image(
            self.current_case_dir() / filename
        )

    def update_cause_description(self, event=None):
        self.cause_description.configure(
            text=CAUSE_DESCRIPTIONS.get(
                self.root_cause.get(),
                "",
            )
        )

    def update_progress(self):
        reviewed = sum(
            row["review_status"] == "reviewed"
            for row in self.rows
        )

        total = len(self.rows)

        self.progress.configure(value=reviewed)

        self.progress_label.configure(
            text=(
                f"Reviewed: {reviewed}/{total} | "
                f"Pending: {total - reviewed} | "
                f"{reviewed / total * 100:.1f}%"
            )
        )

    @staticmethod
    def format_occurrences(title, occurrences):
        lines = [
            title,
            "=" * 45,
        ]

        if not occurrences:
            lines.append("(No occurrences)")
            return "\n".join(lines)

        for index, item in enumerate(
            occurrences,
            start=1,
        ):
            lines.extend([
                f"Occurrence {index}",
                f"Raw value: {item.get('raw_text')!r}",
                (
                    "Normalized: "
                    f"{item.get('normalized_text')!r}"
                ),
                f"Page: {item.get('page_number')}",
                f"BBox: {item.get('bbox')}",
            ])

            if "confidence" in item:
                lines.append(
                    f"Confidence: {item['confidence']}"
                )

            if "bbox_valid" in item:
                lines.append(
                    f"BBox valid: {item['bbox_valid']}"
                )

            lines.append("")

        return "\n".join(lines)

    def load_current(self):
        self.loaded = False

        row = self.current_row()

        details = self.context["details_map"][
            row["case_id"]
        ]

        self.case_label.configure(
            text=(
                f"Case {self.index + 1}/{len(self.rows)}"
                f" | {row['case_id']}"
            )
        )

        self.category_label.configure(
            text=(
                f"Observed failure: "
                f"{row['observed_category']} | "
                f"Status: {row['review_status']}"
            )
        )

        field_details = "\n\n".join([
            self.format_occurrences(
                "GROUND TRUTH",
                details["ground_truth"],
            ),

            self.format_occurrences(
                "BASELINE PREDICTION",
                details["predictions"],
            ),

            "LOCALIZATION EXCLUDED: "
            + str(details["localization_excluded"]),

            "NORMALIZATION DIFFERENCES\n"
            + json.dumps(
                details["normalization_differences"],
                indent=2,
                ensure_ascii=False,
            ),
        ])

        self.set_text(
            self.details_text,
            field_details,
            readonly=True,
        )

        ocr = (
            self.current_case_dir() / "ocr_text.txt"
        ).read_text(encoding="utf-8-sig")

        self.set_text(
            self.ocr_text,
            ocr,
            readonly=True,
        )

        diagnostics = {
            "category": details["category"],
            "results": details["results"],
            "pair_diagnostics": details["pair_diagnostics"],
            "exclusion_reasons": details["exclusion_reasons"],
            "drawing_report": details["drawing_report"],
        }

        self.set_text(
            self.diagnostics_text,
            json.dumps(
                diagnostics,
                indent=2,
                ensure_ascii=False,
            ),
            readonly=True,
        )

        self.set_text(
            self.raw_details_text,
            json.dumps(
                details,
                indent=2,
                ensure_ascii=False,
            ),
            readonly=True,
        )

        self.root_cause.set(row["root_cause"])
        self.secondary_cause.set(row["secondary_cause"])
        self.ocr_available.set(row["ocr_value_available"])

        self.set_text(
            self.notes_text,
            row["evidence_notes"],
        )

        self.set_text(
            self.improvement_text,
            row["proposed_improvement"],
        )

        self.update_cause_description()
        self.load_image()
        self.update_progress()

        self.status_label.configure(
            text="Review the evidence before assigning a cause."
        )

        self.loaded = True

    def form_values(self):
        return {
            "root_cause": self.root_cause.get().strip(),

            "secondary_cause":
                self.secondary_cause.get().strip(),

            "ocr_value_available":
                self.ocr_available.get().strip(),

            "evidence_notes":
                self.notes_text.get("1.0", "end-1c").strip(),

            "proposed_improvement":
                self.improvement_text.get(
                    "1.0", "end-1c"
                ).strip(),
        }

    def has_unsaved_changes(self):
        if not self.loaded:
            return False

        row = self.current_row()

        return any(
            value != row[key].strip()
            for key, value in self.form_values().items()
        )

    def save_current(self):
        try:
            updated_row = {
                **self.current_row(),
                **self.form_values(),
                "review_status": "reviewed",
            }

            validate_review_fields(updated_row)

            updated_rows = [
                dict(row)
                for row in self.rows
            ]

            updated_rows[self.index] = updated_row

            save_review_csv(
                self.context,
                updated_rows,
            )

            self.rows = updated_rows
            self.context["rows"] = updated_rows

            self.update_progress()

            self.category_label.configure(
                text=(
                    "Observed failure: "
                    f"{updated_row['observed_category']}"
                    " | Status: reviewed"
                )
            )

            self.status_label.configure(
                text=(
                    "Saved successfully: "
                    f"{updated_row['case_id']}"
                )
            )

            return True

        except Exception as error:
            messagebox.showerror(
                "Unable to save review",
                str(error),
                parent=self.window,
            )

            return False

    def confirm_navigation(self):
        if not self.has_unsaved_changes():
            return True

        choice = messagebox.askyesnocancel(
            "Unsaved review",
            "Save your changes before leaving this case?\n\n"
            "Yes: Save as reviewed\n"
            "No: Discard unsaved changes\n"
            "Cancel: Stay on this case",
            parent=self.window,
        )

        if choice is None:
            return False

        if choice:
            return self.save_current()

        return True

    def navigate(self, offset):
        target = self.index + offset

        if not 0 <= target < len(self.rows):
            self.status_label.configure(
                text="End of review queue."
            )

            return

        if not self.confirm_navigation():
            return

        self.index = target
        self.load_current()

    def next_pending(self):
        if not self.confirm_navigation():
            return

        total = len(self.rows)

        for offset in range(1, total + 1):
            index = (self.index + offset) % total

            if self.rows[index]["review_status"] == "pending":
                self.index = index
                self.load_current()
                return

        messagebox.showinfo(
            "Review complete",
            "All review cases have been completed.",
            parent=self.window,
        )

    def save_and_next(self):
        if not self.save_current():
            return

        if self.index < len(self.rows) - 1:
            self.index += 1
            self.load_current()

        else:
            self.next_pending()

    def on_close(self):
        if not self.confirm_navigation():
            return

        self.window.destroy()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Review development baseline failures "
            "using existing local evidence"
        )
    )

    parser.add_argument(
        "--run-id",
        default="baseline_failures_v1",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs without opening the GUI",
    )

    args = parser.parse_args()

    try:
        context = load_context(args.run_id)

        reviewed = sum(
            row["review_status"] == "reviewed"
            for row in context["rows"]
        )

        print("\nBASELINE FAILURE REVIEW")
        print("=" * 65)
        print("Run ID:", args.run_id)
        print("Total cases:", len(context["rows"]))
        print("Reviewed cases:", reviewed)
        print(
            "Pending cases:",
            len(context["rows"]) - reviewed,
        )
        print("Evidence files verified: True")
        print("Development-only review: True")
        print("Input validation passed: True")

        if args.check_only:
            return 0

        window = tk.Tk()

        FailureReviewer(
            window,
            context,
        )

        window.mainloop()

        return 0

    except KeyboardInterrupt:
        return 130

    except Exception as error:
        print(
            f"REVIEW APPLICATION FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
