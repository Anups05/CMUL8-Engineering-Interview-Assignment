
import json
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "images"
CANDIDATES_PATH = ROOT / "artifacts" / "duplicate_candidates.json"
REVIEW_PATH = ROOT / "artifacts" / "duplicate_review.json"

VALID_DECISIONS = {"duplicate", "different"}


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(path, data):
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")

    temporary_path.replace(path)


class InvoicePanel:

    def __init__(self, parent):

        self.frame = ttk.Frame(parent, padding=5)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(1, weight=1)

        self.document_id = ""
        self.pages = []
        self.page_index = 0
        self.zoom = 1.0
        self.photo = None

        self.heading = ttk.Label(
            self.frame,
            text="Invoice",
            font=("Segoe UI", 12, "bold")
        )
        self.heading.grid(
            row=0, column=0,
            columnspan=2, pady=5
        )

        self.canvas = tk.Canvas(
            self.frame,
            background="#dddddd",
            highlightthickness=0
        )

        self.canvas.grid(
            row=1, column=0, sticky="nsew"
        )

        vertical = ttk.Scrollbar(
            self.frame,
            orient="vertical",
            command=self.canvas.yview
        )
        vertical.grid(
            row=1, column=1, sticky="ns"
        )

        horizontal = ttk.Scrollbar(
            self.frame,
            orient="horizontal",
            command=self.canvas.xview
        )
        horizontal.grid(
            row=2, column=0, sticky="ew"
        )

        self.canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set
        )

        controls = ttk.Frame(self.frame)
        controls.grid(
            row=3, column=0,
            columnspan=2, pady=8
        )

        ttk.Button(
            controls,
            text="Previous page",
            command=lambda: self.change_page(-1)
        ).pack(side="left", padx=2)

        self.page_label = ttk.Label(
            controls, text="Page 0 / 0"
        )
        self.page_label.pack(side="left", padx=8)

        ttk.Button(
            controls,
            text="Next page",
            command=lambda: self.change_page(1)
        ).pack(side="left", padx=2)

        ttk.Button(
            controls,
            text="-",
            width=3,
            command=lambda: self.change_zoom(0.8)
        ).pack(side="left", padx=2)

        ttk.Button(
            controls,
            text="+",
            width=3,
            command=lambda: self.change_zoom(1.25)
        ).pack(side="left", padx=2)

        ttk.Button(
            controls,
            text="Fit",
            width=5,
            command=self.fit_image
        ).pack(side="left", padx=2)

        self.canvas.bind(
            "<MouseWheel>", self.scroll
        )

        self.canvas.bind(
            "<ButtonPress-1>",
            lambda event: self.canvas.scan_mark(
                event.x, event.y
            )
        )

        self.canvas.bind(
            "<B1-Motion>",
            lambda event: self.canvas.scan_dragto(
                event.x, event.y, gain=1
            )
        )

    def load_document(self, document_id):

        self.document_id = document_id

        self.pages = sorted(
            (IMAGE_DIR / document_id).glob("page_*.png")
        )

        if not self.pages:
            raise FileNotFoundError(
                f"No images found for {document_id}"
            )

        self.page_index = 0
        self.zoom = 1.0

        self.heading.config(
            text=f"Invoice: {document_id}"
        )

        self.render()

    def render(self):

        if not self.pages:
            return

        image_path = self.pages[self.page_index]

        with Image.open(image_path) as source:

            image = source.convert("RGB")

            canvas_width = max(
                self.canvas.winfo_width() - 12, 100
            )

            scale = (
                canvas_width / image.width
            ) * self.zoom

            width = max(1, int(image.width * scale))
            height = max(1, int(image.height * scale))

            image = image.resize(
                (width, height),
                Image.Resampling.LANCZOS
            )

            self.photo = ImageTk.PhotoImage(image)

        self.canvas.delete("all")

        self.canvas.create_image(
            0, 0,
            anchor="nw",
            image=self.photo
        )

        self.canvas.configure(
            scrollregion=(0, 0, width, height)
        )

        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

        self.page_label.config(
            text=(
                f"Page {self.page_index + 1}"
                f" / {len(self.pages)}"
            )
        )

    def change_page(self, direction):

        next_index = self.page_index + direction

        if 0 <= next_index < len(self.pages):
            self.page_index = next_index
            self.render()

    def change_zoom(self, factor):

        self.zoom = max(
            0.5, min(4.0, self.zoom * factor)
        )

        self.render()

    def fit_image(self):

        self.zoom = 1.0
        self.render()

    def scroll(self, event):

        self.canvas.yview_scroll(
            int(-event.delta / 120), "units"
        )


class DuplicateReviewer:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "CMUL8 - Invoice Duplicate Reviewer"
        )

        self.root.geometry("1450x900")
        self.root.minsize(900, 600)

        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass

        candidate_data = load_json(CANDIDATES_PATH)

        self.candidates = candidate_data[
            "candidate_pairs"
        ]

        self.reviews = load_json(REVIEW_PATH)

        if not isinstance(self.reviews, dict):
            raise ValueError(
                "Review file must contain a JSON object."
            )

        expected_ids = {
            candidate["pair_id"]
            for candidate in self.candidates
        }

        if set(self.reviews) != expected_ids:
            raise ValueError(
                "Candidate IDs and review IDs do not match."
            )

        for decision in self.reviews.values():

            if (
                decision is not None
                and decision not in VALID_DECISIONS
            ):
                raise ValueError(
                    f"Invalid review decision: {decision}"
                )

        self.index = 0

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        header = ttk.Frame(root, padding=10)
        header.grid(row=0, column=0, sticky="ew")

        self.title_label = ttk.Label(
            header,
            text="Duplicate Review",
            font=("Segoe UI", 16, "bold")
        )
        self.title_label.pack()

        self.details_label = ttk.Label(
            header,
            font=("Segoe UI", 10)
        )
        self.details_label.pack(pady=5)

        progress_frame = ttk.Frame(root, padding=5)
        progress_frame.grid(
            row=1, column=0, sticky="ew"
        )

        self.progress_label = ttk.Label(progress_frame)
        self.progress_label.pack(pady=3)

        self.progress = ttk.Progressbar(
            progress_frame,
            maximum=max(1, len(self.candidates)),
            mode="determinate"
        )
        self.progress.pack(fill="x", padx=20)

        panels = ttk.Frame(root)
        panels.grid(
            row=2, column=0, sticky="nsew"
        )

        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(0, weight=1)

        self.left = InvoicePanel(panels)
        self.right = InvoicePanel(panels)

        self.left.frame.grid(
            row=0, column=0, sticky="nsew"
        )

        self.right.frame.grid(
            row=0, column=1, sticky="nsew"
        )

        footer = ttk.Frame(root, padding=10)
        footer.grid(
            row=3, column=0, sticky="ew"
        )

        self.status_label = ttk.Label(
            footer,
            font=("Segoe UI", 11, "bold")
        )
        self.status_label.pack(pady=5)

        buttons = ttk.Frame(footer)
        buttons.pack()

        ttk.Button(
            buttons,
            text="Previous pair",
            command=lambda: self.navigate(-1)
        ).pack(side="left", padx=5)

        tk.Button(
            buttons,
            text="D - DUPLICATE",
            bg="#b91c1c",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            padx=15,
            pady=8,
            command=lambda: self.decide("duplicate")
        ).pack(side="left", padx=5)

        tk.Button(
            buttons,
            text="F - DIFFERENT",
            bg="#15803d",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            padx=15,
            pady=8,
            command=lambda: self.decide("different")
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Skip / Clear",
            command=lambda: self.decide(None)
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Next pair",
            command=lambda: self.navigate(1)
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Next unreviewed",
            command=self.next_unreviewed
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Save and Exit",
            command=self.close
        ).pack(side="left", padx=5)

        ttk.Label(
            footer,
            text=(
                "Keyboard: D = Duplicate | F = Different | "
                "Left / Right = Navigate pairs | "
                "Mouse wheel = Scroll"
            )
        ).pack(pady=8)

        self.root.bind(
            "<KeyPress-d>",
            lambda event: self.decide("duplicate")
        )

        self.root.bind(
            "<KeyPress-f>",
            lambda event: self.decide("different")
        )

        self.root.bind(
            "<Left>",
            lambda event: self.navigate(-1)
        )

        self.root.bind(
            "<Right>",
            lambda event: self.navigate(1)
        )

        self.root.protocol(
            "WM_DELETE_WINDOW", self.close
        )

        self.root.update_idletasks()

        if not self.candidates:
            messagebox.showinfo(
                "Complete",
                "No duplicate candidates to review."
            )
            self.root.destroy()
            return

        self.next_unreviewed()

    def show_pair(self):

        candidate = self.candidates[self.index]

        pair_id = candidate["pair_id"]

        document_1, document_2 = pair_id.split("__", 1)

        self.title_label.config(
            text=(
                f"Pair {self.index + 1} "
                f"of {len(self.candidates)}"
                f" | {pair_id}"
            )
        )

        self.details_label.config(
            text=(
                f"Minimum page distance: "
                f"{candidate.get('minimum_page_distance', 'N/A')}"
                f"    |    First page distance: "
                f"{candidate.get('first_page_distance', 'N/A')}"
                f"    |    Page counts: "
                f"{candidate.get('page_count_1', '?')}"
                f" / {candidate.get('page_count_2', '?')}"
            )
        )

        self.left.load_document(document_1)
        self.right.load_document(document_2)

        decision = self.reviews[pair_id]

        self.status_label.config(
            text=(
                f"Current decision: "
                f"{decision.upper() if decision else 'UNREVIEWED'}"
            )
        )

        self.update_progress()

    def update_progress(self):

        duplicate_count = sum(
            value == "duplicate"
            for value in self.reviews.values()
        )

        different_count = sum(
            value == "different"
            for value in self.reviews.values()
        )

        reviewed = duplicate_count + different_count

        remaining = len(self.candidates) - reviewed

        self.progress["value"] = reviewed

        self.progress_label.config(
            text=(
                f"Reviewed: {reviewed}/{len(self.candidates)}"
                f" | Duplicates: {duplicate_count}"
                f" | Different: {different_count}"
                f" | Remaining: {remaining}"
            )
        )

    def decide(self, decision):

        pair_id = self.candidates[self.index]["pair_id"]

        previous_decision = self.reviews[pair_id]

        self.reviews[pair_id] = decision

        try:
            save_json(REVIEW_PATH, self.reviews)

        except OSError as error:

            self.reviews[pair_id] = previous_decision

            messagebox.showerror(
                "Save failed", str(error)
            )

            return

        self.update_progress()

        if all(
            value in VALID_DECISIONS
            for value in self.reviews.values()
        ):

            self.show_pair()

            messagebox.showinfo(
                "Review complete",
                "All candidate pairs have been reviewed.\n"
                "Your decisions have been saved."
            )

            return

        if self.index < len(self.candidates) - 1:
            self.index += 1
            self.show_pair()
        else:
            self.next_unreviewed()

    def navigate(self, direction):

        next_index = self.index + direction

        if 0 <= next_index < len(self.candidates):
            self.index = next_index
            self.show_pair()

    def next_unreviewed(self):

        total = len(self.candidates)

        for offset in range(total):

            index = (self.index + offset) % total

            pair_id = self.candidates[index]["pair_id"]

            if self.reviews[pair_id] is None:

                self.index = index
                self.show_pair()
                return

        self.show_pair()

    def close(self):

        try:
            save_json(REVIEW_PATH, self.reviews)

        except OSError as error:

            messagebox.showerror(
                "Save failed", str(error)
            )
            return

        self.root.destroy()


def main():

    root = tk.Tk()

    try:
        DuplicateReviewer(root)

    except Exception as error:

        messagebox.showerror(
            "Reviewer error", str(error)
        )

        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()
