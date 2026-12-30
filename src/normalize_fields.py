
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation


IDENTIFIER_FIELDS = {
    "invoice_number",
    "purchase_order",
}

AMOUNT_FIELDS = {
    "total_amount",
    "amount_due",
    "total_tax",
}

DATE_FIELDS = {
    "invoice_date",
    "due_date",
}

MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

DASH_TRANSLATION = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
})


def clean_text(value):
    if value is None:
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.translate(DASH_TRANSLATION)

    return re.sub(r"\s+", " ", text).strip()


def normalize_identifier(value):
    text = clean_text(value).upper()

    if not text:
        return None

    text = re.sub(r"\s*([/-])\s*", r"\1", text)

    return text


def normalize_amount(value):
    text = clean_text(value)

    if not text:
        return None

    text = re.sub(
        r"^(USD|GBP|EUR|INR)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\s*(USD|GBP|EUR|INR)$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"[$£€₹]", "", text).strip()

    negative = False

    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    elif text.endswith("-"):
        negative = True
        text = text[:-1].strip()

    if negative and text.startswith(("-", "+")):
        return None

    pattern = (
        r"[+-]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
    )

    if not re.fullmatch(pattern, text):
        return None

    text = text.replace(",", "")

    try:
        amount = Decimal(text)

        if not amount.is_finite():
            return None

        if negative:
            amount = -amount

        if amount == 0:
            amount = Decimal("0")

        result = format(amount, "f")

        if "." in result:
            result = result.rstrip("0").rstrip(".")

        if "." not in result:
            result += ".00"

        elif len(result.split(".")[1]) == 1:
            result += "0"

        return result

    except InvalidOperation:
        return None


def expand_year(year):
    year = int(year)

    if year < 100:
        return 1900 + year if year >= 50 else 2000 + year

    return year


def make_date(year, month, day):
    try:
        return date(
            expand_year(year),
            int(month),
            int(day),
        ).isoformat()

    except (ValueError, OverflowError):
        return None


def normalize_date(value):
    text = clean_text(value).upper()

    if not text:
        return None

    match = re.fullmatch(
        r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})",
        text,
    )

    if match:
        return make_date(*match.groups())

    match = re.fullmatch(
        r"(\d{1,2})\s*[-/.]\s*(\d{1,2})"
        r"\s*[-/.]\s*(\d{2}|\d{4})",
        text,
    )

    if match:
        first, second, year = map(int, match.groups())

        if first > 12 and second <= 12:
            return make_date(year, second, first)

        return make_date(year, first, second)

    match = re.fullmatch(
        r"([A-Z]{3,9})[\s/-]*(\d{1,2})"
        r"[\s,/-]*(\d{2}|\d{4})",
        text,
    )

    if match:
        month_name, day, year = match.groups()
        month = MONTHS.get(month_name[:3])

        if month:
            return make_date(year, month, day)

    match = re.fullmatch(
        r"(\d{1,2})[\s/-]*([A-Z]{3,9})"
        r"[\s,/-]*(\d{2}|\d{4})",
        text,
    )

    if match:
        day, month_name, year = match.groups()
        month = MONTHS.get(month_name[:3])

        if month:
            return make_date(year, month, day)

    return None


def normalize_field(field_name, value):
    if field_name in IDENTIFIER_FIELDS:
        return normalize_identifier(value)

    if field_name in AMOUNT_FIELDS:
        return normalize_amount(value)

    if field_name in DATE_FIELDS:
        return normalize_date(value)

    raise ValueError(f"Unsupported field: {field_name}")


def comparison_text(field_name, value):
    normalized = normalize_field(field_name, value)

    if normalized is not None:
        return normalized

    fallback = clean_text(value).casefold()

    return fallback or None
