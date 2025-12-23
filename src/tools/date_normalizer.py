"""Date normalization tool for clinical data."""

import re
from datetime import date, datetime
from typing import Any

from dateutil import parser as date_parser


class DateNormalizer:
    """
    Normalizes dates to ISO-8601 format (YYYY-MM-DD).
    Handles various date formats commonly found in clinical notes.
    """

    # Common date patterns
    PATTERNS = [
        # MM/DD/YYYY or MM-DD-YYYY
        (r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})", "{2}-{0:02d}-{1:02d}"),
        # YYYY/MM/DD or YYYY-MM-DD
        (r"(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})", "{0}-{1:02d}-{2:02d}"),
        # Month DD, YYYY
        (r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", None),  # Use dateutil
        # DD Month YYYY
        (r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", None),  # Use dateutil
    ]

    # Fields that contain dates
    DATE_FIELDS = [
        "date_of_birth",
        "onset_date",
        "diagnosed_date",
        "start_date",
        "end_date",
        "date_performed",
        "encounter_date",
        "collection_datetime",
        "result_datetime",
        "measurement_datetime",
        "created_datetime",
    ]

    def __init__(self, default_century: int = 2000):
        """
        Initialize the date normalizer.

        Args:
            default_century: Century to use for 2-digit years
        """
        self.default_century = default_century

    def normalize(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Normalize all dates in clinical data.

        Args:
            data: Clinical data dictionary

        Returns:
            Data with normalized dates
        """
        return self._normalize_recursive(data)

    def _normalize_recursive(self, obj: Any) -> Any:
        """Recursively normalize dates in nested structure."""
        if isinstance(obj, dict):
            result = {}
            for key, value in obj.items():
                if key in self.DATE_FIELDS and isinstance(value, str):
                    result[key] = self.normalize_date(value)
                elif key.endswith("_date") or key.endswith("_datetime"):
                    if isinstance(value, str):
                        result[key] = self.normalize_date(value)
                    else:
                        result[key] = value
                else:
                    result[key] = self._normalize_recursive(value)
            return result
        elif isinstance(obj, list):
            return [self._normalize_recursive(item) for item in obj]
        else:
            return obj

    def normalize_date(self, date_string: str) -> str | None:
        """
        Normalize a date string to ISO-8601 format.

        Args:
            date_string: Date string in various formats

        Returns:
            ISO-8601 formatted date string (YYYY-MM-DD) or None
        """
        if not date_string:
            return None

        date_string = date_string.strip()

        # Check if already in ISO format
        if re.match(r"^\d{4}-\d{2}-\d{2}$", date_string):
            return date_string

        # Try pattern matching first
        for pattern, format_str in self.PATTERNS:
            match = re.match(pattern, date_string)
            if match:
                groups = match.groups()
                if format_str:
                    try:
                        # Convert groups to integers
                        nums = [int(g) for g in groups]
                        return format_str.format(*nums)
                    except (ValueError, IndexError):
                        continue

        # Fall back to dateutil parser
        try:
            parsed = date_parser.parse(date_string, fuzzy=True)
            return parsed.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass

        # Handle 2-digit years
        match = re.match(r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2})$", date_string)
        if match:
            month, day, year = map(int, match.groups())
            if year < 100:
                year += self.default_century if year < 50 else 1900
            try:
                d = date(year, month, day)
                return d.isoformat()
            except ValueError:
                pass

        return None

    def normalize_datetime(self, datetime_string: str) -> str | None:
        """
        Normalize a datetime string to ISO-8601 format.

        Args:
            datetime_string: Datetime string

        Returns:
            ISO-8601 formatted datetime string or None
        """
        if not datetime_string:
            return None

        try:
            parsed = date_parser.parse(datetime_string, fuzzy=True)
            return parsed.isoformat()
        except (ValueError, TypeError):
            return None

    def extract_dates(self, text: str) -> list[str]:
        """
        Extract and normalize all dates from text.

        Args:
            text: Text containing dates

        Returns:
            List of ISO-8601 formatted dates
        """
        dates = []

        # Common date patterns in clinical notes
        patterns = [
            r"\d{1,2}/\d{1,2}/\d{2,4}",
            r"\d{1,2}-\d{1,2}-\d{2,4}",
            r"\d{4}-\d{2}-\d{2}",
            r"[A-Za-z]+\s+\d{1,2},?\s+\d{4}",
            r"\d{1,2}\s+[A-Za-z]+\s+\d{4}",
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, text):
                normalized = self.normalize_date(match.group())
                if normalized and normalized not in dates:
                    dates.append(normalized)

        return sorted(dates)

    def compare_dates(
        self, date1: str, date2: str
    ) -> int:
        """
        Compare two dates.

        Args:
            date1: First date string
            date2: Second date string

        Returns:
            -1 if date1 < date2, 0 if equal, 1 if date1 > date2
        """
        norm1 = self.normalize_date(date1)
        norm2 = self.normalize_date(date2)

        if not norm1 or not norm2:
            return 0

        if norm1 < norm2:
            return -1
        elif norm1 > norm2:
            return 1
        else:
            return 0
