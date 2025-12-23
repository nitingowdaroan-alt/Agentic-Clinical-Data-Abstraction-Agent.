"""Regex-based extraction tool for structured clinical data."""

import re
from typing import Any


class RegexExtractor:
    """
    Extracts structured data from clinical text using regex patterns.
    Provides fallback extraction when LLM is unavailable.
    """

    # Compiled regex patterns for common clinical data
    PATTERNS = {
        # Patient identifiers
        "mrn": re.compile(
            r"(?:MRN|Medical Record|Patient ID)[:\s#]*(\d{6,10})",
            re.IGNORECASE
        ),
        "ssn": re.compile(
            r"\b(\d{3}-\d{2}-\d{4})\b"
        ),

        # Demographics
        "age": re.compile(
            r"(?:(\d{1,3})\s*(?:year|yr|y)[- ]?(?:old|o)|age[:\s]+(\d{1,3})|(\d{1,3})\s*(?:yo|y/o))",
            re.IGNORECASE
        ),
        "gender": re.compile(
            r"\b(male|female|man|woman|gentleman|lady|M|F)\b",
            re.IGNORECASE
        ),
        "dob": re.compile(
            r"(?:DOB|Date of Birth|Birthday)[:\s]*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",
            re.IGNORECASE
        ),

        # Vital signs
        "blood_pressure": re.compile(
            r"(?:BP|blood pressure)[:\s]*(\d{2,3})\s*/\s*(\d{2,3})",
            re.IGNORECASE
        ),
        "heart_rate": re.compile(
            r"(?:HR|heart rate|pulse)[:\s]*(\d{2,3})",
            re.IGNORECASE
        ),
        "temperature": re.compile(
            r"(?:temp|temperature)[:\s]*(\d{2,3}(?:\.\d)?)\s*(?:°)?([FC])?",
            re.IGNORECASE
        ),
        "respiratory_rate": re.compile(
            r"(?:RR|respiratory rate)[:\s]*(\d{1,2})",
            re.IGNORECASE
        ),
        "oxygen_saturation": re.compile(
            r"(?:O2\s*sat|SpO2|oxygen saturation)[:\s]*(\d{2,3})%?",
            re.IGNORECASE
        ),
        "weight": re.compile(
            r"(?:weight|wt)[:\s]*(\d+(?:\.\d+)?)\s*(kg|lb|lbs)?",
            re.IGNORECASE
        ),
        "height": re.compile(
            r"(?:height|ht)[:\s]*(\d+(?:\.\d+)?)\s*(cm|m|ft|in)?",
            re.IGNORECASE
        ),
        "bmi": re.compile(
            r"BMI[:\s]*(\d+(?:\.\d+)?)",
            re.IGNORECASE
        ),

        # Clinical findings
        "icd10": re.compile(
            r"\b([A-TV-Z]\d{2}(?:\.\d{1,4})?)\b"
        ),
        "medication_dose": re.compile(
            r"([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?)",
            re.IGNORECASE
        ),
        "lab_result": re.compile(
            r"(WBC|RBC|Hgb|Hct|Plt|Na|K|Cl|CO2|BUN|Cr|Glucose|HbA1c)[:\s]*(\d+(?:\.\d+)?)\s*([a-zA-Z/%]*)?",
            re.IGNORECASE
        ),

        # Dates
        "date_mdy": re.compile(
            r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})"
        ),
        "date_ymd": re.compile(
            r"(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})"
        ),

        # Sections
        "section_header": re.compile(
            r"^([A-Z][A-Z\s]+):\s*$",
            re.MULTILINE
        ),
    }

    def __init__(self):
        """Initialize the regex extractor."""
        pass

    def extract(
        self,
        text: str,
        patterns: list[str] | None = None
    ) -> dict[str, Any]:
        """
        Extract data using specified or all patterns.

        Args:
            text: Clinical text to extract from
            patterns: Optional list of pattern names to use

        Returns:
            Dictionary of extracted data
        """
        results = {}
        pattern_names = patterns or list(self.PATTERNS.keys())

        for name in pattern_names:
            if name in self.PATTERNS:
                extracted = self._extract_pattern(name, text)
                if extracted is not None:
                    results[name] = extracted

        return results

    def _extract_pattern(self, name: str, text: str) -> Any:
        """Extract data for a specific pattern."""
        pattern = self.PATTERNS[name]
        matches = pattern.findall(text)

        if not matches:
            return None

        # Handle specific patterns
        if name == "age":
            # Age pattern has multiple groups, take first non-empty
            for match in matches:
                for group in match:
                    if group:
                        return int(group)
            return None

        elif name == "gender":
            gender_map = {
                "male": "male", "man": "male", "gentleman": "male", "m": "male",
                "female": "female", "woman": "female", "lady": "female", "f": "female",
            }
            return gender_map.get(matches[0].lower())

        elif name == "blood_pressure":
            systolic, diastolic = matches[0]
            return {
                "systolic": int(systolic),
                "diastolic": int(diastolic),
            }

        elif name in ["heart_rate", "respiratory_rate"]:
            return int(matches[0])

        elif name == "temperature":
            value, unit = matches[0]
            return {
                "value": float(value),
                "unit": unit.upper() if unit else "F",
            }

        elif name == "oxygen_saturation":
            return float(matches[0])

        elif name == "weight":
            value, unit = matches[0]
            return {
                "value": float(value),
                "unit": unit.lower() if unit else "kg",
            }

        elif name == "height":
            value, unit = matches[0]
            return {
                "value": float(value),
                "unit": unit.lower() if unit else "cm",
            }

        elif name == "bmi":
            return float(matches[0])

        elif name == "medication_dose":
            return [
                {
                    "name": m[0].strip(),
                    "dose_value": float(m[1]),
                    "dose_unit": m[2].lower(),
                }
                for m in matches
            ]

        elif name == "lab_result":
            return [
                {
                    "test_name": m[0].upper(),
                    "value": float(m[1]),
                    "unit": m[2] if m[2] else None,
                }
                for m in matches
            ]

        elif name == "icd10":
            return list(set(matches))

        elif name in ["mrn", "ssn", "dob"]:
            return matches[0]

        elif name == "section_header":
            return list(set(matches))

        else:
            return matches

    def extract_sections(self, text: str) -> dict[str, str]:
        """
        Extract text sections based on headers.

        Args:
            text: Clinical document text

        Returns:
            Dictionary mapping section names to content
        """
        sections = {}

        # Common section headers
        header_patterns = [
            "CHIEF COMPLAINT",
            "HISTORY OF PRESENT ILLNESS",
            "HPI",
            "PAST MEDICAL HISTORY",
            "PMH",
            "PAST SURGICAL HISTORY",
            "PSH",
            "MEDICATIONS",
            "ALLERGIES",
            "FAMILY HISTORY",
            "SOCIAL HISTORY",
            "REVIEW OF SYSTEMS",
            "ROS",
            "PHYSICAL EXAMINATION",
            "PHYSICAL EXAM",
            "PE",
            "VITAL SIGNS",
            "VITALS",
            "LABORATORY",
            "LABS",
            "ASSESSMENT",
            "PLAN",
            "ASSESSMENT AND PLAN",
            "A/P",
            "IMPRESSION",
            "DIAGNOSIS",
            "DIAGNOSES",
        ]

        # Build pattern to match any header
        header_regex = re.compile(
            r"(?:^|\n)\s*(" + "|".join(header_patterns) + r")[:\s]*\n?",
            re.IGNORECASE | re.MULTILINE
        )

        # Find all headers and their positions
        headers = []
        for match in header_regex.finditer(text):
            headers.append({
                "name": match.group(1).upper().strip(),
                "start": match.start(),
                "content_start": match.end(),
            })

        # Extract content between headers
        for i, header in enumerate(headers):
            end = headers[i + 1]["start"] if i + 1 < len(headers) else len(text)
            content = text[header["content_start"]:end].strip()
            sections[header["name"]] = content

        return sections

    def extract_list_items(self, text: str) -> list[str]:
        """
        Extract list items from text.

        Args:
            text: Text containing a list

        Returns:
            List of items
        """
        items = []

        # Match various list formats
        patterns = [
            r"^\s*[\-\•\*]\s*(.+)$",  # Bullet points
            r"^\s*\d+[\.)\]]\s*(.+)$",  # Numbered lists
            r"^\s*[a-zA-Z][\.)\]]\s*(.+)$",  # Lettered lists
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            items.extend(matches)

        if not items:
            # Fall back to line splitting
            lines = text.split("\n")
            items = [line.strip() for line in lines if line.strip()]

        return items

    def validate_extracted(self, data: dict[str, Any]) -> dict[str, bool]:
        """
        Validate extracted data for reasonableness.

        Args:
            data: Extracted data dictionary

        Returns:
            Dictionary of validation results
        """
        validations = {}

        if "age" in data:
            age = data["age"]
            validations["age"] = isinstance(age, int) and 0 <= age <= 150

        if "blood_pressure" in data:
            bp = data["blood_pressure"]
            if isinstance(bp, dict):
                sys = bp.get("systolic", 0)
                dia = bp.get("diastolic", 0)
                validations["blood_pressure"] = (
                    50 <= sys <= 300 and 30 <= dia <= 200 and sys > dia
                )

        if "heart_rate" in data:
            hr = data["heart_rate"]
            validations["heart_rate"] = isinstance(hr, int) and 20 <= hr <= 300

        if "temperature" in data:
            temp = data["temperature"]
            if isinstance(temp, dict):
                value = temp.get("value", 0)
                unit = temp.get("unit", "F")
                if unit == "F":
                    validations["temperature"] = 90 <= value <= 110
                else:
                    validations["temperature"] = 32 <= value <= 43

        if "oxygen_saturation" in data:
            spo2 = data["oxygen_saturation"]
            validations["oxygen_saturation"] = 0 <= spo2 <= 100

        if "icd10" in data:
            codes = data["icd10"]
            icd10_pattern = re.compile(r"^[A-TV-Z]\d{2}(\.\d{1,4})?$")
            validations["icd10"] = all(
                icd10_pattern.match(code) for code in codes
            )

        return validations

    def add_pattern(
        self,
        name: str,
        pattern: str,
        flags: int = 0
    ) -> None:
        """
        Add a custom regex pattern.

        Args:
            name: Pattern name
            pattern: Regex pattern string
            flags: Regex flags
        """
        self.PATTERNS[name] = re.compile(pattern, flags)

    def remove_pattern(self, name: str) -> bool:
        """
        Remove a pattern.

        Args:
            name: Pattern name

        Returns:
            True if removed
        """
        if name in self.PATTERNS:
            del self.PATTERNS[name]
            return True
        return False
