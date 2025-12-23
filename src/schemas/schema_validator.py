"""Schema validation utilities for clinical data."""

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .clinical_summary import ClinicalSummary


@dataclass
class ValidationResult:
    """Result of schema validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    corrected_data: dict[str, Any] | None = None
    missing_required_fields: list[str] = field(default_factory=list)
    type_coercions: list[str] = field(default_factory=list)


class SchemaValidator:
    """Validator for clinical summary data against the defined schema."""

    REQUIRED_SECTIONS = [
        "demographics",
        "diagnoses",
        "medications",
        "allergies",
    ]

    STRONGLY_RECOMMENDED_FIELDS = {
        "demographics": ["age", "gender"],
        "diagnoses": ["name", "is_primary"],
        "medications": ["name", "dose", "frequency"],
        "allergies": ["allergen", "reaction"],
    }

    def __init__(self, strict_mode: bool = False):
        """
        Initialize the schema validator.

        Args:
            strict_mode: If True, treat warnings as errors
        """
        self.strict_mode = strict_mode

    def validate(self, data: dict[str, Any]) -> ValidationResult:
        """
        Validate clinical data against the schema.

        Args:
            data: Dictionary of clinical data to validate

        Returns:
            ValidationResult with validation status and any errors/warnings
        """
        result = ValidationResult(is_valid=True)

        # Try Pydantic validation first
        try:
            validated = ClinicalSummary(**data)
            result.corrected_data = validated.model_dump(mode="json")
        except ValidationError as e:
            result.is_valid = False
            for error in e.errors():
                loc = " -> ".join(str(l) for l in error["loc"])
                result.errors.append(f"{loc}: {error['msg']}")
            return result

        # Check for missing required sections
        for section in self.REQUIRED_SECTIONS:
            if section not in data or data[section] is None:
                result.warnings.append(f"Recommended section '{section}' is missing or empty")

        # Check for recommended fields within sections
        self._check_recommended_fields(data, result)

        # Check for data quality issues
        self._check_data_quality(data, result)

        # Cross-validate related fields
        self._cross_validate(data, result)

        if self.strict_mode and result.warnings:
            result.is_valid = False
            result.errors.extend(result.warnings)

        return result

    def _check_recommended_fields(
        self, data: dict[str, Any], result: ValidationResult
    ) -> None:
        """Check for strongly recommended fields within each section."""
        for section, fields in self.STRONGLY_RECOMMENDED_FIELDS.items():
            section_data = data.get(section)

            if section_data is None:
                continue

            # Handle list sections (diagnoses, medications, allergies)
            if isinstance(section_data, list):
                for i, item in enumerate(section_data):
                    if isinstance(item, dict):
                        for field_name in fields:
                            if field_name not in item or item[field_name] is None:
                                result.warnings.append(
                                    f"{section}[{i}].{field_name} is recommended but missing"
                                )
            # Handle dict sections (demographics)
            elif isinstance(section_data, dict):
                for field_name in fields:
                    if field_name not in section_data or section_data[field_name] is None:
                        result.missing_required_fields.append(f"{section}.{field_name}")
                        result.warnings.append(
                            f"{section}.{field_name} is recommended but missing"
                        )

    def _check_data_quality(self, data: dict[str, Any], result: ValidationResult) -> None:
        """Check for data quality issues."""
        # Check for duplicate diagnoses
        diagnoses = data.get("diagnoses", [])
        if diagnoses:
            diagnosis_names = [d.get("name", "").lower() for d in diagnoses if d.get("name")]
            duplicates = set(n for n in diagnosis_names if diagnosis_names.count(n) > 1)
            if duplicates:
                result.warnings.append(f"Duplicate diagnoses found: {duplicates}")

        # Check for duplicate medications
        medications = data.get("medications", [])
        if medications:
            med_names = [m.get("name", "").lower() for m in medications if m.get("name")]
            duplicates = set(n for n in med_names if med_names.count(n) > 1)
            if duplicates:
                result.warnings.append(f"Duplicate medications found: {duplicates}")

        # Check vital signs for reasonable ranges
        vitals = data.get("vital_signs", [])
        for i, vital in enumerate(vitals):
            if vital.get("heart_rate"):
                hr = vital["heart_rate"]
                if hr < 30 or hr > 250:
                    result.warnings.append(
                        f"vital_signs[{i}].heart_rate ({hr}) is outside normal range"
                    )

            if vital.get("temperature"):
                temp = vital["temperature"]
                # Assuming Celsius
                if temp < 30 or temp > 45:
                    result.warnings.append(
                        f"vital_signs[{i}].temperature ({temp}) is outside normal range"
                    )

        # Check lab results for missing units
        labs = data.get("lab_results", [])
        for i, lab in enumerate(labs):
            if lab.get("numeric_value") is not None and not lab.get("unit"):
                result.warnings.append(
                    f"lab_results[{i}].unit is missing for numeric value"
                )

    def _cross_validate(self, data: dict[str, Any], result: ValidationResult) -> None:
        """Cross-validate related fields for consistency."""
        # Check that primary diagnosis exists if diagnoses are present
        diagnoses = data.get("diagnoses", [])
        if diagnoses:
            has_primary = any(d.get("is_primary") for d in diagnoses)
            if not has_primary:
                result.warnings.append("No primary diagnosis marked among diagnoses")

        # Check medication dates
        medications = data.get("medications", [])
        for i, med in enumerate(medications):
            start = med.get("start_date")
            end = med.get("end_date")
            if start and end and start > end:
                result.errors.append(
                    f"medications[{i}]: start_date ({start}) is after end_date ({end})"
                )
                result.is_valid = False

        # Check procedure dates against encounter date
        encounter_date = data.get("encounter_date")
        if encounter_date:
            procedures = data.get("procedures", [])
            for i, proc in enumerate(procedures):
                proc_date = proc.get("date_performed")
                if proc_date and proc_date > encounter_date:
                    result.warnings.append(
                        f"procedures[{i}].date_performed is after encounter_date"
                    )

    def validate_json_string(self, json_string: str) -> ValidationResult:
        """
        Validate a JSON string against the clinical schema.

        Args:
            json_string: JSON string to validate

        Returns:
            ValidationResult with validation status
        """
        try:
            data = json.loads(json_string)
        except json.JSONDecodeError as e:
            return ValidationResult(
                is_valid=False,
                errors=[f"Invalid JSON: {str(e)}"]
            )

        return self.validate(data)

    def get_schema_json(self) -> str:
        """Get the JSON schema for clinical summary."""
        return json.dumps(ClinicalSummary.model_json_schema(), indent=2)

    def get_required_fields(self) -> list[str]:
        """Get list of all required fields in the schema."""
        schema = ClinicalSummary.model_json_schema()
        required = schema.get("required", [])

        # Also include nested required fields
        for prop_name, prop_def in schema.get("properties", {}).items():
            if "$ref" in prop_def:
                # This is a reference to another model
                ref_name = prop_def["$ref"].split("/")[-1]
                if ref_name in schema.get("$defs", {}):
                    nested_required = schema["$defs"][ref_name].get("required", [])
                    for nr in nested_required:
                        required.append(f"{prop_name}.{nr}")

        return required
