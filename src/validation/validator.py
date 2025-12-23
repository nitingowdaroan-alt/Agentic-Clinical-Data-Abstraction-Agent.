"""Clinical data validation with self-correction loop."""

import logging
from dataclasses import dataclass, field
from typing import Any

from ..schemas import SchemaValidator, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    """A single validation issue."""
    field_path: str
    issue_type: str  # 'error', 'warning', 'conflict'
    message: str
    suggested_fix: str | None = None
    can_auto_fix: bool = False


@dataclass
class ValidationReport:
    """Complete validation report."""
    is_valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    auto_fixed: list[str] = field(default_factory=list)
    requires_manual_review: list[str] = field(default_factory=list)
    confidence_score: float = 0.0


class ClinicalValidator:
    """
    Comprehensive validator for clinical data.
    Performs schema validation, consistency checks, and clinical logic validation.
    """

    def __init__(self, strict_mode: bool = False):
        """
        Initialize the clinical validator.

        Args:
            strict_mode: If True, treat warnings as errors
        """
        self.strict_mode = strict_mode
        self.schema_validator = SchemaValidator(strict_mode=strict_mode)

    def validate(self, data: dict[str, Any]) -> ValidationReport:
        """
        Perform comprehensive validation.

        Args:
            data: Clinical data dictionary

        Returns:
            ValidationReport with all issues found
        """
        report = ValidationReport(is_valid=True)

        # Schema validation
        schema_result = self.schema_validator.validate(data)
        self._add_schema_issues(report, schema_result)

        # Clinical logic validation
        self._validate_clinical_logic(data, report)

        # Consistency checks
        self._check_consistency(data, report)

        # Calculate confidence
        report.confidence_score = self._calculate_confidence(data, report)

        # Determine overall validity
        report.is_valid = len([
            i for i in report.issues if i.issue_type == 'error'
        ]) == 0

        return report

    def _add_schema_issues(
        self,
        report: ValidationReport,
        schema_result: ValidationResult
    ) -> None:
        """Add schema validation issues to report."""
        for error in schema_result.errors:
            report.issues.append(ValidationIssue(
                field_path=self._extract_field_path(error),
                issue_type='error',
                message=error,
            ))

        for warning in schema_result.warnings:
            report.issues.append(ValidationIssue(
                field_path=self._extract_field_path(warning),
                issue_type='warning',
                message=warning,
            ))

    def _extract_field_path(self, message: str) -> str:
        """Extract field path from error message."""
        if ':' in message:
            return message.split(':')[0].strip()
        return 'unknown'

    def _validate_clinical_logic(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Validate clinical logic and reasonableness."""
        # Validate vital signs ranges
        self._validate_vitals(data, report)

        # Validate lab result ranges
        self._validate_labs(data, report)

        # Validate medication dosages
        self._validate_medications(data, report)

        # Validate diagnosis consistency
        self._validate_diagnoses(data, report)

    def _validate_vitals(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Validate vital signs are within reasonable ranges."""
        vitals = data.get('vital_signs', [])

        # Normal ranges (approximate)
        ranges = {
            'heart_rate': (40, 200),
            'respiratory_rate': (8, 40),
            'blood_pressure_systolic': (70, 250),
            'blood_pressure_diastolic': (40, 150),
            'temperature': (35, 42),  # Celsius
            'oxygen_saturation': (70, 100),
        }

        for i, vital in enumerate(vitals):
            for field_name, (min_val, max_val) in ranges.items():
                value = vital.get(field_name)
                if value is not None:
                    if value < min_val or value > max_val:
                        report.issues.append(ValidationIssue(
                            field_path=f'vital_signs[{i}].{field_name}',
                            issue_type='warning',
                            message=f'{field_name} value {value} is outside expected range ({min_val}-{max_val})',
                            can_auto_fix=False,
                        ))

            # Check BP consistency
            sys = vital.get('blood_pressure_systolic')
            dia = vital.get('blood_pressure_diastolic')
            if sys and dia and dia >= sys:
                report.issues.append(ValidationIssue(
                    field_path=f'vital_signs[{i}].blood_pressure',
                    issue_type='error',
                    message='Diastolic BP cannot be >= systolic BP',
                ))

    def _validate_labs(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Validate lab results are within reasonable ranges."""
        labs = data.get('lab_results', [])

        # Critical ranges (approximate)
        critical_ranges = {
            'glucose': (20, 700),
            'sodium': (110, 180),
            'potassium': (2.0, 8.0),
            'creatinine': (0.1, 20.0),
            'hemoglobin': (3.0, 25.0),
            'wbc': (0.5, 100.0),
            'platelet': (10, 1000),
        }

        for i, lab in enumerate(labs):
            test_name = lab.get('test_name', '').lower()
            value = lab.get('numeric_value')

            if value is not None:
                for test_key, (min_val, max_val) in critical_ranges.items():
                    if test_key in test_name:
                        if value < min_val or value > max_val:
                            report.issues.append(ValidationIssue(
                                field_path=f'lab_results[{i}].numeric_value',
                                issue_type='warning',
                                message=f'{test_name} value {value} is outside critical range ({min_val}-{max_val})',
                                can_auto_fix=False,
                            ))
                        break

    def _validate_medications(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Validate medication dosages."""
        meds = data.get('medications', [])

        # Common max daily doses (mg)
        max_doses = {
            'metformin': 2550,
            'lisinopril': 80,
            'atorvastatin': 80,
            'amlodipine': 10,
            'omeprazole': 40,
            'aspirin': 4000,
            'acetaminophen': 4000,
            'ibuprofen': 3200,
        }

        for i, med in enumerate(meds):
            med_name = (med.get('name') or '').lower()
            dose_value = med.get('dose_value')
            dose_unit = (med.get('dose_unit') or '').lower()

            if dose_value and dose_unit == 'mg':
                for drug, max_dose in max_doses.items():
                    if drug in med_name:
                        if dose_value > max_dose:
                            report.issues.append(ValidationIssue(
                                field_path=f'medications[{i}].dose_value',
                                issue_type='warning',
                                message=f'{med_name} dose {dose_value}mg exceeds typical max ({max_dose}mg)',
                                can_auto_fix=False,
                            ))
                        break

    def _validate_diagnoses(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Validate diagnosis consistency."""
        diagnoses = data.get('diagnoses', [])

        if not diagnoses:
            return

        # Check for primary diagnosis
        primary_count = sum(1 for d in diagnoses if d.get('is_primary'))
        if primary_count == 0:
            report.issues.append(ValidationIssue(
                field_path='diagnoses',
                issue_type='warning',
                message='No primary diagnosis marked',
                suggested_fix='Mark the first diagnosis as primary',
                can_auto_fix=True,
            ))
        elif primary_count > 1:
            report.issues.append(ValidationIssue(
                field_path='diagnoses',
                issue_type='warning',
                message=f'Multiple primary diagnoses ({primary_count})',
            ))

        # Check ICD-10 code format
        import re
        icd10_pattern = re.compile(r'^[A-TV-Z]\d{2}(\.\d{1,4})?$')

        for i, dx in enumerate(diagnoses):
            code = dx.get('icd10_code')
            if code and not icd10_pattern.match(code.upper()):
                report.issues.append(ValidationIssue(
                    field_path=f'diagnoses[{i}].icd10_code',
                    issue_type='error',
                    message=f'Invalid ICD-10 code format: {code}',
                ))

    def _check_consistency(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Check for internal consistency."""
        # Check date consistency
        self._check_date_consistency(data, report)

        # Check diagnosis-medication consistency
        self._check_diagnosis_medication_consistency(data, report)

    def _check_date_consistency(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Check that dates are consistent."""
        encounter_date = data.get('encounter_date')

        # Check medication dates
        for i, med in enumerate(data.get('medications', [])):
            start = med.get('start_date')
            end = med.get('end_date')

            if start and end and start > end:
                report.issues.append(ValidationIssue(
                    field_path=f'medications[{i}]',
                    issue_type='error',
                    message='Medication start_date is after end_date',
                ))

        # Check procedure dates
        for i, proc in enumerate(data.get('procedures', [])):
            proc_date = proc.get('date_performed')
            if encounter_date and proc_date and proc_date > encounter_date:
                report.issues.append(ValidationIssue(
                    field_path=f'procedures[{i}].date_performed',
                    issue_type='warning',
                    message='Procedure date is after encounter date',
                ))

    def _check_diagnosis_medication_consistency(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> None:
        """Check diagnosis-medication relationships."""
        diagnoses = data.get('diagnoses', [])
        medications = data.get('medications', [])

        # Common diagnosis-medication relationships
        expected_meds = {
            'diabetes': ['metformin', 'insulin', 'glipizide', 'sitagliptin'],
            'hypertension': ['lisinopril', 'amlodipine', 'losartan', 'hydrochlorothiazide'],
            'hyperlipidemia': ['atorvastatin', 'simvastatin', 'rosuvastatin'],
        }

        for condition, med_list in expected_meds.items():
            has_condition = any(
                condition in (d.get('name') or '').lower()
                for d in diagnoses
            )

            if has_condition:
                has_med = any(
                    any(med.lower() in (m.get('name') or '').lower() for med in med_list)
                    for m in medications
                )

                if not has_med:
                    report.issues.append(ValidationIssue(
                        field_path='medications',
                        issue_type='warning',
                        message=f'Patient has {condition} but no typical medications found',
                    ))

    def _calculate_confidence(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> float:
        """Calculate overall confidence score."""
        error_count = len([i for i in report.issues if i.issue_type == 'error'])
        warning_count = len([i for i in report.issues if i.issue_type == 'warning'])

        # Base score
        score = 1.0

        # Deduct for errors and warnings
        score -= error_count * 0.2
        score -= warning_count * 0.05

        # Check data completeness
        required_fields = [
            'demographics.age',
            'demographics.gender',
            'diagnoses',
            'medications',
        ]

        for field_path in required_fields:
            parts = field_path.split('.')
            value = data
            for part in parts:
                if isinstance(value, dict):
                    value = value.get(part)
                else:
                    value = None
                    break

            if value is None or (isinstance(value, list) and len(value) == 0):
                score -= 0.1

        return max(0.0, min(1.0, score))


class ValidationLoop:
    """
    Implements the validation and self-correction loop.
    Attempts to fix validation issues automatically when possible.
    """

    def __init__(
        self,
        validator: ClinicalValidator | None = None,
        max_iterations: int = 3,
    ):
        """
        Initialize the validation loop.

        Args:
            validator: ClinicalValidator instance
            max_iterations: Maximum correction attempts
        """
        self.validator = validator or ClinicalValidator()
        self.max_iterations = max_iterations

    def run(self, data: dict[str, Any]) -> tuple[dict[str, Any], ValidationReport]:
        """
        Run the validation loop with auto-correction.

        Args:
            data: Clinical data to validate

        Returns:
            Tuple of (corrected_data, final_report)
        """
        current_data = data.copy()
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            logger.debug(f"Validation iteration {iteration}")

            report = self.validator.validate(current_data)

            if report.is_valid:
                logger.info(f"Validation passed after {iteration} iterations")
                return current_data, report

            # Attempt auto-fixes
            fixes_applied = self._apply_auto_fixes(current_data, report)

            if not fixes_applied:
                logger.warning("No auto-fixes available, stopping loop")
                break

            report.auto_fixed.extend([f.field_path for f in report.issues if f.can_auto_fix])

        # Final validation
        final_report = self.validator.validate(current_data)
        final_report.requires_manual_review = [
            i.field_path for i in final_report.issues
            if i.issue_type == 'error' and not i.can_auto_fix
        ]

        return current_data, final_report

    def _apply_auto_fixes(
        self,
        data: dict[str, Any],
        report: ValidationReport
    ) -> bool:
        """
        Apply automatic fixes where possible.

        Returns:
            True if any fixes were applied
        """
        fixes_applied = False

        for issue in report.issues:
            if not issue.can_auto_fix:
                continue

            # Handle specific auto-fixable issues
            if 'No primary diagnosis' in issue.message:
                if self._fix_primary_diagnosis(data):
                    fixes_applied = True
                    logger.debug("Auto-fixed: marked first diagnosis as primary")

        return fixes_applied

    def _fix_primary_diagnosis(self, data: dict[str, Any]) -> bool:
        """Mark the first diagnosis as primary."""
        diagnoses = data.get('diagnoses', [])
        if diagnoses and not any(d.get('is_primary') for d in diagnoses):
            diagnoses[0]['is_primary'] = True
            return True
        return False
