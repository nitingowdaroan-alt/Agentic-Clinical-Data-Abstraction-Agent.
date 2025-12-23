"""Tests for the clinical validation module."""

import pytest

from src.validation import ClinicalValidator, ValidationLoop
from src.schemas import SchemaValidator


class TestSchemaValidator:
    """Tests for SchemaValidator."""

    @pytest.fixture
    def validator(self):
        return SchemaValidator()

    def test_validate_complete_data(self, validator):
        """Test validation of complete data."""
        data = {
            "demographics": {
                "age": 65,
                "gender": "male",
            },
            "diagnoses": [
                {
                    "name": "Type 2 Diabetes",
                    "icd10_code": "E11.9",
                    "is_primary": True,
                }
            ],
            "medications": [
                {
                    "name": "Metformin",
                    "dose": "1000mg",
                    "frequency": "twice daily",
                }
            ],
            "allergies": [
                {
                    "allergen": "Penicillin",
                    "reaction": "rash",
                }
            ],
        }

        result = validator.validate(data)

        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_validate_missing_fields(self, validator):
        """Test validation with missing recommended fields."""
        data = {
            "demographics": {},
            "diagnoses": [],
            "medications": [],
        }

        result = validator.validate(data)

        # Should have warnings but still be valid
        assert len(result.warnings) > 0

    def test_validate_invalid_dates(self, validator):
        """Test validation with invalid date ordering."""
        data = {
            "demographics": {"age": 65},
            "medications": [
                {
                    "name": "Metformin",
                    "start_date": "2024-01-15",
                    "end_date": "2023-01-15",  # End before start
                }
            ],
        }

        result = validator.validate(data)

        assert result.is_valid is False
        assert any("start_date" in e for e in result.errors)

    def test_validate_duplicate_entries(self, validator):
        """Test detection of duplicate entries."""
        data = {
            "diagnoses": [
                {"name": "Diabetes"},
                {"name": "Diabetes"},
            ],
        }

        result = validator.validate(data)

        assert any("duplicate" in w.lower() for w in result.warnings)

    def test_get_schema_json(self, validator):
        """Test schema JSON generation."""
        schema = validator.get_schema_json()

        assert "ClinicalSummary" in schema
        assert "demographics" in schema


class TestClinicalValidator:
    """Tests for ClinicalValidator."""

    @pytest.fixture
    def validator(self):
        return ClinicalValidator()

    def test_validate_vital_signs_normal(self, validator):
        """Test validation of normal vital signs."""
        data = {
            "vital_signs": [{
                "heart_rate": 72,
                "blood_pressure_systolic": 120,
                "blood_pressure_diastolic": 80,
                "temperature": 37.0,
                "respiratory_rate": 16,
                "oxygen_saturation": 98,
            }]
        }

        report = validator.validate(data)

        vital_issues = [i for i in report.issues if "vital_signs" in i.field_path]
        assert len(vital_issues) == 0

    def test_validate_vital_signs_abnormal(self, validator):
        """Test validation of abnormal vital signs."""
        data = {
            "vital_signs": [{
                "heart_rate": 250,  # Too high
                "blood_pressure_systolic": 80,
                "blood_pressure_diastolic": 90,  # Diastolic > systolic
            }]
        }

        report = validator.validate(data)

        vital_issues = [i for i in report.issues if "vital_signs" in i.field_path]
        assert len(vital_issues) >= 2

    def test_validate_lab_results_normal(self, validator):
        """Test validation of normal lab results."""
        data = {
            "lab_results": [
                {"test_name": "Glucose", "numeric_value": 100},
                {"test_name": "Sodium", "numeric_value": 140},
            ]
        }

        report = validator.validate(data)

        lab_issues = [i for i in report.issues if "lab_results" in i.field_path]
        assert len(lab_issues) == 0

    def test_validate_lab_results_critical(self, validator):
        """Test validation of critical lab values."""
        data = {
            "lab_results": [
                {"test_name": "Glucose", "numeric_value": 800},  # Critical high
                {"test_name": "Potassium", "numeric_value": 9.0},  # Critical high
            ]
        }

        report = validator.validate(data)

        lab_issues = [i for i in report.issues if "lab_results" in i.field_path]
        assert len(lab_issues) >= 2

    def test_validate_medication_doses(self, validator):
        """Test validation of medication doses."""
        data = {
            "medications": [
                {"name": "Metformin", "dose_value": 5000, "dose_unit": "mg"},  # Too high
            ]
        }

        report = validator.validate(data)

        med_issues = [i for i in report.issues if "medications" in i.field_path]
        assert len(med_issues) >= 1

    def test_validate_no_primary_diagnosis(self, validator):
        """Test detection of missing primary diagnosis."""
        data = {
            "diagnoses": [
                {"name": "Diabetes", "is_primary": False},
                {"name": "Hypertension", "is_primary": False},
            ]
        }

        report = validator.validate(data)

        assert any("primary" in i.message.lower() for i in report.issues)

    def test_validate_diagnosis_medication_consistency(self, validator):
        """Test diagnosis-medication consistency check."""
        data = {
            "diagnoses": [
                {"name": "Type 2 Diabetes", "is_primary": True}
            ],
            "medications": []  # No diabetes medications
        }

        report = validator.validate(data)

        assert any("diabetes" in i.message.lower() for i in report.issues)

    def test_confidence_score_complete_data(self, validator):
        """Test confidence score for complete data."""
        complete_data = {
            "demographics": {"age": 65, "gender": "male"},
            "diagnoses": [{"name": "Diabetes", "icd10_code": "E11.9", "is_primary": True}],
            "medications": [{"name": "Metformin", "dose": "1000mg", "frequency": "BID"}],
        }

        report = validator.validate(complete_data)

        assert report.confidence_score > 0.7

    def test_confidence_score_incomplete_data(self, validator):
        """Test confidence score for incomplete data."""
        incomplete_data = {
            "demographics": {},
            "diagnoses": [],
            "medications": [],
        }

        report = validator.validate(incomplete_data)

        assert report.confidence_score < 0.5


class TestValidationLoop:
    """Tests for ValidationLoop."""

    @pytest.fixture
    def loop(self):
        return ValidationLoop(max_iterations=3)

    def test_auto_fix_primary_diagnosis(self, loop):
        """Test auto-fix of missing primary diagnosis."""
        data = {
            "diagnoses": [
                {"name": "Diabetes", "is_primary": False},
                {"name": "Hypertension", "is_primary": False},
            ]
        }

        corrected_data, report = loop.run(data)

        assert corrected_data["diagnoses"][0]["is_primary"] is True

    def test_validation_loop_converges(self, loop):
        """Test that validation loop converges."""
        data = {
            "demographics": {"age": 65, "gender": "male"},
            "diagnoses": [{"name": "Diabetes", "is_primary": True}],
        }

        corrected_data, report = loop.run(data)

        # Should complete without infinite loop
        assert report is not None

    def test_unfixable_issues_reported(self, loop):
        """Test that unfixable issues are reported for manual review."""
        data = {
            "vital_signs": [{
                "blood_pressure_systolic": 80,
                "blood_pressure_diastolic": 90,  # Invalid: diastolic > systolic
            }]
        }

        _, report = loop.run(data)

        # Should have issues requiring manual review
        assert len(report.requires_manual_review) > 0 or not report.is_valid
