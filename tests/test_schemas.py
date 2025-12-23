"""Tests for clinical data schemas."""

import pytest
from pydantic import ValidationError

from src.schemas import (
    ClinicalSummary,
    Demographics,
    Diagnosis,
    Medication,
    Allergy,
    LabResult,
    VitalSigns,
)


class TestDemographics:
    """Tests for Demographics model."""

    def test_valid_demographics(self):
        """Test valid demographics."""
        demo = Demographics(
            age=65,
            gender="male",
            patient_id="12345",
        )

        assert demo.age == 65
        assert demo.gender.value == "male"

    def test_age_validation(self):
        """Test age range validation."""
        with pytest.raises(ValidationError):
            Demographics(age=200)  # Too old

        with pytest.raises(ValidationError):
            Demographics(age=-1)  # Negative

    def test_gender_enum(self):
        """Test gender enum validation."""
        demo = Demographics(gender="female")
        assert demo.gender.value == "female"

        demo = Demographics(gender="other")
        assert demo.gender.value == "other"

    def test_date_parsing(self):
        """Test date of birth parsing."""
        demo = Demographics(date_of_birth="1958-03-15")

        assert demo.date_of_birth.year == 1958
        assert demo.date_of_birth.month == 3
        assert demo.date_of_birth.day == 15


class TestDiagnosis:
    """Tests for Diagnosis model."""

    def test_valid_diagnosis(self):
        """Test valid diagnosis."""
        dx = Diagnosis(
            name="Type 2 Diabetes Mellitus",
            icd10_code="E11.9",
            status="active",
            is_primary=True,
        )

        assert dx.name == "Type 2 Diabetes Mellitus"
        assert dx.icd10_code == "E11.9"
        assert dx.is_primary is True

    def test_diagnosis_status_enum(self):
        """Test diagnosis status enum."""
        dx = Diagnosis(name="Test", status="chronic")
        assert dx.status.value == "chronic"

        dx = Diagnosis(name="Test", status="resolved")
        assert dx.status.value == "resolved"

    def test_minimal_diagnosis(self):
        """Test minimal diagnosis (only name required)."""
        dx = Diagnosis(name="Diabetes")

        assert dx.name == "Diabetes"
        assert dx.icd10_code is None
        assert dx.is_primary is False


class TestMedication:
    """Tests for Medication model."""

    def test_valid_medication(self):
        """Test valid medication."""
        med = Medication(
            name="Metformin",
            dose="1000 mg",
            route="oral",
            frequency="twice daily",
        )

        assert med.name == "Metformin"
        assert med.dose == "1000 mg"
        assert med.route.value == "oral"
        assert med.frequency.value == "twice daily"

    def test_medication_routes(self):
        """Test medication route enum."""
        routes = ["oral", "intravenous", "intramuscular", "subcutaneous"]

        for route in routes:
            med = Medication(name="Test", route=route)
            assert med.route.value == route

    def test_medication_frequencies(self):
        """Test medication frequency enum."""
        frequencies = ["once daily", "twice daily", "as needed"]

        for freq in frequencies:
            med = Medication(name="Test", frequency=freq)
            assert med.frequency.value == freq


class TestAllergy:
    """Tests for Allergy model."""

    def test_valid_allergy(self):
        """Test valid allergy."""
        allergy = Allergy(
            allergen="Penicillin",
            reaction="rash",
            severity="moderate",
            allergy_type="drug",
        )

        assert allergy.allergen == "Penicillin"
        assert allergy.reaction == "rash"
        assert allergy.severity.value == "moderate"
        assert allergy.allergy_type.value == "drug"

    def test_allergy_severity_enum(self):
        """Test allergy severity enum."""
        severities = ["mild", "moderate", "severe", "life-threatening"]

        for sev in severities:
            allergy = Allergy(allergen="Test", severity=sev)
            assert allergy.severity.value == sev


class TestLabResult:
    """Tests for LabResult model."""

    def test_valid_lab_result(self):
        """Test valid lab result."""
        lab = LabResult(
            test_name="Glucose",
            value="142",
            numeric_value=142.0,
            unit="mg/dL",
            is_abnormal=True,
            abnormal_flag="H",
        )

        assert lab.test_name == "Glucose"
        assert lab.numeric_value == 142.0
        assert lab.unit == "mg/dL"
        assert lab.is_abnormal is True

    def test_lab_with_reference_range(self):
        """Test lab with reference range."""
        lab = LabResult(
            test_name="Glucose",
            numeric_value=142.0,
            unit="mg/dL",
            reference_range="70-100",
            reference_low=70.0,
            reference_high=100.0,
        )

        assert lab.reference_low == 70.0
        assert lab.reference_high == 100.0


class TestVitalSigns:
    """Tests for VitalSigns model."""

    def test_valid_vital_signs(self):
        """Test valid vital signs."""
        vitals = VitalSigns(
            heart_rate=72,
            blood_pressure_systolic=120,
            blood_pressure_diastolic=80,
            temperature=37.0,
            respiratory_rate=16,
            oxygen_saturation=98.0,
        )

        assert vitals.heart_rate == 72
        assert vitals.blood_pressure_systolic == 120
        assert vitals.blood_pressure_diastolic == 80

    def test_vital_signs_validation(self):
        """Test vital signs range validation."""
        with pytest.raises(ValidationError):
            VitalSigns(heart_rate=400)  # Too high

        with pytest.raises(ValidationError):
            VitalSigns(oxygen_saturation=150)  # Over 100%

    def test_vital_signs_with_weight_height(self):
        """Test vital signs with weight and height."""
        vitals = VitalSigns(
            weight=70.0,
            weight_unit="kg",
            height=175.0,
            height_unit="cm",
            bmi=22.9,
        )

        assert vitals.weight == 70.0
        assert vitals.height == 175.0


class TestClinicalSummary:
    """Tests for ClinicalSummary model."""

    def test_minimal_clinical_summary(self):
        """Test minimal clinical summary."""
        summary = ClinicalSummary()

        assert summary.demographics is not None
        assert summary.diagnoses == []
        assert summary.medications == []

    def test_complete_clinical_summary(self):
        """Test complete clinical summary."""
        summary = ClinicalSummary(
            document_id="DOC-001",
            document_type="progress_note",
            demographics=Demographics(age=65, gender="male"),
            diagnoses=[
                Diagnosis(name="Diabetes", icd10_code="E11.9", is_primary=True)
            ],
            medications=[
                Medication(name="Metformin", dose="1000mg")
            ],
            allergies=[
                Allergy(allergen="Penicillin", reaction="rash")
            ],
        )

        assert summary.document_id == "DOC-001"
        assert len(summary.diagnoses) == 1
        assert len(summary.medications) == 1
        assert len(summary.allergies) == 1

    def test_clinical_summary_serialization(self):
        """Test clinical summary JSON serialization."""
        summary = ClinicalSummary(
            demographics=Demographics(age=65, gender="male"),
            diagnoses=[Diagnosis(name="Diabetes", is_primary=True)],
        )

        json_data = summary.model_dump(mode="json")

        assert json_data["demographics"]["age"] == 65
        assert json_data["diagnoses"][0]["name"] == "Diabetes"

    def test_clinical_summary_metadata(self):
        """Test clinical summary with metadata fields."""
        summary = ClinicalSummary(
            extraction_confidence=0.92,
            missing_fields=["demographics.date_of_birth"],
            data_quality_flags=["missing_primary_diagnosis"],
            source_documents=["DOC-001", "DOC-002"],
        )

        assert summary.extraction_confidence == 0.92
        assert len(summary.missing_fields) == 1
        assert len(summary.source_documents) == 2
