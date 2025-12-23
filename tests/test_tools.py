"""Tests for the clinical processing tools."""

import pytest

from src.tools import (
    DateNormalizer,
    UnitConverter,
    MedicalCodeMapper,
    Deduplicator,
    RegexExtractor,
)


class TestDateNormalizer:
    """Tests for DateNormalizer."""

    @pytest.fixture
    def normalizer(self):
        return DateNormalizer()

    def test_normalize_mdy_format(self, normalizer):
        """Test normalization of MM/DD/YYYY format."""
        assert normalizer.normalize_date("01/15/2024") == "2024-01-15"
        assert normalizer.normalize_date("1/5/2024") == "2024-01-05"

    def test_normalize_ymd_format(self, normalizer):
        """Test normalization of YYYY-MM-DD format."""
        assert normalizer.normalize_date("2024-01-15") == "2024-01-15"

    def test_normalize_text_format(self, normalizer):
        """Test normalization of text date format."""
        result = normalizer.normalize_date("January 15, 2024")
        assert result == "2024-01-15"

    def test_normalize_two_digit_year(self, normalizer):
        """Test normalization with 2-digit year."""
        result = normalizer.normalize_date("01/15/24")
        assert result == "2024-01-15"

    def test_normalize_invalid_date(self, normalizer):
        """Test handling of invalid date."""
        result = normalizer.normalize_date("not a date")
        assert result is None

    def test_normalize_clinical_data(self, normalizer):
        """Test normalization of clinical data structure."""
        data = {
            "encounter_date": "01/15/2024",
            "demographics": {
                "date_of_birth": "03/15/1958"
            },
            "medications": [
                {"name": "Metformin", "start_date": "2023-06-01"}
            ]
        }

        result = normalizer.normalize(data)

        assert result["encounter_date"] == "2024-01-15"
        assert result["demographics"]["date_of_birth"] == "1958-03-15"


class TestUnitConverter:
    """Tests for UnitConverter."""

    @pytest.fixture
    def converter(self):
        return UnitConverter()

    def test_convert_fahrenheit_to_celsius(self, converter):
        """Test temperature conversion."""
        result = converter.convert_temperature(98.6, "fahrenheit", "celsius")
        assert abs(result - 37.0) < 0.1

    def test_convert_pounds_to_kg(self, converter):
        """Test weight conversion."""
        result = converter.convert_weight(150, "lb", "kg")
        assert abs(result - 68.04) < 0.1

    def test_convert_inches_to_cm(self, converter):
        """Test height conversion."""
        result = converter.convert_height(70, "in", "cm")
        assert abs(result - 177.8) < 0.1

    def test_feet_inches_to_cm(self, converter):
        """Test feet+inches to cm conversion."""
        result = converter.feet_inches_to_cm(5, 10)
        assert abs(result - 177.8) < 0.1

    def test_parse_dose(self, converter):
        """Test dose parsing."""
        result = converter.parse_dose("500mg")

        assert result["value"] == 500
        assert result["unit"] == "mg"

    def test_convert_clinical_data(self, converter):
        """Test conversion of clinical data structure."""
        data = {
            "vital_signs": [{
                "temperature": 98.6,
                "temperature_unit": "fahrenheit",
                "weight": 150,
                "weight_unit": "lb",
            }]
        }

        result = converter.convert(data)
        vitals = result["vital_signs"][0]

        assert vitals["temperature_unit"] == "celsius"
        assert vitals["weight_unit"] == "kg"


class TestMedicalCodeMapper:
    """Tests for MedicalCodeMapper."""

    @pytest.fixture
    def mapper(self):
        return MedicalCodeMapper()

    def test_map_diabetes_icd10(self, mapper):
        """Test ICD-10 mapping for diabetes."""
        code = mapper.get_icd10_code("Type 2 Diabetes Mellitus")
        assert code == "E11.9"

    def test_map_hypertension_icd10(self, mapper):
        """Test ICD-10 mapping for hypertension."""
        code = mapper.get_icd10_code("Essential Hypertension")
        assert code == "I10"

    def test_map_glucose_loinc(self, mapper):
        """Test LOINC mapping for glucose."""
        code = mapper.get_loinc_code("Glucose")
        assert code == "2345-7"

    def test_map_hba1c_loinc(self, mapper):
        """Test LOINC mapping for HbA1c."""
        code = mapper.get_loinc_code("HbA1c")
        assert code == "4548-4"

    def test_map_ecg_cpt(self, mapper):
        """Test CPT mapping for ECG."""
        code = mapper.get_cpt_code("ECG")
        assert code == "93000"

    def test_fuzzy_match_diagnosis(self, mapper):
        """Test fuzzy matching for diagnosis."""
        code = mapper.get_icd10_code("diabetes type 2")
        assert code == "E11.9"

    def test_validate_icd10_format(self, mapper):
        """Test ICD-10 format validation."""
        assert mapper.validate_icd10_code("E11.9") is True
        assert mapper.validate_icd10_code("I10") is True
        assert mapper.validate_icd10_code("invalid") is False

    def test_map_clinical_data(self, mapper):
        """Test mapping of clinical data structure."""
        data = {
            "diagnoses": [
                {"name": "Type 2 Diabetes", "icd10_code": None}
            ],
            "lab_results": [
                {"test_name": "Glucose", "loinc_code": None}
            ]
        }

        result = mapper.map_codes(data)

        assert result["diagnoses"][0]["icd10_code"] == "E11.9"
        assert result["lab_results"][0]["loinc_code"] == "2345-7"


class TestDeduplicator:
    """Tests for Deduplicator."""

    @pytest.fixture
    def deduplicator(self):
        return Deduplicator(similarity_threshold=85)

    def test_deduplicate_exact_matches(self, deduplicator):
        """Test deduplication of exact matches."""
        items = [
            {"name": "Metformin"},
            {"name": "Metformin"},
            {"name": "Lisinopril"},
        ]

        result = deduplicator.deduplicate_list(items, key_field="name")

        assert len(result) == 2

    def test_deduplicate_similar_strings(self, deduplicator):
        """Test deduplication of similar strings."""
        items = ["Type 2 Diabetes", "Type 2 Diabetes Mellitus", "Hypertension"]

        result = deduplicator.deduplicate_string_list(items)

        assert len(result) == 2

    def test_find_duplicates(self, deduplicator):
        """Test finding duplicate pairs."""
        items = [
            {"name": "Metformin 500mg"},
            {"name": "Lisinopril 20mg"},
            {"name": "Metformin 500 mg"},
        ]

        duplicates = deduplicator.find_duplicates(items, key_field="name")

        assert len(duplicates) == 1
        assert duplicates[0][0] == 0
        assert duplicates[0][1] == 2

    def test_merge_duplicates(self, deduplicator):
        """Test merging duplicate items."""
        items = [
            {"name": "Metformin", "dose": "500mg", "frequency": None},
            {"name": "Metformin 500mg", "dose": None, "frequency": "BID"},
        ]

        result = deduplicator.merge_duplicates(items, key_field="name")

        assert len(result) == 1
        assert result[0]["dose"] is not None
        assert result[0]["frequency"] is not None

    def test_deduplicate_clinical_data(self, deduplicator):
        """Test deduplication of clinical data."""
        data = {
            "diagnoses": [
                {"name": "Type 2 Diabetes"},
                {"name": "Type 2 Diabetes Mellitus"},
            ],
            "medications": [
                {"name": "Metformin"},
                {"name": "Metformin"},
            ],
        }

        result = deduplicator.deduplicate(data)

        assert len(result["diagnoses"]) == 1
        assert len(result["medications"]) == 1


class TestRegexExtractor:
    """Tests for RegexExtractor."""

    @pytest.fixture
    def extractor(self):
        return RegexExtractor()

    def test_extract_age(self, extractor):
        """Test age extraction."""
        text = "65 year old male with diabetes"
        result = extractor.extract(text, ["age"])

        assert result["age"] == 65

    def test_extract_blood_pressure(self, extractor):
        """Test blood pressure extraction."""
        text = "Vital signs: BP 138/82 mmHg"
        result = extractor.extract(text, ["blood_pressure"])

        assert result["blood_pressure"]["systolic"] == 138
        assert result["blood_pressure"]["diastolic"] == 82

    def test_extract_heart_rate(self, extractor):
        """Test heart rate extraction."""
        text = "HR: 72 bpm"
        result = extractor.extract(text, ["heart_rate"])

        assert result["heart_rate"] == 72

    def test_extract_temperature(self, extractor):
        """Test temperature extraction."""
        text = "Temp: 98.6 F"
        result = extractor.extract(text, ["temperature"])

        assert result["temperature"]["value"] == 98.6
        assert result["temperature"]["unit"] == "F"

    def test_extract_icd10_codes(self, extractor):
        """Test ICD-10 code extraction."""
        text = "Diagnosis: Type 2 DM (E11.9), HTN (I10)"
        result = extractor.extract(text, ["icd10"])

        assert "E11.9" in result["icd10"]
        assert "I10" in result["icd10"]

    def test_extract_medications_with_doses(self, extractor):
        """Test medication and dose extraction."""
        text = "Medications: Metformin 1000 mg, Lisinopril 20 mg"
        result = extractor.extract(text, ["medication_dose"])

        assert len(result["medication_dose"]) >= 2

    def test_extract_sections(self, extractor):
        """Test section extraction."""
        text = """
        CHIEF COMPLAINT:
        Diabetes follow-up

        MEDICATIONS:
        Metformin 1000mg

        ASSESSMENT:
        Diabetes well controlled
        """

        sections = extractor.extract_sections(text)

        assert "CHIEF COMPLAINT" in sections
        assert "MEDICATIONS" in sections
        assert "ASSESSMENT" in sections

    def test_validate_extracted_data(self, extractor):
        """Test validation of extracted data."""
        data = {
            "age": 65,
            "blood_pressure": {"systolic": 120, "diastolic": 80},
            "heart_rate": 72,
            "temperature": {"value": 98.6, "unit": "F"},
        }

        validation = extractor.validate_extracted(data)

        assert validation["age"] is True
        assert validation["blood_pressure"] is True
        assert validation["heart_rate"] is True
        assert validation["temperature"] is True
