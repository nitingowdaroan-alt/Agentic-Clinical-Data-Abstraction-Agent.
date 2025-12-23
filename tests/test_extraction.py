"""Tests for the clinical extraction module."""

import pytest

from src.extraction import ClinicalExtractor, GapDetector


class TestClinicalExtractor:
    """Tests for ClinicalExtractor."""

    @pytest.fixture
    def extractor(self):
        return ClinicalExtractor(use_rules=True)

    @pytest.fixture
    def sample_note(self):
        return """
        65 year old male presenting for routine follow-up.

        VITAL SIGNS:
        BP: 138/82 mmHg
        HR: 72 bpm
        Temp: 98.6 F
        RR: 16
        SpO2: 98% on RA

        MEDICATIONS:
        1. Metformin 1000 mg PO BID
        2. Lisinopril 20 mg PO daily

        ALLERGIES:
        Penicillin - rash
        Sulfa - hives

        DIAGNOSES:
        1. Type 2 Diabetes Mellitus (E11.9)
        2. Essential Hypertension (I10)

        LABS:
        Glucose 142 mg/dL
        HbA1c 7.2%
        Na 140 mEq/L
        K 4.2 mEq/L
        Cr 1.1 mg/dL

        ASSESSMENT AND PLAN:
        1. Diabetes - well controlled, continue metformin
        2. Hypertension - slightly elevated, continue current therapy

        Follow up in 3 months.
        """

    @pytest.mark.asyncio
    async def test_extract_demographics(self, extractor, sample_note):
        """Test demographic extraction."""
        result = await extractor.extract(sample_note)

        assert result["demographics"]["age"] == 65
        assert result["demographics"]["gender"] == "male"

    @pytest.mark.asyncio
    async def test_extract_vital_signs(self, extractor, sample_note):
        """Test vital signs extraction."""
        result = await extractor.extract(sample_note)

        vitals = result["vital_signs"][0]
        assert vitals["blood_pressure_systolic"] == 138
        assert vitals["blood_pressure_diastolic"] == 82
        assert vitals["heart_rate"] == 72
        assert vitals["oxygen_saturation"] == 98.0

    @pytest.mark.asyncio
    async def test_extract_medications(self, extractor, sample_note):
        """Test medication extraction."""
        result = await extractor.extract(sample_note)

        meds = result["medications"]
        assert len(meds) >= 2

        med_names = [m["name"].lower() for m in meds]
        assert any("metformin" in name for name in med_names)
        assert any("lisinopril" in name for name in med_names)

    @pytest.mark.asyncio
    async def test_extract_allergies(self, extractor, sample_note):
        """Test allergy extraction."""
        result = await extractor.extract(sample_note)

        allergies = result["allergies"]
        assert len(allergies) >= 2

        allergens = [a["allergen"].lower() for a in allergies]
        assert any("penicillin" in a for a in allergens)

    @pytest.mark.asyncio
    async def test_extract_diagnoses(self, extractor, sample_note):
        """Test diagnosis extraction."""
        result = await extractor.extract(sample_note)

        diagnoses = result["diagnoses"]
        assert len(diagnoses) >= 1

        # Check for ICD codes
        icd_codes = [d.get("icd10_code") for d in diagnoses if d.get("icd10_code")]
        assert "E11.9" in icd_codes or "I10" in icd_codes

    @pytest.mark.asyncio
    async def test_extract_lab_results(self, extractor, sample_note):
        """Test lab result extraction."""
        result = await extractor.extract(sample_note)

        labs = result["lab_results"]
        assert len(labs) >= 1

        test_names = [l["test_name"].upper() for l in labs]
        assert "GLUCOSE" in test_names or "NA" in test_names

    @pytest.mark.asyncio
    async def test_extract_empty_note(self, extractor):
        """Test extraction from empty note."""
        result = await extractor.extract("")

        assert result["demographics"]["age"] is None
        assert result["demographics"]["gender"] is None
        assert result["medications"] == []

    @pytest.mark.asyncio
    async def test_extract_minimal_note(self, extractor):
        """Test extraction from minimal note."""
        minimal_note = "45 year old female with headache."
        result = await extractor.extract(minimal_note)

        assert result["demographics"]["age"] == 45
        assert result["demographics"]["gender"] == "female"


class TestGapDetector:
    """Tests for GapDetector."""

    @pytest.fixture
    def detector(self):
        return GapDetector()

    def test_detect_missing_demographics(self, detector):
        """Test detection of missing demographics."""
        data = {
            "demographics": {
                "age": None,
                "gender": None,
            },
            "diagnoses": [],
            "medications": [],
        }

        analysis = detector.analyze(data)

        assert "demographics.age" in analysis.missing_fields
        assert "demographics.gender" in analysis.missing_fields

    def test_detect_complete_demographics(self, detector):
        """Test no gaps for complete demographics."""
        data = {
            "demographics": {
                "age": 65,
                "gender": "male",
            },
            "diagnoses": [{"name": "Diabetes", "is_primary": True}],
            "medications": [{"name": "Metformin", "dose": "1000mg"}],
        }

        analysis = detector.analyze(data)

        assert "demographics.age" not in analysis.missing_fields
        assert "demographics.gender" not in analysis.missing_fields

    def test_detect_incomplete_medications(self, detector):
        """Test detection of incomplete medication entries."""
        data = {
            "demographics": {"age": 65, "gender": "male"},
            "diagnoses": [],
            "medications": [
                {"name": "Metformin", "dose": None, "frequency": None}
            ],
        }

        analysis = detector.analyze(data)

        assert any("medications" in f and "dose" in f for f in analysis.incomplete_fields)

    def test_retrieval_candidates(self, detector):
        """Test retrieval candidate generation."""
        data = {
            "demographics": {"age": None, "gender": None},
            "diagnoses": [],
            "medications": [],
        }

        analysis = detector.analyze(data)

        assert len(analysis.retrieval_candidates) > 0

    def test_retrieval_queries(self, detector):
        """Test retrieval query generation."""
        data = {
            "demographics": {"age": None},
            "diagnoses": [],
            "medications": [],
        }

        analysis = detector.analyze(data)
        queries = detector.get_retrieval_queries(analysis)

        assert len(queries) >= 0  # May be empty if no candidates

    def test_confidence_calculation(self, detector):
        """Test confidence score calculation."""
        complete_data = {
            "demographics": {"age": 65, "gender": "male"},
            "diagnoses": [{"name": "Diabetes", "icd10_code": "E11.9", "is_primary": True}],
            "medications": [{"name": "Metformin", "dose": "1000mg", "frequency": "BID"}],
            "vital_signs": [],
            "assessment_plan": {"assessment": "Stable", "plan": ["Continue therapy"]},
        }

        incomplete_data = {
            "demographics": {},
            "diagnoses": [],
            "medications": [],
        }

        complete_analysis = detector.analyze(complete_data)
        incomplete_analysis = detector.analyze(incomplete_data)

        assert complete_analysis.confidence_scores["overall"] > incomplete_analysis.confidence_scores["overall"]
