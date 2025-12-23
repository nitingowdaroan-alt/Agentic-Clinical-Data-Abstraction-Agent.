"""Gap detection for missing clinical information."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GapAnalysis:
    """Result of gap analysis."""

    missing_fields: list[str] = field(default_factory=list)
    incomplete_fields: list[str] = field(default_factory=list)
    ambiguous_fields: list[str] = field(default_factory=list)
    retrieval_candidates: list[str] = field(default_factory=list)
    confidence_scores: dict[str, float] = field(default_factory=dict)


class GapDetector:
    """
    Detects missing, incomplete, or ambiguous clinical information
    and determines which fields are candidates for retrieval.
    """

    # Fields that are commonly retrievable from other documents
    RETRIEVABLE_FIELDS = {
        "demographics.age": True,
        "demographics.gender": True,
        "demographics.date_of_birth": True,
        "diagnoses": True,
        "medications": True,
        "allergies": True,
        "procedures": True,
        "lab_results": True,
        "vital_signs": True,
        "medical_history.past_medical_history": True,
        "medical_history.past_surgical_history": True,
        "medical_history.family_history": True,
        "assessment_plan": False,  # Usually note-specific
    }

    # Minimum requirements for each section
    SECTION_REQUIREMENTS = {
        "demographics": ["age", "gender"],
        "diagnoses": ["name"],
        "medications": ["name", "dose"],
        "allergies": ["allergen"],
        "lab_results": ["test_name", "value"],
        "vital_signs": [],  # Optional
        "procedures": ["name"],
    }

    def __init__(
        self,
        require_all_demographics: bool = False,
        min_diagnosis_count: int = 0,
    ):
        """
        Initialize the gap detector.

        Args:
            require_all_demographics: Require all demographic fields
            min_diagnosis_count: Minimum number of diagnoses required
        """
        self.require_all_demographics = require_all_demographics
        self.min_diagnosis_count = min_diagnosis_count

    def analyze(self, extracted_data: dict[str, Any]) -> GapAnalysis:
        """
        Analyze extracted data for gaps.

        Args:
            extracted_data: Dictionary of extracted clinical data

        Returns:
            GapAnalysis with detailed findings
        """
        analysis = GapAnalysis()

        # Check demographics
        self._check_demographics(extracted_data, analysis)

        # Check list sections
        self._check_diagnoses(extracted_data, analysis)
        self._check_medications(extracted_data, analysis)
        self._check_allergies(extracted_data, analysis)
        self._check_lab_results(extracted_data, analysis)
        self._check_procedures(extracted_data, analysis)
        self._check_vital_signs(extracted_data, analysis)

        # Check medical history
        self._check_medical_history(extracted_data, analysis)

        # Check assessment and plan
        self._check_assessment_plan(extracted_data, analysis)

        # Determine retrieval candidates
        analysis.retrieval_candidates = [
            field for field in analysis.missing_fields
            if self._is_retrievable(field)
        ]

        # Calculate confidence scores
        analysis.confidence_scores = self._calculate_confidence(
            extracted_data, analysis
        )

        return analysis

    def _check_demographics(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check demographics for completeness."""
        demographics = data.get("demographics", {})

        if not demographics:
            analysis.missing_fields.append("demographics")
            return

        required = ["age", "gender"]
        if self.require_all_demographics:
            required.extend(["date_of_birth", "patient_id"])

        for field in required:
            value = demographics.get(field)
            if value is None:
                analysis.missing_fields.append(f"demographics.{field}")

        # Check for reasonable values
        age = demographics.get("age")
        if age is not None and (age < 0 or age > 150):
            analysis.ambiguous_fields.append("demographics.age")

    def _check_diagnoses(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check diagnoses for completeness."""
        diagnoses = data.get("diagnoses", [])

        if not diagnoses:
            if self.min_diagnosis_count > 0:
                analysis.missing_fields.append("diagnoses")
            return

        if len(diagnoses) < self.min_diagnosis_count:
            analysis.incomplete_fields.append("diagnoses")

        # Check for primary diagnosis
        has_primary = any(d.get("is_primary") for d in diagnoses)
        if not has_primary:
            analysis.incomplete_fields.append("diagnoses.primary")

        # Check individual diagnoses
        for i, dx in enumerate(diagnoses):
            if not dx.get("name"):
                analysis.incomplete_fields.append(f"diagnoses[{i}].name")
            if not dx.get("icd10_code"):
                analysis.incomplete_fields.append(f"diagnoses[{i}].icd10_code")

    def _check_medications(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check medications for completeness."""
        medications = data.get("medications", [])

        # Medications list can be empty if patient is on no medications
        # Check individual medications for completeness
        for i, med in enumerate(medications):
            if not med.get("name"):
                analysis.incomplete_fields.append(f"medications[{i}].name")
            if not med.get("dose"):
                analysis.incomplete_fields.append(f"medications[{i}].dose")
            if not med.get("frequency"):
                analysis.incomplete_fields.append(f"medications[{i}].frequency")

    def _check_allergies(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check allergies for completeness."""
        allergies = data.get("allergies", [])

        # Check individual allergies
        for i, allergy in enumerate(allergies):
            if not allergy.get("allergen"):
                analysis.incomplete_fields.append(f"allergies[{i}].allergen")
            if not allergy.get("reaction"):
                analysis.incomplete_fields.append(f"allergies[{i}].reaction")

    def _check_lab_results(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check lab results for completeness."""
        labs = data.get("lab_results", [])

        for i, lab in enumerate(labs):
            if not lab.get("test_name"):
                analysis.incomplete_fields.append(f"lab_results[{i}].test_name")
            if lab.get("value") is None and lab.get("numeric_value") is None:
                analysis.incomplete_fields.append(f"lab_results[{i}].value")
            if lab.get("numeric_value") is not None and not lab.get("unit"):
                analysis.incomplete_fields.append(f"lab_results[{i}].unit")

    def _check_procedures(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check procedures for completeness."""
        procedures = data.get("procedures", [])

        for i, proc in enumerate(procedures):
            if not proc.get("name"):
                analysis.incomplete_fields.append(f"procedures[{i}].name")
            if not proc.get("date_performed"):
                analysis.incomplete_fields.append(f"procedures[{i}].date_performed")

    def _check_vital_signs(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check vital signs for completeness."""
        vitals = data.get("vital_signs", [])

        if not vitals:
            return

        for i, vital in enumerate(vitals):
            # Core vitals that should typically be present
            core_vitals = [
                "blood_pressure_systolic",
                "heart_rate",
                "temperature",
                "respiratory_rate",
            ]
            for vital_name in core_vitals:
                if vital.get(vital_name) is None:
                    analysis.incomplete_fields.append(f"vital_signs[{i}].{vital_name}")

    def _check_medical_history(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check medical history for completeness."""
        history = data.get("medical_history", {})

        if not history:
            analysis.missing_fields.append("medical_history")
            return

        # PMH is important
        if not history.get("past_medical_history"):
            analysis.incomplete_fields.append("medical_history.past_medical_history")

    def _check_assessment_plan(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> None:
        """Check assessment and plan for completeness."""
        assessment = data.get("assessment_plan", {})

        if not assessment:
            analysis.missing_fields.append("assessment_plan")
            return

        if not assessment.get("assessment") and not assessment.get("clinical_impression"):
            analysis.incomplete_fields.append("assessment_plan.assessment")

        if not assessment.get("plan"):
            analysis.incomplete_fields.append("assessment_plan.plan")

    def _is_retrievable(self, field: str) -> bool:
        """Check if a field can potentially be retrieved from documents."""
        # Check exact match
        if field in self.RETRIEVABLE_FIELDS:
            return self.RETRIEVABLE_FIELDS[field]

        # Check base field
        base_field = field.split(".")[0].split("[")[0]
        return self.RETRIEVABLE_FIELDS.get(base_field, False)

    def _calculate_confidence(
        self,
        data: dict[str, Any],
        analysis: GapAnalysis
    ) -> dict[str, float]:
        """Calculate confidence scores for each section."""
        scores = {}

        # Demographics confidence
        demo = data.get("demographics", {})
        demo_fields = ["age", "gender", "date_of_birth", "patient_id"]
        demo_present = sum(1 for f in demo_fields if demo.get(f) is not None)
        scores["demographics"] = demo_present / len(demo_fields)

        # Diagnoses confidence
        diagnoses = data.get("diagnoses", [])
        if diagnoses:
            complete = sum(
                1 for d in diagnoses
                if d.get("name") and d.get("icd10_code")
            )
            scores["diagnoses"] = complete / len(diagnoses) if diagnoses else 0.0
        else:
            scores["diagnoses"] = 0.0

        # Medications confidence
        meds = data.get("medications", [])
        if meds:
            complete = sum(
                1 for m in meds
                if m.get("name") and m.get("dose") and m.get("frequency")
            )
            scores["medications"] = complete / len(meds) if meds else 1.0
        else:
            scores["medications"] = 1.0  # No medications is valid

        # Overall confidence
        section_weights = {
            "demographics": 0.2,
            "diagnoses": 0.3,
            "medications": 0.2,
            "vital_signs": 0.1,
            "assessment_plan": 0.2,
        }

        total_score = sum(
            scores.get(section, 0.5) * weight
            for section, weight in section_weights.items()
        )
        scores["overall"] = total_score

        return scores

    def get_retrieval_queries(self, analysis: GapAnalysis) -> list[str]:
        """
        Generate retrieval queries for missing fields.

        Args:
            analysis: GapAnalysis result

        Returns:
            List of semantic search queries
        """
        queries = []

        query_templates = {
            "demographics.age": "patient age years old date of birth",
            "demographics.gender": "patient sex gender male female",
            "demographics.date_of_birth": "date of birth DOB birthday",
            "diagnoses": "diagnosis condition disease problem impression",
            "medications": "medication drug prescription therapy treatment",
            "allergies": "allergy allergic reaction sensitivity",
            "lab_results": "laboratory lab test result value",
            "medical_history": "past medical history PMH conditions",
            "medical_history.past_surgical_history": "surgical history surgery operation",
        }

        for field in analysis.retrieval_candidates:
            base_field = field.split("[")[0]  # Remove array index
            if base_field in query_templates:
                queries.append(query_templates[base_field])
            elif "." in base_field:
                parent = base_field.split(".")[0]
                if parent in query_templates:
                    queries.append(query_templates[parent])
            else:
                queries.append(field.replace(".", " ").replace("_", " "))

        return list(set(queries))  # Remove duplicates
