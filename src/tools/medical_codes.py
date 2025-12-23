"""Medical code mapping tool for ICD-10, SNOMED, CPT, etc."""

import re
from typing import Any

from rapidfuzz import fuzz, process


class MedicalCodeMapper:
    """
    Maps clinical terms to standardized medical codes.
    Supports ICD-10, SNOMED CT, CPT, LOINC, and RxNorm.
    """

    # Common ICD-10 codes lookup (subset for demonstration)
    ICD10_CODES = {
        # Diabetes
        "type 2 diabetes": "E11.9",
        "type 2 diabetes mellitus": "E11.9",
        "diabetes mellitus type 2": "E11.9",
        "type 1 diabetes": "E10.9",
        "diabetes mellitus type 1": "E10.9",
        "diabetic neuropathy": "E11.40",
        "diabetic retinopathy": "E11.319",
        "diabetic nephropathy": "E11.21",
        # Hypertension
        "hypertension": "I10",
        "essential hypertension": "I10",
        "high blood pressure": "I10",
        "hypertensive heart disease": "I11.9",
        # Cardiovascular
        "coronary artery disease": "I25.10",
        "cad": "I25.10",
        "myocardial infarction": "I21.9",
        "heart failure": "I50.9",
        "congestive heart failure": "I50.9",
        "chf": "I50.9",
        "atrial fibrillation": "I48.91",
        "afib": "I48.91",
        # Respiratory
        "copd": "J44.9",
        "chronic obstructive pulmonary disease": "J44.9",
        "asthma": "J45.909",
        "pneumonia": "J18.9",
        # Renal
        "chronic kidney disease": "N18.9",
        "ckd": "N18.9",
        "acute kidney injury": "N17.9",
        "aki": "N17.9",
        # Mental health
        "depression": "F32.9",
        "major depressive disorder": "F33.9",
        "anxiety": "F41.9",
        "generalized anxiety disorder": "F41.1",
        # Other common
        "obesity": "E66.9",
        "hyperlipidemia": "E78.5",
        "hypothyroidism": "E03.9",
        "gerd": "K21.0",
        "gastroesophageal reflux disease": "K21.0",
        "osteoarthritis": "M19.90",
        "rheumatoid arthritis": "M06.9",
        "anemia": "D64.9",
    }

    # Common LOINC codes for lab tests
    LOINC_CODES = {
        "glucose": "2345-7",
        "blood glucose": "2345-7",
        "fasting glucose": "1558-6",
        "hemoglobin a1c": "4548-4",
        "hba1c": "4548-4",
        "a1c": "4548-4",
        "creatinine": "2160-0",
        "bun": "3094-0",
        "blood urea nitrogen": "3094-0",
        "sodium": "2951-2",
        "potassium": "2823-3",
        "chloride": "2075-0",
        "co2": "2028-9",
        "bicarbonate": "2028-9",
        "wbc": "6690-2",
        "white blood cell": "6690-2",
        "rbc": "789-8",
        "red blood cell": "789-8",
        "hemoglobin": "718-7",
        "hgb": "718-7",
        "hematocrit": "4544-3",
        "hct": "4544-3",
        "platelet": "777-3",
        "plt": "777-3",
        "tsh": "3016-3",
        "t4": "3026-2",
        "inr": "6301-6",
        "pt": "5902-2",
        "ptt": "3173-2",
        "cholesterol": "2093-3",
        "total cholesterol": "2093-3",
        "ldl": "2089-1",
        "hdl": "2085-9",
        "triglycerides": "2571-8",
    }

    # Common CPT procedure codes
    CPT_CODES = {
        "chest x-ray": "71046",
        "cxr": "71046",
        "ecg": "93000",
        "ekg": "93000",
        "electrocardiogram": "93000",
        "echocardiogram": "93306",
        "echo": "93306",
        "ct scan": "70450",
        "mri": "70551",
        "colonoscopy": "45378",
        "upper endoscopy": "43239",
        "egd": "43239",
        "cardiac catheterization": "93451",
        "cath": "93451",
    }

    def __init__(self, fuzzy_threshold: int = 80):
        """
        Initialize the medical code mapper.

        Args:
            fuzzy_threshold: Minimum fuzzy match score (0-100)
        """
        self.fuzzy_threshold = fuzzy_threshold

    def map_codes(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Map medical codes for all relevant fields in clinical data.

        Args:
            data: Clinical data dictionary

        Returns:
            Data with added medical codes
        """
        result = data.copy()

        # Map diagnosis codes
        if "diagnoses" in result:
            result["diagnoses"] = [
                self._map_diagnosis(dx) for dx in result["diagnoses"]
            ]

        # Map lab result codes
        if "lab_results" in result:
            result["lab_results"] = [
                self._map_lab(lab) for lab in result["lab_results"]
            ]

        # Map procedure codes
        if "procedures" in result:
            result["procedures"] = [
                self._map_procedure(proc) for proc in result["procedures"]
            ]

        return result

    def _map_diagnosis(self, diagnosis: dict[str, Any]) -> dict[str, Any]:
        """Map ICD-10 code for a diagnosis."""
        result = diagnosis.copy()

        if result.get("icd10_code"):
            return result

        name = result.get("name", "")
        if not name:
            return result

        icd10 = self.get_icd10_code(name)
        if icd10:
            result["icd10_code"] = icd10

        return result

    def _map_lab(self, lab: dict[str, Any]) -> dict[str, Any]:
        """Map LOINC code for a lab result."""
        result = lab.copy()

        if result.get("loinc_code"):
            return result

        name = result.get("test_name", "")
        if not name:
            return result

        loinc = self.get_loinc_code(name)
        if loinc:
            result["loinc_code"] = loinc

        return result

    def _map_procedure(self, procedure: dict[str, Any]) -> dict[str, Any]:
        """Map CPT code for a procedure."""
        result = procedure.copy()

        if result.get("cpt_code"):
            return result

        name = result.get("name", "")
        if not name:
            return result

        cpt = self.get_cpt_code(name)
        if cpt:
            result["cpt_code"] = cpt

        return result

    def get_icd10_code(self, diagnosis: str) -> str | None:
        """
        Get ICD-10 code for a diagnosis.

        Args:
            diagnosis: Diagnosis text

        Returns:
            ICD-10 code or None
        """
        diagnosis_lower = diagnosis.lower().strip()

        # Direct lookup
        if diagnosis_lower in self.ICD10_CODES:
            return self.ICD10_CODES[diagnosis_lower]

        # Fuzzy matching
        match = process.extractOne(
            diagnosis_lower,
            self.ICD10_CODES.keys(),
            scorer=fuzz.token_sort_ratio,
        )

        if match and match[1] >= self.fuzzy_threshold:
            return self.ICD10_CODES[match[0]]

        return None

    def get_loinc_code(self, test_name: str) -> str | None:
        """
        Get LOINC code for a lab test.

        Args:
            test_name: Lab test name

        Returns:
            LOINC code or None
        """
        test_lower = test_name.lower().strip()

        # Direct lookup
        if test_lower in self.LOINC_CODES:
            return self.LOINC_CODES[test_lower]

        # Fuzzy matching
        match = process.extractOne(
            test_lower,
            self.LOINC_CODES.keys(),
            scorer=fuzz.token_sort_ratio,
        )

        if match and match[1] >= self.fuzzy_threshold:
            return self.LOINC_CODES[match[0]]

        return None

    def get_cpt_code(self, procedure: str) -> str | None:
        """
        Get CPT code for a procedure.

        Args:
            procedure: Procedure name

        Returns:
            CPT code or None
        """
        proc_lower = procedure.lower().strip()

        # Direct lookup
        if proc_lower in self.CPT_CODES:
            return self.CPT_CODES[proc_lower]

        # Fuzzy matching
        match = process.extractOne(
            proc_lower,
            self.CPT_CODES.keys(),
            scorer=fuzz.token_sort_ratio,
        )

        if match and match[1] >= self.fuzzy_threshold:
            return self.CPT_CODES[match[0]]

        return None

    def validate_icd10_code(self, code: str) -> bool:
        """
        Validate ICD-10 code format.

        Args:
            code: ICD-10 code

        Returns:
            True if valid format
        """
        # ICD-10 format: Letter followed by 2 digits, optionally
        # followed by a decimal and up to 4 more characters
        pattern = r"^[A-TV-Z]\d{2}(\.\d{1,4})?$"
        return bool(re.match(pattern, code.upper()))

    def validate_cpt_code(self, code: str) -> bool:
        """
        Validate CPT code format.

        Args:
            code: CPT code

        Returns:
            True if valid format
        """
        # CPT format: 5 digits
        return bool(re.match(r"^\d{5}$", code))

    def validate_loinc_code(self, code: str) -> bool:
        """
        Validate LOINC code format.

        Args:
            code: LOINC code

        Returns:
            True if valid format
        """
        # LOINC format: digits, dash, single check digit
        return bool(re.match(r"^\d+-\d$", code))

    def search_codes(
        self,
        query: str,
        code_type: str = "icd10",
        limit: int = 5
    ) -> list[dict[str, str]]:
        """
        Search for matching codes.

        Args:
            query: Search query
            code_type: Type of code (icd10, loinc, cpt)
            limit: Maximum number of results

        Returns:
            List of matching codes with descriptions
        """
        code_dict = {
            "icd10": self.ICD10_CODES,
            "loinc": self.LOINC_CODES,
            "cpt": self.CPT_CODES,
        }.get(code_type.lower(), self.ICD10_CODES)

        matches = process.extract(
            query.lower(),
            code_dict.keys(),
            scorer=fuzz.token_sort_ratio,
            limit=limit,
        )

        results = []
        for match in matches:
            if match[1] >= self.fuzzy_threshold / 2:
                results.append({
                    "description": match[0],
                    "code": code_dict[match[0]],
                    "score": match[1],
                })

        return results
