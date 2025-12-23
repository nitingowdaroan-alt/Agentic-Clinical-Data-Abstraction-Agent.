"""Clinical information extraction from unstructured notes."""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class ClinicalExtractor:
    """
    Extracts clinical information from unstructured notes using
    a combination of LLM-based extraction and rule-based parsing.
    """

    # Extraction prompt template for LLM
    EXTRACTION_PROMPT = """You are a clinical data abstraction expert. Extract all clinical information from the following patient note and return it as a structured JSON object.

IMPORTANT RULES:
1. Only extract information that is explicitly stated in the note
2. Use null for any field where information is not available
3. Use medical reasoning to identify diagnoses, medications, and procedures
4. Standardize medication names to generic names when possible
5. Extract all dates in ISO-8601 format (YYYY-MM-DD)
6. Include units with all measurements

Return a JSON object with these sections:
- demographics: patient age, gender, date of birth
- diagnoses: list of diagnoses with ICD-10 codes if mentioned
- medications: list with name, dose, route, frequency
- allergies: list with allergen and reaction
- procedures: list with name and date
- lab_results: list with test name, value, unit, reference range
- vital_signs: temperature, heart rate, BP, respiratory rate, O2 sat
- medical_history: past medical history, surgical history, family history, social history
- assessment_plan: clinical impression, problem list, plan

PATIENT NOTE:
{clinical_note}

Return ONLY valid JSON, no explanations or markdown."""

    # Regex patterns for rule-based extraction
    PATTERNS = {
        "age": [
            r"(\d{1,3})\s*(?:year|yr|y)[- ]?(?:old|o)",
            r"age[:\s]+(\d{1,3})",
            r"(\d{1,3})\s*(?:yo|y/o)",
        ],
        "gender": [
            r"\b(male|female|man|woman|gentleman|lady)\b",
            r"\b(M|F)\b(?=\s|$|,)",
        ],
        "blood_pressure": [
            r"(?:BP|blood pressure)[:\s]*(\d{2,3})\s*/\s*(\d{2,3})",
            r"(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg|mm\s*Hg)",
        ],
        "heart_rate": [
            r"(?:HR|heart rate|pulse)[:\s]*(\d{2,3})",
            r"(\d{2,3})\s*(?:bpm|beats per minute)",
        ],
        "temperature": [
            r"(?:temp|temperature)[:\s]*(\d{2,3}(?:\.\d)?)\s*(?:°?[FC])?",
            r"(\d{2,3}\.\d)\s*(?:°?[FC])",
        ],
        "respiratory_rate": [
            r"(?:RR|respiratory rate)[:\s]*(\d{1,2})",
            r"(\d{1,2})\s*(?:breaths?/?min)",
        ],
        "oxygen_saturation": [
            r"(?:O2\s*sat|SpO2|oxygen saturation)[:\s]*(\d{2,3})%?",
            r"(\d{2,3})%\s*(?:on|RA|room air)",
        ],
        "weight": [
            r"(?:weight|wt)[:\s]*(\d+(?:\.\d+)?)\s*(kg|lb|lbs|pounds?|kilograms?)?",
        ],
        "height": [
            r"(?:height|ht)[:\s]*(\d+(?:\.\d+)?)\s*(cm|m|ft|feet|inches?|in)?",
            r"(\d)['']?\s*(\d{1,2})[\""]?",  # e.g., 5'10"
        ],
        "icd10": [
            r"\b([A-TV-Z]\d{2}(?:\.\d{1,4})?)\b",
        ],
        "date": [
            r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})",
            r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})",
        ],
    }

    # Common medication patterns
    MEDICATION_PATTERNS = [
        r"([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?)\s*(?:po|oral|iv|im|sc|subq|sq|prn|qd|bid|tid|qid|daily|twice daily|three times daily)?",
    ]

    def __init__(self, llm: Any = None, use_rules: bool = True):
        """
        Initialize the clinical extractor.

        Args:
            llm: Language model for extraction (optional)
            use_rules: Whether to use rule-based extraction as fallback
        """
        self.llm = llm
        self.use_rules = use_rules

    async def extract(self, clinical_note: str) -> dict[str, Any]:
        """
        Extract clinical information from a clinical note.

        Args:
            clinical_note: Raw clinical note text

        Returns:
            Dictionary of extracted clinical data
        """
        logger.info("Starting clinical extraction")

        # Try LLM extraction first if available
        if self.llm is not None:
            try:
                result = await self._extract_with_llm(clinical_note)
                if result:
                    # Augment with rule-based extraction
                    if self.use_rules:
                        rule_based = self._extract_with_rules(clinical_note)
                        result = self._merge_extractions(result, rule_based)
                    return result
            except Exception as e:
                logger.warning(f"LLM extraction failed: {e}, falling back to rules")

        # Fall back to rule-based extraction
        if self.use_rules:
            return self._extract_with_rules(clinical_note)

        return self._empty_result()

    async def _extract_with_llm(self, clinical_note: str) -> dict[str, Any]:
        """Extract using the language model."""
        prompt = self.EXTRACTION_PROMPT.format(clinical_note=clinical_note)

        if hasattr(self.llm, "agenerate"):
            # LangChain-style LLM
            response = await self.llm.agenerate([prompt])
            text = response.generations[0][0].text
        elif hasattr(self.llm, "ainvoke"):
            # LangChain chat model
            response = await self.llm.ainvoke(prompt)
            text = response.content
        elif hasattr(self.llm, "chat"):
            # OpenAI-style client
            response = await self.llm.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content
        else:
            raise ValueError("Unsupported LLM type")

        # Parse JSON response
        try:
            # Clean up response (remove markdown code blocks if present)
            text = text.strip()
            if text.startswith("```"):
                text = re.sub(r"```(?:json)?\n?", "", text)
                text = text.rstrip("`")

            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            raise

    def _extract_with_rules(self, clinical_note: str) -> dict[str, Any]:
        """Extract using rule-based patterns."""
        result = self._empty_result()

        # Extract demographics
        result["demographics"] = self._extract_demographics(clinical_note)

        # Extract vital signs
        result["vital_signs"] = [self._extract_vital_signs(clinical_note)]

        # Extract medications
        result["medications"] = self._extract_medications(clinical_note)

        # Extract diagnoses with ICD codes
        result["diagnoses"] = self._extract_diagnoses(clinical_note)

        # Extract allergies
        result["allergies"] = self._extract_allergies(clinical_note)

        # Extract lab results
        result["lab_results"] = self._extract_lab_results(clinical_note)

        # Extract procedures
        result["procedures"] = self._extract_procedures(clinical_note)

        # Extract medical history
        result["medical_history"] = self._extract_medical_history(clinical_note)

        # Extract assessment and plan
        result["assessment_plan"] = self._extract_assessment_plan(clinical_note)

        return result

    def _extract_demographics(self, text: str) -> dict[str, Any]:
        """Extract patient demographics."""
        demographics = {
            "patient_id": None,
            "age": None,
            "date_of_birth": None,
            "gender": None,
        }

        # Extract age
        for pattern in self.PATTERNS["age"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                demographics["age"] = int(match.group(1))
                break

        # Extract gender
        for pattern in self.PATTERNS["gender"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                gender_text = match.group(1).lower()
                if gender_text in ["male", "man", "gentleman", "m"]:
                    demographics["gender"] = "male"
                elif gender_text in ["female", "woman", "lady", "f"]:
                    demographics["gender"] = "female"
                break

        return demographics

    def _extract_vital_signs(self, text: str) -> dict[str, Any]:
        """Extract vital signs."""
        vitals = {
            "temperature": None,
            "heart_rate": None,
            "respiratory_rate": None,
            "blood_pressure_systolic": None,
            "blood_pressure_diastolic": None,
            "oxygen_saturation": None,
            "weight": None,
            "height": None,
        }

        # Blood pressure
        for pattern in self.PATTERNS["blood_pressure"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vitals["blood_pressure_systolic"] = int(match.group(1))
                vitals["blood_pressure_diastolic"] = int(match.group(2))
                break

        # Heart rate
        for pattern in self.PATTERNS["heart_rate"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vitals["heart_rate"] = int(match.group(1))
                break

        # Temperature
        for pattern in self.PATTERNS["temperature"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vitals["temperature"] = float(match.group(1))
                break

        # Respiratory rate
        for pattern in self.PATTERNS["respiratory_rate"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vitals["respiratory_rate"] = int(match.group(1))
                break

        # Oxygen saturation
        for pattern in self.PATTERNS["oxygen_saturation"]:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vitals["oxygen_saturation"] = float(match.group(1))
                break

        return vitals

    def _extract_medications(self, text: str) -> list[dict[str, Any]]:
        """Extract medications from text."""
        medications = []

        # Common medication section headers
        med_section = re.search(
            r"(?:medications?|meds|current medications?|home medications?)[:\s]*(.+?)(?=\n\n|\Z|(?:allergies|diagnos|assessment|plan|vital|lab))",
            text,
            re.IGNORECASE | re.DOTALL
        )

        med_text = med_section.group(1) if med_section else text

        for pattern in self.MEDICATION_PATTERNS:
            for match in re.finditer(pattern, med_text, re.IGNORECASE):
                med = {
                    "name": match.group(1).strip(),
                    "dose": f"{match.group(2)} {match.group(3)}",
                    "dose_value": float(match.group(2)),
                    "dose_unit": match.group(3),
                    "route": None,
                    "frequency": None,
                    "is_active": True,
                }
                medications.append(med)

        return medications

    def _extract_diagnoses(self, text: str) -> list[dict[str, Any]]:
        """Extract diagnoses from text."""
        diagnoses = []

        # Look for ICD-10 codes
        for pattern in self.PATTERNS["icd10"]:
            for match in re.finditer(pattern, text):
                code = match.group(1)
                # Find surrounding context for diagnosis name
                start = max(0, match.start() - 100)
                end = min(len(text), match.end() + 50)
                context = text[start:end]

                diagnoses.append({
                    "name": context.strip(),
                    "icd10_code": code,
                    "status": "active",
                    "is_primary": len(diagnoses) == 0,
                })

        # Look for common diagnosis keywords
        diagnosis_patterns = [
            r"(?:diagnos(?:is|es)|assessment|impression)[:\s]*(.+?)(?=\n\n|\Z|plan|medications?)",
        ]

        for pattern in diagnosis_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                dx_text = match.group(1)
                # Split by common delimiters
                dx_items = re.split(r"[;\n•\-\d]+\.", dx_text)
                for item in dx_items:
                    item = item.strip()
                    if len(item) > 3 and not any(
                        d["name"] == item for d in diagnoses
                    ):
                        diagnoses.append({
                            "name": item,
                            "icd10_code": None,
                            "status": "active",
                            "is_primary": len(diagnoses) == 0,
                        })

        return diagnoses

    def _extract_allergies(self, text: str) -> list[dict[str, Any]]:
        """Extract allergies from text."""
        allergies = []

        # Look for allergy section
        allergy_section = re.search(
            r"(?:allergies|allergy|allergic)[:\s]*(.+?)(?=\n\n|\Z|medications?|diagnos|vital)",
            text,
            re.IGNORECASE | re.DOTALL
        )

        if allergy_section:
            allergy_text = allergy_section.group(1)

            # Check for NKDA
            if re.search(r"nkda|no known (?:drug )?allergies", allergy_text, re.IGNORECASE):
                return []

            # Parse individual allergies
            items = re.split(r"[,;\n•]", allergy_text)
            for item in items:
                item = item.strip()
                if len(item) > 2:
                    # Try to extract reaction
                    reaction_match = re.search(
                        r"(.+?)\s*[\(\-:]\s*(.+)",
                        item
                    )
                    if reaction_match:
                        allergies.append({
                            "allergen": reaction_match.group(1).strip(),
                            "reaction": reaction_match.group(2).strip(),
                            "severity": None,
                            "is_active": True,
                        })
                    else:
                        allergies.append({
                            "allergen": item,
                            "reaction": None,
                            "severity": None,
                            "is_active": True,
                        })

        return allergies

    def _extract_lab_results(self, text: str) -> list[dict[str, Any]]:
        """Extract lab results from text."""
        labs = []

        # Common lab patterns
        lab_patterns = [
            r"(WBC|RBC|Hgb|Hct|Plt|Na|K|Cl|CO2|BUN|Cr|Glucose|HbA1c|TSH|T4|INR|PT|PTT)[:\s]*(\d+(?:\.\d+)?)\s*([a-zA-Z/%]+)?",
        ]

        for pattern in lab_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                labs.append({
                    "test_name": match.group(1).upper(),
                    "value": match.group(2),
                    "numeric_value": float(match.group(2)),
                    "unit": match.group(3) if match.group(3) else None,
                    "is_abnormal": None,
                })

        return labs

    def _extract_procedures(self, text: str) -> list[dict[str, Any]]:
        """Extract procedures from text."""
        procedures = []

        # Look for procedure section
        proc_section = re.search(
            r"(?:procedure|surgery|operation)[:\s]*(.+?)(?=\n\n|\Z)",
            text,
            re.IGNORECASE | re.DOTALL
        )

        if proc_section:
            proc_text = proc_section.group(1)
            items = re.split(r"[;\n•]", proc_text)
            for item in items:
                item = item.strip()
                if len(item) > 3:
                    procedures.append({
                        "name": item,
                        "date_performed": None,
                    })

        return procedures

    def _extract_medical_history(self, text: str) -> dict[str, Any]:
        """Extract medical history from text."""
        history = {
            "past_medical_history": [],
            "past_surgical_history": [],
            "family_history": [],
            "social_history": None,
            "smoking_status": None,
        }

        # Past medical history
        pmh = re.search(
            r"(?:past medical history|pmh|medical history)[:\s]*(.+?)(?=\n\n|\Z|past surgical|family|social|allergies)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if pmh:
            items = re.split(r"[,;\n•]", pmh.group(1))
            history["past_medical_history"] = [i.strip() for i in items if len(i.strip()) > 2]

        # Past surgical history
        psh = re.search(
            r"(?:past surgical history|psh|surgical history)[:\s]*(.+?)(?=\n\n|\Z|family|social)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if psh:
            items = re.split(r"[,;\n•]", psh.group(1))
            history["past_surgical_history"] = [i.strip() for i in items if len(i.strip()) > 2]

        # Family history
        fh = re.search(
            r"(?:family history|fh)[:\s]*(.+?)(?=\n\n|\Z|social)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if fh:
            history["family_history"] = [fh.group(1).strip()]

        # Social history / smoking
        sh = re.search(
            r"(?:social history|sh)[:\s]*(.+?)(?=\n\n|\Z)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if sh:
            history["social_history"] = sh.group(1).strip()
            # Extract smoking status
            if re.search(r"non[- ]?smoker|never smoked", text, re.IGNORECASE):
                history["smoking_status"] = "never"
            elif re.search(r"former smoker|quit smoking", text, re.IGNORECASE):
                history["smoking_status"] = "former"
            elif re.search(r"current smoker|smokes", text, re.IGNORECASE):
                history["smoking_status"] = "current"

        return history

    def _extract_assessment_plan(self, text: str) -> dict[str, Any]:
        """Extract assessment and plan from text."""
        assessment_plan = {
            "clinical_impression": None,
            "problem_list": [],
            "assessment": None,
            "plan": [],
            "follow_up": None,
        }

        # Assessment
        assessment = re.search(
            r"(?:assessment|impression)[:\s]*(.+?)(?=\n\n|\Z|plan)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if assessment:
            assessment_plan["assessment"] = assessment.group(1).strip()
            assessment_plan["clinical_impression"] = assessment.group(1).strip()

        # Plan
        plan = re.search(
            r"(?:plan)[:\s]*(.+?)(?=\n\n|\Z)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if plan:
            items = re.split(r"[\n•\-\d]+\.", plan.group(1))
            assessment_plan["plan"] = [i.strip() for i in items if len(i.strip()) > 2]

        # Follow-up
        followup = re.search(
            r"(?:follow[- ]?up|f/u|return)[:\s]*(.+?)(?=\n|\Z)",
            text,
            re.IGNORECASE
        )
        if followup:
            assessment_plan["follow_up"] = followup.group(1).strip()

        return assessment_plan

    def _merge_extractions(
        self,
        llm_result: dict[str, Any],
        rule_result: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge LLM and rule-based extractions, preferring LLM when present."""
        merged = llm_result.copy()

        for key, value in rule_result.items():
            if key not in merged or merged[key] is None:
                merged[key] = value
            elif isinstance(merged[key], dict) and isinstance(value, dict):
                for k, v in value.items():
                    if k not in merged[key] or merged[key][k] is None:
                        merged[key][k] = v
            elif isinstance(merged[key], list) and isinstance(value, list):
                # Add items from rule-based that aren't in LLM result
                existing_names = {
                    item.get("name", "").lower()
                    for item in merged[key]
                    if isinstance(item, dict)
                }
                for item in value:
                    if isinstance(item, dict):
                        name = item.get("name", "").lower()
                        if name and name not in existing_names:
                            merged[key].append(item)

        return merged

    def _empty_result(self) -> dict[str, Any]:
        """Return an empty result structure."""
        return {
            "demographics": {
                "patient_id": None,
                "age": None,
                "date_of_birth": None,
                "gender": None,
            },
            "diagnoses": [],
            "medications": [],
            "allergies": [],
            "procedures": [],
            "lab_results": [],
            "vital_signs": [],
            "medical_history": {
                "past_medical_history": [],
                "past_surgical_history": [],
                "family_history": [],
                "social_history": None,
            },
            "assessment_plan": {
                "clinical_impression": None,
                "problem_list": [],
                "plan": [],
            },
        }
