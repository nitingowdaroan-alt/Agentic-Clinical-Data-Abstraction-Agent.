"""Pydantic models for clinical summary data structure."""

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Gender(str, Enum):
    """Biological sex/gender enumeration."""
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class AllergyType(str, Enum):
    """Type of allergy."""
    DRUG = "drug"
    FOOD = "food"
    ENVIRONMENTAL = "environmental"
    OTHER = "other"


class AllergySeverity(str, Enum):
    """Severity level of allergic reaction."""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    LIFE_THREATENING = "life-threatening"
    UNKNOWN = "unknown"


class MedicationRoute(str, Enum):
    """Route of medication administration."""
    ORAL = "oral"
    IV = "intravenous"
    IM = "intramuscular"
    SC = "subcutaneous"
    TOPICAL = "topical"
    INHALATION = "inhalation"
    SUBLINGUAL = "sublingual"
    RECTAL = "rectal"
    TRANSDERMAL = "transdermal"
    OPHTHALMIC = "ophthalmic"
    OTIC = "otic"
    NASAL = "nasal"
    OTHER = "other"


class MedicationFrequency(str, Enum):
    """Frequency of medication administration."""
    ONCE_DAILY = "once daily"
    TWICE_DAILY = "twice daily"
    THREE_TIMES_DAILY = "three times daily"
    FOUR_TIMES_DAILY = "four times daily"
    EVERY_4_HOURS = "every 4 hours"
    EVERY_6_HOURS = "every 6 hours"
    EVERY_8_HOURS = "every 8 hours"
    EVERY_12_HOURS = "every 12 hours"
    AS_NEEDED = "as needed"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    OTHER = "other"


class DiagnosisStatus(str, Enum):
    """Status of a diagnosis."""
    ACTIVE = "active"
    RESOLVED = "resolved"
    CHRONIC = "chronic"
    SUSPECTED = "suspected"
    RULED_OUT = "ruled-out"


class Demographics(BaseModel):
    """Patient demographic information."""

    patient_id: Optional[str] = Field(None, description="Unique patient identifier")
    age: Optional[int] = Field(None, ge=0, le=150, description="Patient age in years")
    date_of_birth: Optional[date] = Field(None, description="Date of birth (ISO-8601)")
    gender: Optional[Gender] = Field(None, description="Biological sex/gender")
    ethnicity: Optional[str] = Field(None, description="Patient ethnicity")
    race: Optional[str] = Field(None, description="Patient race")
    primary_language: Optional[str] = Field(None, description="Primary language spoken")

    @field_validator("date_of_birth", mode="before")
    @classmethod
    def parse_date(cls, v):
        if v is None:
            return None
        if isinstance(v, date):
            return v
        if isinstance(v, str):
            return date.fromisoformat(v)
        return v


class Diagnosis(BaseModel):
    """Clinical diagnosis information."""

    name: str = Field(..., description="Diagnosis name/description")
    icd10_code: Optional[str] = Field(None, description="ICD-10 diagnosis code")
    snomed_code: Optional[str] = Field(None, description="SNOMED CT code")
    status: Optional[DiagnosisStatus] = Field(None, description="Diagnosis status")
    onset_date: Optional[date] = Field(None, description="Date of onset")
    diagnosed_date: Optional[date] = Field(None, description="Date diagnosed")
    is_primary: bool = Field(False, description="Whether this is the primary diagnosis")
    notes: Optional[str] = Field(None, description="Additional notes")

    @field_validator("onset_date", "diagnosed_date", mode="before")
    @classmethod
    def parse_dates(cls, v):
        if v is None:
            return None
        if isinstance(v, date):
            return v
        if isinstance(v, str):
            return date.fromisoformat(v)
        return v


class Medication(BaseModel):
    """Medication information."""

    name: str = Field(..., description="Medication name (generic or brand)")
    generic_name: Optional[str] = Field(None, description="Generic medication name")
    dose: Optional[str] = Field(None, description="Medication dose with units")
    dose_value: Optional[float] = Field(None, description="Numeric dose value")
    dose_unit: Optional[str] = Field(None, description="Dose unit (mg, mL, etc.)")
    route: Optional[MedicationRoute] = Field(None, description="Route of administration")
    frequency: Optional[MedicationFrequency] = Field(None, description="Frequency of administration")
    frequency_text: Optional[str] = Field(None, description="Free-text frequency if non-standard")
    start_date: Optional[date] = Field(None, description="Date medication started")
    end_date: Optional[date] = Field(None, description="Date medication ended")
    is_active: bool = Field(True, description="Whether medication is currently active")
    prescriber: Optional[str] = Field(None, description="Prescribing provider")
    indication: Optional[str] = Field(None, description="Reason for medication")
    ndc_code: Optional[str] = Field(None, description="National Drug Code")
    rxnorm_code: Optional[str] = Field(None, description="RxNorm code")


class Allergy(BaseModel):
    """Allergy information."""

    allergen: str = Field(..., description="Substance causing allergy")
    allergy_type: Optional[AllergyType] = Field(None, description="Type of allergy")
    reaction: Optional[str] = Field(None, description="Description of reaction")
    severity: Optional[AllergySeverity] = Field(None, description="Severity of reaction")
    onset_date: Optional[date] = Field(None, description="Date allergy was first noted")
    is_active: bool = Field(True, description="Whether allergy is currently active")
    verified: bool = Field(False, description="Whether allergy has been verified")


class Procedure(BaseModel):
    """Medical procedure information."""

    name: str = Field(..., description="Procedure name/description")
    cpt_code: Optional[str] = Field(None, description="CPT procedure code")
    icd10_pcs_code: Optional[str] = Field(None, description="ICD-10-PCS code")
    snomed_code: Optional[str] = Field(None, description="SNOMED CT code")
    date_performed: Optional[date] = Field(None, description="Date procedure was performed")
    performer: Optional[str] = Field(None, description="Provider who performed procedure")
    location: Optional[str] = Field(None, description="Location/facility")
    indication: Optional[str] = Field(None, description="Reason for procedure")
    findings: Optional[str] = Field(None, description="Procedure findings")
    complications: Optional[str] = Field(None, description="Any complications")
    status: Optional[str] = Field(None, description="Procedure status")


class LabResult(BaseModel):
    """Laboratory test result."""

    test_name: str = Field(..., description="Name of the lab test")
    loinc_code: Optional[str] = Field(None, description="LOINC code for the test")
    value: Optional[str] = Field(None, description="Result value (may include units)")
    numeric_value: Optional[float] = Field(None, description="Numeric result value")
    unit: Optional[str] = Field(None, description="Unit of measurement")
    reference_range: Optional[str] = Field(None, description="Normal reference range")
    reference_low: Optional[float] = Field(None, description="Lower reference limit")
    reference_high: Optional[float] = Field(None, description="Upper reference limit")
    is_abnormal: Optional[bool] = Field(None, description="Whether result is abnormal")
    abnormal_flag: Optional[str] = Field(None, description="Abnormal flag (H, L, HH, LL, etc.)")
    collection_datetime: Optional[datetime] = Field(None, description="Date/time sample collected")
    result_datetime: Optional[datetime] = Field(None, description="Date/time result reported")
    specimen_type: Optional[str] = Field(None, description="Type of specimen")
    notes: Optional[str] = Field(None, description="Additional notes or comments")


class VitalSigns(BaseModel):
    """Patient vital signs."""

    measurement_datetime: Optional[datetime] = Field(None, description="Date/time of measurement")
    temperature: Optional[float] = Field(None, description="Temperature in Celsius")
    temperature_unit: str = Field("celsius", description="Temperature unit")
    heart_rate: Optional[int] = Field(None, ge=0, le=300, description="Heart rate (bpm)")
    respiratory_rate: Optional[int] = Field(None, ge=0, le=100, description="Respiratory rate (breaths/min)")
    blood_pressure_systolic: Optional[int] = Field(None, ge=0, le=300, description="Systolic BP (mmHg)")
    blood_pressure_diastolic: Optional[int] = Field(None, ge=0, le=200, description="Diastolic BP (mmHg)")
    oxygen_saturation: Optional[float] = Field(None, ge=0, le=100, description="SpO2 percentage")
    weight: Optional[float] = Field(None, ge=0, description="Weight in kg")
    weight_unit: str = Field("kg", description="Weight unit")
    height: Optional[float] = Field(None, ge=0, description="Height in cm")
    height_unit: str = Field("cm", description="Height unit")
    bmi: Optional[float] = Field(None, ge=0, le=100, description="Body Mass Index")
    pain_scale: Optional[int] = Field(None, ge=0, le=10, description="Pain level (0-10)")
    notes: Optional[str] = Field(None, description="Additional notes")


class MedicalHistory(BaseModel):
    """Patient medical history."""

    past_medical_history: list[str] = Field(default_factory=list, description="Past medical conditions")
    past_surgical_history: list[str] = Field(default_factory=list, description="Past surgeries")
    family_history: list[str] = Field(default_factory=list, description="Family medical history")
    social_history: Optional[str] = Field(None, description="Social history narrative")
    smoking_status: Optional[str] = Field(None, description="Smoking status")
    alcohol_use: Optional[str] = Field(None, description="Alcohol use")
    drug_use: Optional[str] = Field(None, description="Recreational drug use")
    occupation: Optional[str] = Field(None, description="Patient occupation")
    living_situation: Optional[str] = Field(None, description="Living situation")


class AssessmentPlan(BaseModel):
    """Clinical assessment and plan."""

    clinical_impression: Optional[str] = Field(None, description="Overall clinical impression")
    problem_list: list[str] = Field(default_factory=list, description="List of active problems")
    assessment: Optional[str] = Field(None, description="Detailed assessment")
    plan: list[str] = Field(default_factory=list, description="Treatment plan items")
    follow_up: Optional[str] = Field(None, description="Follow-up instructions")
    disposition: Optional[str] = Field(None, description="Patient disposition")
    referrals: list[str] = Field(default_factory=list, description="Referrals ordered")
    patient_education: list[str] = Field(default_factory=list, description="Patient education provided")


class ClinicalSummary(BaseModel):
    """Complete clinical summary document."""

    # Metadata
    document_id: Optional[str] = Field(None, description="Unique document identifier")
    document_type: Optional[str] = Field(None, description="Type of clinical document")
    created_datetime: Optional[datetime] = Field(None, description="Document creation timestamp")
    encounter_date: Optional[date] = Field(None, description="Date of clinical encounter")
    provider_name: Optional[str] = Field(None, description="Attending provider")
    facility_name: Optional[str] = Field(None, description="Healthcare facility")

    # Clinical data
    demographics: Demographics = Field(default_factory=Demographics, description="Patient demographics")
    diagnoses: list[Diagnosis] = Field(default_factory=list, description="List of diagnoses")
    medications: list[Medication] = Field(default_factory=list, description="Current medications")
    allergies: list[Allergy] = Field(default_factory=list, description="Known allergies")
    procedures: list[Procedure] = Field(default_factory=list, description="Procedures performed")
    lab_results: list[LabResult] = Field(default_factory=list, description="Laboratory results")
    vital_signs: list[VitalSigns] = Field(default_factory=list, description="Vital sign measurements")
    medical_history: MedicalHistory = Field(
        default_factory=MedicalHistory, description="Medical history"
    )
    assessment_plan: AssessmentPlan = Field(
        default_factory=AssessmentPlan, description="Assessment and plan"
    )

    # Validation metadata
    extraction_confidence: Optional[float] = Field(
        None, ge=0, le=1, description="Overall extraction confidence score"
    )
    missing_fields: list[str] = Field(
        default_factory=list, description="List of fields that could not be extracted"
    )
    data_quality_flags: list[str] = Field(
        default_factory=list, description="Data quality issues identified"
    )
    source_documents: list[str] = Field(
        default_factory=list, description="Source document IDs used"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "DOC-2024-001",
                "document_type": "progress_note",
                "demographics": {
                    "patient_id": "PT-12345",
                    "age": 65,
                    "gender": "male"
                },
                "diagnoses": [
                    {
                        "name": "Type 2 Diabetes Mellitus",
                        "icd10_code": "E11.9",
                        "status": "active",
                        "is_primary": True
                    }
                ],
                "medications": [
                    {
                        "name": "Metformin",
                        "dose": "500mg",
                        "route": "oral",
                        "frequency": "twice daily"
                    }
                ]
            }
        }
