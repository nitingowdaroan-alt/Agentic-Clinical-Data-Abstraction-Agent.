# Agentic Clinical Data Abstraction Agent

A healthcare-grade document understanding system for autonomous clinical data extraction, validation, and structured output generation using LangChain, RAG, and schema enforcement.

## Overview

This agent autonomously processes unstructured clinical notes into validated, structured clinical summaries by:

1. **Planning & Task Decomposition** - Creates step-by-step execution plans
2. **Clinical Information Extraction** - Extracts demographics, diagnoses, medications, labs, vitals, and more
3. **Missing Information Detection** - Identifies gaps and ambiguous fields
4. **RAG-based Retrieval** - Queries document stores to fill information gaps
5. **Tool Invocation** - Normalizes dates, converts units, maps medical codes
6. **Validation & Self-Correction** - Validates against JSON schema with auto-correction loop

## Features

- **Multi-step Agentic Workflow**: Autonomous planning, extraction, retrieval, and validation
- **Hybrid Extraction**: LLM-based extraction with rule-based fallback
- **Medical Code Mapping**: ICD-10, SNOMED CT, LOINC, CPT code lookup and mapping
- **Schema Enforcement**: Strict Pydantic models with JSON schema validation
- **RAG Integration**: Semantic search for retrieving relevant clinical documents
- **Clinical Validation**: Domain-specific validation for vitals, labs, medications
- **Memory Management**: Tracks entities, citations, and avoids redundant operations
- **CLI Interface**: Process notes, validate data, run demos from command line

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/Agentic-Clinical-Data-Abstraction-Agent.git
cd Agentic-Clinical-Data-Abstraction-Agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

### Process a Clinical Note

```python
import asyncio
from src.agent import ClinicalAbstractionAgent

async def main():
    # Initialize the agent
    agent = ClinicalAbstractionAgent()

    # Sample clinical note
    clinical_note = """
    65 year old male presenting with Type 2 Diabetes and Hypertension.
    Current medications: Metformin 1000mg BID, Lisinopril 20mg daily.
    Allergies: Penicillin (rash)
    Vital Signs: BP 138/82, HR 72, Temp 98.6F
    Labs: HbA1c 7.2%, Glucose 142 mg/dL
    Assessment: Diabetes well controlled. Continue current therapy.
    """

    # Process the note
    result = await agent.process(clinical_note)

    # Output is validated JSON
    print(json.dumps(result, indent=2))

asyncio.run(main())
```

### Using the CLI

```bash
# Process a clinical note
python -m src.cli process data/sample_notes/progress_note_1.txt -o output.json

# Validate extracted data
python -m src.cli validate output.json

# Run the demo
python -m src.cli demo

# Show the JSON schema
python -m src.cli schema

# Batch process multiple notes
python -m src.cli batch data/sample_notes/ -o output/
```

## Architecture

```
src/
├── agent/                 # Core agent architecture
│   ├── clinical_agent.py  # Main agent orchestrator
│   ├── planner.py         # Task planning and decomposition
│   └── workflow.py        # Multi-step workflow execution
│
├── extraction/            # Clinical data extraction
│   ├── extractor.py       # LLM + rule-based extraction
│   └── gap_detector.py    # Missing information detection
│
├── rag/                   # Retrieval-Augmented Generation
│   ├── retriever.py       # Semantic document retrieval
│   └── document_store.py  # Vector store (ChromaDB)
│
├── tools/                 # Processing tools
│   ├── registry.py        # Tool management
│   ├── date_normalizer.py # ISO-8601 date normalization
│   ├── unit_converter.py  # Clinical unit conversion
│   ├── medical_codes.py   # ICD-10/LOINC/CPT mapping
│   ├── deduplicator.py    # Fuzzy deduplication
│   └── regex_extractor.py # Pattern-based extraction
│
├── validation/            # Data validation
│   └── validator.py       # Schema + clinical validation
│
├── memory/                # Agent memory
│   └── agent_memory.py    # Entity/document tracking
│
├── schemas/               # Data models
│   ├── clinical_summary.py # Pydantic models
│   └── schema_validator.py # JSON schema validation
│
└── cli.py                 # Command-line interface
```

## Output Schema

The agent produces structured JSON conforming to the `ClinicalSummary` schema:

```json
{
  "document_id": "DOC-2024-001",
  "document_type": "progress_note",
  "encounter_date": "2024-01-15",

  "demographics": {
    "age": 65,
    "gender": "male",
    "patient_id": "123456789"
  },

  "diagnoses": [
    {
      "name": "Type 2 Diabetes Mellitus",
      "icd10_code": "E11.9",
      "status": "active",
      "is_primary": true
    }
  ],

  "medications": [
    {
      "name": "Metformin",
      "dose": "1000 mg",
      "route": "oral",
      "frequency": "twice daily"
    }
  ],

  "allergies": [
    {
      "allergen": "Penicillin",
      "reaction": "rash",
      "severity": "moderate"
    }
  ],

  "vital_signs": [...],
  "lab_results": [...],
  "procedures": [...],
  "medical_history": {...},
  "assessment_plan": {...},

  "extraction_confidence": 0.92,
  "missing_fields": [],
  "source_documents": ["DOC-001", "DOC-002"]
}
```

## Configuration

Create a `.env` file based on `.env.example`:

```bash
# OpenAI API (for LLM extraction)
OPENAI_API_KEY=your-key-here

# Model configuration
LLM_MODEL=gpt-4-turbo-preview
EMBEDDING_MODEL=text-embedding-3-small

# RAG configuration
CHROMA_PERSIST_DIR=./data/chroma_db
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Agent configuration
MAX_RETRIEVAL_ATTEMPTS=3
CONFIDENCE_THRESHOLD=0.85
MAX_VALIDATION_RETRIES=3
```

## Workflow Steps

### 1. Planning
The agent creates an execution plan with steps for extraction, gap analysis, retrieval, tool processing, and validation.

### 2. Extraction
Extracts clinical data using:
- LLM-based extraction (GPT-4 when available)
- Rule-based regex patterns (fallback)
- Section detection and parsing

### 3. Gap Analysis
Compares extracted data against the required schema:
- Identifies missing required fields
- Detects incomplete entries
- Generates retrieval queries for missing data

### 4. RAG Retrieval
For missing information:
- Queries the vector store with semantic search
- Retrieves relevant clinical documents
- Cites source documents

### 5. Tool Processing
Normalizes and enriches data:
- Date normalization to ISO-8601
- Unit standardization (Celsius, kg, cm)
- Medical code mapping (ICD-10, LOINC)
- Deduplication of entries

### 6. Validation Loop
Validates output and attempts corrections:
- JSON schema validation
- Clinical range checking
- Consistency verification
- Auto-correction of fixable issues
- Up to 3 correction iterations

## Medical Code Support

### ICD-10 Diagnosis Codes
Automatic mapping for common diagnoses:
- Diabetes (E10.x, E11.x)
- Hypertension (I10)
- Heart failure (I50.x)
- And many more...

### LOINC Lab Codes
Mapping for common lab tests:
- Glucose (2345-7)
- HbA1c (4548-4)
- Complete metabolic panel
- CBC components

### CPT Procedure Codes
Mapping for procedures:
- ECG (93000)
- Echocardiogram (93306)
- Imaging studies

## Safety & Compliance

- **No Hallucination**: Never invents clinical facts; uses `null` for missing data
- **Source Tracking**: All retrieved data includes source citations
- **Validation**: Strict schema enforcement prevents malformed output
- **Clinical Neutrality**: Objective extraction without interpretation
- **Audit Trail**: Complete execution logs for traceability

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_extraction.py
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
ruff check src/ tests/

# Type checking
mypy src/
```

## License

MIT License
