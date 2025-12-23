"""Unit conversion tool for clinical measurements."""

import re
from typing import Any


class UnitConverter:
    """
    Converts and standardizes measurement units in clinical data.
    Supports temperature, weight, height, and common lab units.
    """

    # Standard units for clinical measurements
    STANDARD_UNITS = {
        "temperature": "celsius",
        "weight": "kg",
        "height": "cm",
        "blood_pressure": "mmHg",
        "heart_rate": "bpm",
        "respiratory_rate": "breaths/min",
        "oxygen_saturation": "%",
        "glucose": "mg/dL",
        "creatinine": "mg/dL",
        "hemoglobin": "g/dL",
    }

    # Conversion factors
    CONVERSIONS = {
        # Temperature
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5 / 9,
        ("celsius", "fahrenheit"): lambda x: x * 9 / 5 + 32,
        ("kelvin", "celsius"): lambda x: x - 273.15,
        ("celsius", "kelvin"): lambda x: x + 273.15,
        # Weight
        ("lb", "kg"): lambda x: x * 0.453592,
        ("lbs", "kg"): lambda x: x * 0.453592,
        ("pounds", "kg"): lambda x: x * 0.453592,
        ("kg", "lb"): lambda x: x * 2.20462,
        ("oz", "kg"): lambda x: x * 0.0283495,
        ("g", "kg"): lambda x: x / 1000,
        ("kg", "g"): lambda x: x * 1000,
        # Height
        ("in", "cm"): lambda x: x * 2.54,
        ("inches", "cm"): lambda x: x * 2.54,
        ("ft", "cm"): lambda x: x * 30.48,
        ("feet", "cm"): lambda x: x * 30.48,
        ("m", "cm"): lambda x: x * 100,
        ("cm", "m"): lambda x: x / 100,
        ("cm", "in"): lambda x: x / 2.54,
        # Volume
        ("ml", "l"): lambda x: x / 1000,
        ("l", "ml"): lambda x: x * 1000,
        ("cc", "ml"): lambda x: x,
        # Lab units
        ("mmol/l", "mg/dl"): lambda x: x * 18.0182,  # glucose
        ("mg/dl", "mmol/l"): lambda x: x / 18.0182,  # glucose
        ("g/l", "g/dl"): lambda x: x / 10,
        ("g/dl", "g/l"): lambda x: x * 10,
        ("umol/l", "mg/dl"): lambda x: x * 0.0113,  # creatinine
        ("mg/dl", "umol/l"): lambda x: x / 0.0113,  # creatinine
    }

    # Unit aliases
    UNIT_ALIASES = {
        "°f": "fahrenheit",
        "°c": "celsius",
        "f": "fahrenheit",
        "c": "celsius",
        "lbs": "lb",
        "pounds": "lb",
        "pound": "lb",
        "kilograms": "kg",
        "kilogram": "kg",
        "inches": "in",
        "inch": "in",
        "feet": "ft",
        "foot": "ft",
        "meters": "m",
        "meter": "m",
        "centimeters": "cm",
        "centimeter": "cm",
        "milliliters": "ml",
        "milliliter": "ml",
        "liters": "l",
        "liter": "l",
    }

    def __init__(self):
        """Initialize the unit converter."""
        pass

    def convert(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Convert all measurements to standard units.

        Args:
            data: Clinical data dictionary

        Returns:
            Data with standardized units
        """
        return self._convert_recursive(data)

    def _convert_recursive(self, obj: Any) -> Any:
        """Recursively convert units in nested structure."""
        if isinstance(obj, dict):
            result = {}
            for key, value in obj.items():
                result[key] = self._convert_field(key, value, obj)
            return result
        elif isinstance(obj, list):
            return [self._convert_recursive(item) for item in obj]
        else:
            return obj

    def _convert_field(
        self,
        key: str,
        value: Any,
        parent: dict[str, Any]
    ) -> Any:
        """Convert a single field value if applicable."""
        if isinstance(value, dict):
            return self._convert_recursive(value)
        elif isinstance(value, list):
            return [self._convert_recursive(item) for item in value]

        # Temperature conversion
        if key == "temperature" and isinstance(value, (int, float)):
            unit = parent.get("temperature_unit", "celsius")
            if self._normalize_unit(unit) == "fahrenheit":
                converted = self.convert_temperature(value, "fahrenheit", "celsius")
                parent["temperature_unit"] = "celsius"
                return converted
            return value

        # Weight conversion
        if key == "weight" and isinstance(value, (int, float)):
            unit = parent.get("weight_unit", "kg")
            if self._normalize_unit(unit) != "kg":
                converted = self.convert_weight(value, unit, "kg")
                parent["weight_unit"] = "kg"
                return converted
            return value

        # Height conversion
        if key == "height" and isinstance(value, (int, float)):
            unit = parent.get("height_unit", "cm")
            if self._normalize_unit(unit) != "cm":
                converted = self.convert_height(value, unit, "cm")
                parent["height_unit"] = "cm"
                return converted
            return value

        # Parse dose values with units
        if key == "dose" and isinstance(value, str):
            parsed = self.parse_dose(value)
            if parsed:
                parent["dose_value"] = parsed["value"]
                parent["dose_unit"] = parsed["unit"]
            return value

        return value

    def _normalize_unit(self, unit: str) -> str:
        """Normalize unit name to standard form."""
        if not unit:
            return ""
        unit_lower = unit.lower().strip()
        return self.UNIT_ALIASES.get(unit_lower, unit_lower)

    def convert_value(
        self,
        value: float,
        from_unit: str,
        to_unit: str
    ) -> float | None:
        """
        Convert a value from one unit to another.

        Args:
            value: Numeric value to convert
            from_unit: Source unit
            to_unit: Target unit

        Returns:
            Converted value or None if conversion not supported
        """
        from_unit = self._normalize_unit(from_unit)
        to_unit = self._normalize_unit(to_unit)

        if from_unit == to_unit:
            return value

        conversion_key = (from_unit, to_unit)
        if conversion_key in self.CONVERSIONS:
            return self.CONVERSIONS[conversion_key](value)

        return None

    def convert_temperature(
        self,
        value: float,
        from_unit: str,
        to_unit: str
    ) -> float:
        """Convert temperature between units."""
        result = self.convert_value(value, from_unit, to_unit)
        if result is not None:
            return round(result, 1)
        return value

    def convert_weight(
        self,
        value: float,
        from_unit: str,
        to_unit: str
    ) -> float:
        """Convert weight between units."""
        result = self.convert_value(value, from_unit, to_unit)
        if result is not None:
            return round(result, 2)
        return value

    def convert_height(
        self,
        value: float,
        from_unit: str,
        to_unit: str
    ) -> float:
        """Convert height between units."""
        result = self.convert_value(value, from_unit, to_unit)
        if result is not None:
            return round(result, 1)
        return value

    def parse_dose(self, dose_string: str) -> dict[str, Any] | None:
        """
        Parse a dose string into value and unit.

        Args:
            dose_string: Dose string (e.g., "500mg", "10 mL")

        Returns:
            Dict with 'value' and 'unit' or None
        """
        if not dose_string:
            return None

        # Pattern to match dose with units
        pattern = r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|l|units?|iu|meq|%)"
        match = re.match(pattern, dose_string.strip(), re.IGNORECASE)

        if match:
            return {
                "value": float(match.group(1)),
                "unit": match.group(2).lower(),
            }

        return None

    def standardize_lab_unit(
        self,
        value: float,
        current_unit: str,
        test_name: str
    ) -> tuple[float, str]:
        """
        Standardize lab result units based on test type.

        Args:
            value: Numeric value
            current_unit: Current unit
            test_name: Name of the lab test

        Returns:
            Tuple of (converted_value, standard_unit)
        """
        test_name_lower = test_name.lower()

        # Glucose standardization (to mg/dL)
        if "glucose" in test_name_lower:
            current = self._normalize_unit(current_unit)
            if current == "mmol/l":
                return (
                    round(self.convert_value(value, "mmol/l", "mg/dl"), 1),
                    "mg/dL"
                )
            return value, current_unit

        # Creatinine standardization (to mg/dL)
        if "creatinine" in test_name_lower:
            current = self._normalize_unit(current_unit)
            if current == "umol/l":
                return (
                    round(self.convert_value(value, "umol/l", "mg/dl"), 2),
                    "mg/dL"
                )
            return value, current_unit

        # Hemoglobin standardization (to g/dL)
        if "hemoglobin" in test_name_lower or "hgb" in test_name_lower:
            current = self._normalize_unit(current_unit)
            if current == "g/l":
                return (
                    round(self.convert_value(value, "g/l", "g/dl"), 1),
                    "g/dL"
                )
            return value, current_unit

        return value, current_unit

    def feet_inches_to_cm(self, feet: int, inches: int) -> float:
        """
        Convert height in feet and inches to centimeters.

        Args:
            feet: Height in feet
            inches: Additional inches

        Returns:
            Height in centimeters
        """
        total_inches = feet * 12 + inches
        return round(total_inches * 2.54, 1)
