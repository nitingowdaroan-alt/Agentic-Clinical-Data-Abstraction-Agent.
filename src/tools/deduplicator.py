"""Deduplication tool for clinical data lists."""

from typing import Any

from rapidfuzz import fuzz


class Deduplicator:
    """
    Removes duplicate entries from clinical data lists using
    fuzzy matching to identify similar items.
    """

    def __init__(self, similarity_threshold: int = 85):
        """
        Initialize the deduplicator.

        Args:
            similarity_threshold: Minimum similarity score to consider duplicates (0-100)
        """
        self.similarity_threshold = similarity_threshold

    def deduplicate(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Remove duplicates from all list fields in clinical data.

        Args:
            data: Clinical data dictionary

        Returns:
            Data with deduplicated lists
        """
        result = data.copy()

        # Deduplicate each list section
        list_fields = [
            "diagnoses",
            "medications",
            "allergies",
            "procedures",
            "lab_results",
        ]

        for field in list_fields:
            if field in result and isinstance(result[field], list):
                result[field] = self.deduplicate_list(
                    result[field],
                    key_field=self._get_key_field(field)
                )

        # Deduplicate history lists
        if "medical_history" in result and isinstance(result["medical_history"], dict):
            history = result["medical_history"]
            for key in ["past_medical_history", "past_surgical_history", "family_history"]:
                if key in history and isinstance(history[key], list):
                    history[key] = self.deduplicate_string_list(history[key])

        # Deduplicate plan items
        if "assessment_plan" in result and isinstance(result["assessment_plan"], dict):
            plan = result["assessment_plan"]
            if "plan" in plan and isinstance(plan["plan"], list):
                plan["plan"] = self.deduplicate_string_list(plan["plan"])
            if "problem_list" in plan and isinstance(plan["problem_list"], list):
                plan["problem_list"] = self.deduplicate_string_list(plan["problem_list"])

        return result

    def _get_key_field(self, section: str) -> str:
        """Get the key field for identifying duplicates in a section."""
        key_fields = {
            "diagnoses": "name",
            "medications": "name",
            "allergies": "allergen",
            "procedures": "name",
            "lab_results": "test_name",
        }
        return key_fields.get(section, "name")

    def deduplicate_list(
        self,
        items: list[dict[str, Any]],
        key_field: str = "name"
    ) -> list[dict[str, Any]]:
        """
        Deduplicate a list of dictionaries.

        Args:
            items: List of dictionaries
            key_field: Field to use for comparison

        Returns:
            Deduplicated list
        """
        if not items:
            return items

        result = []
        seen_values = []

        for item in items:
            key_value = item.get(key_field, "")
            if not key_value:
                result.append(item)
                continue

            is_duplicate = False
            for seen in seen_values:
                similarity = fuzz.token_sort_ratio(
                    str(key_value).lower(),
                    str(seen).lower()
                )
                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                result.append(item)
                seen_values.append(key_value)

        return result

    def deduplicate_string_list(self, items: list[str]) -> list[str]:
        """
        Deduplicate a list of strings.

        Args:
            items: List of strings

        Returns:
            Deduplicated list
        """
        if not items:
            return items

        result = []
        seen = []

        for item in items:
            if not item:
                continue

            is_duplicate = False
            for s in seen:
                similarity = fuzz.token_sort_ratio(
                    item.lower().strip(),
                    s.lower().strip()
                )
                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                result.append(item)
                seen.append(item)

        return result

    def merge_duplicates(
        self,
        items: list[dict[str, Any]],
        key_field: str = "name"
    ) -> list[dict[str, Any]]:
        """
        Merge duplicate items, combining their information.

        Args:
            items: List of dictionaries
            key_field: Field to use for comparison

        Returns:
            Merged list
        """
        if not items:
            return items

        # Group similar items
        groups: list[list[dict[str, Any]]] = []

        for item in items:
            key_value = item.get(key_field, "")
            if not key_value:
                groups.append([item])
                continue

            found_group = False
            for group in groups:
                if group:
                    group_key = group[0].get(key_field, "")
                    similarity = fuzz.token_sort_ratio(
                        str(key_value).lower(),
                        str(group_key).lower()
                    )
                    if similarity >= self.similarity_threshold:
                        group.append(item)
                        found_group = True
                        break

            if not found_group:
                groups.append([item])

        # Merge each group
        result = []
        for group in groups:
            if len(group) == 1:
                result.append(group[0])
            else:
                merged = self._merge_items(group)
                result.append(merged)

        return result

    def _merge_items(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Merge a list of similar items into one.
        Prefers non-null values and takes the first item's value for ties.
        """
        if not items:
            return {}

        merged = {}
        all_keys = set()
        for item in items:
            all_keys.update(item.keys())

        for key in all_keys:
            # Find the best non-null value
            values = [item.get(key) for item in items if item.get(key) is not None]
            if values:
                # For strings, prefer longer values
                if all(isinstance(v, str) for v in values):
                    merged[key] = max(values, key=len)
                # For lists, combine and deduplicate
                elif all(isinstance(v, list) for v in values):
                    combined = []
                    for v in values:
                        combined.extend(v)
                    merged[key] = list(set(combined))
                else:
                    merged[key] = values[0]
            else:
                merged[key] = None

        return merged

    def find_duplicates(
        self,
        items: list[dict[str, Any]],
        key_field: str = "name"
    ) -> list[tuple[int, int, float]]:
        """
        Find duplicate pairs in a list.

        Args:
            items: List of dictionaries
            key_field: Field to use for comparison

        Returns:
            List of (index1, index2, similarity_score) tuples
        """
        duplicates = []

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                val_i = items[i].get(key_field, "")
                val_j = items[j].get(key_field, "")

                if val_i and val_j:
                    similarity = fuzz.token_sort_ratio(
                        str(val_i).lower(),
                        str(val_j).lower()
                    )
                    if similarity >= self.similarity_threshold:
                        duplicates.append((i, j, similarity))

        return duplicates
