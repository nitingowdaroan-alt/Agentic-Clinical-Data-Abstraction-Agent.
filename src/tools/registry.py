"""Tool registry for managing clinical processing tools."""

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Registry for clinical data processing tools.
    Manages tool registration, invocation, and error handling.
    """

    def __init__(self):
        """Initialize the tool registry."""
        self._tools: dict[str, Callable] = {}
        self._descriptions: dict[str, str] = {}
        self._enabled: dict[str, bool] = {}

        # Register default tools
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of clinical tools."""
        from .date_normalizer import DateNormalizer
        from .unit_converter import UnitConverter
        from .medical_codes import MedicalCodeMapper
        from .deduplicator import Deduplicator
        from .regex_extractor import RegexExtractor

        self.register(
            "date_normalizer",
            DateNormalizer().normalize,
            "Normalize dates to ISO-8601 format",
        )
        self.register(
            "unit_converter",
            UnitConverter().convert,
            "Convert and standardize measurement units",
        )
        self.register(
            "medical_code_mapper",
            MedicalCodeMapper().map_codes,
            "Map diagnoses and procedures to medical codes",
        )
        self.register(
            "deduplicator",
            Deduplicator().deduplicate,
            "Remove duplicate entries from lists",
        )
        self.register(
            "regex_extractor",
            RegexExtractor().extract,
            "Extract structured data using regex patterns",
        )

    def register(
        self,
        name: str,
        tool: Callable,
        description: str = "",
        enabled: bool = True,
    ) -> None:
        """
        Register a tool.

        Args:
            name: Tool name
            tool: Callable tool function
            description: Tool description
            enabled: Whether the tool is enabled
        """
        self._tools[name] = tool
        self._descriptions[name] = description
        self._enabled[name] = enabled
        logger.debug(f"Registered tool: {name}")

    def unregister(self, name: str) -> bool:
        """
        Unregister a tool.

        Args:
            name: Tool name

        Returns:
            True if tool was unregistered
        """
        if name in self._tools:
            del self._tools[name]
            del self._descriptions[name]
            del self._enabled[name]
            return True
        return False

    def enable(self, name: str) -> None:
        """Enable a tool."""
        if name in self._enabled:
            self._enabled[name] = True

    def disable(self, name: str) -> None:
        """Disable a tool."""
        if name in self._enabled:
            self._enabled[name] = False

    def __contains__(self, name: str) -> bool:
        """Check if a tool is registered and enabled."""
        return name in self._tools and self._enabled.get(name, False)

    async def call(
        self,
        name: str,
        data: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Call a registered tool.

        Args:
            name: Tool name
            data: Data to process
            **kwargs: Additional arguments

        Returns:
            Processed data

        Raises:
            KeyError: If tool not found
            ValueError: If tool is disabled
        """
        if name not in self._tools:
            raise KeyError(f"Tool not found: {name}")

        if not self._enabled.get(name, False):
            raise ValueError(f"Tool is disabled: {name}")

        tool = self._tools[name]
        logger.debug(f"Calling tool: {name}")

        try:
            # Handle both sync and async tools
            import asyncio
            if asyncio.iscoroutinefunction(tool):
                result = await tool(data, **kwargs)
            else:
                result = tool(data, **kwargs)
            return result
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            raise

    def list_tools(self) -> list[dict[str, Any]]:
        """List all registered tools."""
        return [
            {
                "name": name,
                "description": self._descriptions.get(name, ""),
                "enabled": self._enabled.get(name, False),
            }
            for name in self._tools
        ]

    def get_description(self, name: str) -> str:
        """Get a tool's description."""
        return self._descriptions.get(name, "")
