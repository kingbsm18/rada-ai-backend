# backend/preset_manager.py
import json
from typing import Dict, Any, Optional
from pathlib import Path


class PresetManager:
    """
    Manages loading, validation, and retrieval of inference presets
    based on mode and tier combinations.
    """

    def __init__(self, preset_file: str = "presets.json"):
        self.preset_file = Path(__file__).parent / preset_file
        self._presets: Dict[str, Dict[str, Any]] = self._load_presets()

    def _load_presets(self) -> Dict[str, Dict[str, Any]]:
        """Load and validate presets from JSON file."""
        if not self.preset_file.exists():
            raise FileNotFoundError(f"Preset file not found: {self.preset_file}")

        with open(self.preset_file, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Validate top-level structure
        required_modes = {"school", "restaurant", "surveillance", "construction"}
        required_tiers = {"standard", "premium"}
        if not all(mode in raw_data for mode in required_modes):
            raise ValueError("Missing required modes in presets.json")
        for mode in required_modes:
            if not all(tier in raw_data[mode] for tier in required_tiers):
                raise ValueError(f"Missing required tiers in mode '{mode}'")

        return raw_data

    def get_preset(self, mode: str, tier: str) -> Dict[str, Any]:
        """
        Retrieve preset configuration for given mode and tier.

        Args:
            mode: One of ['school', 'restaurant', 'surveillance', 'construction']
            tier: One of ['standard', 'premium']

        Returns:
            Dictionary of configuration parameters

        Raises:
            KeyError: If mode or tier not found
        """
        if mode not in self._presets:
            raise KeyError(f"Invalid mode: {mode}")
        if tier not in self._presets[mode]:
            raise KeyError(f"Invalid tier for mode {mode}: {tier}")
        return self._presets[mode][tier].copy()

    def update_preset(self, mode: str, tier: str, updates: Dict[str, Any]) -> bool:
        """
        Update a preset configuration in memory (not persisted to disk).

        Args:
            mode: Preset mode
            tier: Preset tier
            updates: Dictionary of parameter updates

        Returns:
            True if update successful
        """
        if mode not in self._presets or tier not in self._presets[mode]:
            return False

        # Validate update keys against base preset keys
        valid_keys = set(self._presets[mode][tier].keys())
        invalid_keys = set(updates.keys()) - valid_keys
        if invalid_keys:
            raise ValueError(f"Invalid update keys: {invalid_keys}")

        self._presets[mode][tier].update(updates)
        return True

    def get_all_modes(self) -> list:
        """Return list of available modes."""
        return list(self._presets.keys())

    def get_all_tiers(self) -> list:
        """Return list of available tiers."""
        return ["standard", "premium"]