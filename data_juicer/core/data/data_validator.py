from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Dict, Optional, Type

from data_juicer.core.data.config_validator import (
    ConfigValidationError,
    ConfigValidator,
)
from data_juicer.core.data.dj_dataset import DJDataset


class DataValidator(ABC):
    """Base class for data validation"""

    CONFIG_VALIDATION_RULES = {}

    def __init__(self, config: Dict):
        self.config = self.prepare_config(config)

    @classmethod
    def prepare_config(cls, config):
        """Resolve static validator settings without loading data."""
        rules = cls.CONFIG_VALIDATION_RULES
        prepared = {**deepcopy(rules.get("defaults", {})), **config}
        try:
            ConfigValidator.validate_rules(prepared, rules)
        except ConfigValidationError as exc:
            raise DataValidationError(str(exc)) from exc
        return prepared

    @abstractmethod
    def validate(self, dataset: DJDataset) -> None:
        """
        Validate dataset content

        Args:
            dataset: The dataset to validate

        Raises:
            DataValidationError: If validation fails
        """
        if not isinstance(dataset, DJDataset):
            raise DataValidationError("unsupported dataset type; must be a DJDataset")


class DataValidationError(Exception):
    """Custom exception for data validation errors"""

    pass


class DataValidatorRegistry:
    """Registry for data validators"""

    _validators: Dict[str, Type[DataValidator]] = {}

    @classmethod
    def register(cls, validator_type: str):
        def decorator(validator_class: Type[DataValidator]):
            cls._validators[validator_type] = validator_class
            return validator_class

        return decorator

    @classmethod
    def get_validator(cls, validator_type: str) -> Optional[Type[DataValidator]]:
        return cls._validators.get(validator_type)

    @classmethod
    def resolve(cls, config):
        if "type" not in config:
            raise ValueError('Validator config must have a "type" key')
        name = config["type"]
        validator = cls.get_validator(name) if isinstance(name, str) else None
        if validator is None:
            raise ValueError(f"No data validator found for {name}")
        return validator


class BaseConversationValidator(DataValidator):
    """Base class for conversation validators"""

    CONFIG_VALIDATION_RULES = {
        "defaults": {"min_turns": 1, "max_turns": 100, "sample_size": 100},
        "field_types": {"min_turns": int, "max_turns": int, "sample_size": int},
    }

    def __init__(self, config: Dict):
        super().__init__(config)
        self.min_turns = self.config["min_turns"]
        self.max_turns = self.config["max_turns"]
        self.sample_size = self.config["sample_size"]

    def validate(self, dataset: DJDataset) -> None:
        """Base validation for all conversation formats"""
        super().validate(dataset)

        for item in dataset.get(self.sample_size):
            self.validate_conversation(item)

    @abstractmethod
    def validate_conversation(self, data: Dict) -> None:
        """Validate specific conversation format"""


@DataValidatorRegistry.register("swift_messages")
class SwiftMessagesValidator(BaseConversationValidator):
    """Validator for Swift Messages conversation format.

    This validator ensures conversations follow the Swift Messages format with
    proper message structure and role assignments.

    Args:
        config (Dict): Configuration dictionary containing:
            min_turns (int, optional): Minimum number of messages.
                Defaults to 1.
            max_turns (int, optional): Maximum number of messages.
                Defaults to 100.
            sample_size (int, optional): Number of samples to validate.
                Defaults to 100.

    Example Format:
        .. code-block:: python

            {
                "messages": [
                    {"role": "system", "content": "<system>"},
                    {"role": "user", "content": "<query>"},
                    {"role": "assistant", "content": "<response>"},
                    ...
                ]
            }

    Raises:
        DataValidationError: If validation fails due to:
            - Missing 'messages' field
            - Invalid message structure
            - Invalid role values
            - Missing content
            - Message count outside allowed range
    """

    def validate_conversation(self, data: Dict) -> None:
        if "messages" not in data:
            raise DataValidationError("Missing 'messages' field")

        messages = data["messages"]
        if not isinstance(messages, list):
            raise DataValidationError("'messages' must be an array")

        if not (self.min_turns <= len(messages) <= self.max_turns):
            raise DataValidationError(
                f"Conversation must have between {self.min_turns} and " f"{self.max_turns} messages"
            )

        # each message should have a role and content
        # and role should be one of system, user, assistant
        for msg in messages:
            if "role" not in msg or msg["role"] is None:
                raise DataValidationError("Missing 'role' field")
            if msg["role"] not in ["system", "user", "assistant"]:
                raise DataValidationError("Invalid 'role' field")
            if "content" not in msg or msg["content"] is None:
                raise DataValidationError("Missing 'content' field")


@DataValidatorRegistry.register("dj_conversation")
class DataJuicerFormatValidator(BaseConversationValidator):
    """Validator for Data-Juicer default conversation format.

    This validator ensures conversations follow the Data-Juicer format with
    proper fields and structure.

    Args:
        config (Dict): Configuration dictionary containing:
            min_turns (int, optional): Minimum number of conversation turns.
                Defaults to 1.
            max_turns (int, optional): Maximum number of conversation turns.
                Defaults to 100.
            sample_size (int, optional): Number of samples to validate.
                Defaults to 100.

    Example Format:
        .. code-block:: python

            {
                "system": "<system>",  # Optional
                "instruction": "<query-inst>",
                "query": "<query2>",
                "response": "<response2>",
                "history": [  # Optional
                    ["<query1>", "<response1>"],
                    ...
                ]
            }

    Raises:
        DataValidationError: If validation fails due to:
            - Missing required fields
            - Invalid field types
            - Invalid conversation structure
            - Turn count outside allowed range
    """

    def validate_conversation(self, data: Dict) -> None:
        # Validate system if present
        if "system" in data:
            if not isinstance(data["system"], str):
                raise DataValidationError("'system' must be string")

        # Validate required fields
        for field in ["instruction", "query", "response"]:
            if field not in data:
                raise DataValidationError(f"Missing '{field}' field")
            if not isinstance(data[field], str):
                raise DataValidationError(f"'{field}' must be string")

        # Validate history if present
        if "history" in data:
            if not isinstance(data["history"], list):
                raise DataValidationError("'history' must be an array")

            # Count total turns including current query/response
            total_turns = len(data["history"]) + 1
            if not (self.min_turns <= total_turns <= self.max_turns):
                raise DataValidationError(
                    f"Conversation must have between {self.min_turns} and " f"{self.max_turns} turns including history"
                )

            # Validate each history turn
            for i, turn in enumerate(data["history"]):
                if not isinstance(turn, list) or len(turn) != 2:
                    raise DataValidationError(f"History turn {i} must be [query, response] pair")
                if not isinstance(turn[0], str):
                    raise DataValidationError(f"Query in history turn {i} must be string")
                if not isinstance(turn[1], str):
                    raise DataValidationError(f"Response in history turn {i} must be string")


@DataValidatorRegistry.register("code")
class CodeDataValidator(DataValidator):
    """Validator for code data"""

    CONFIG_VALIDATION_RULES = {"defaults": {"supported_languages": []}}

    def __init__(self, config: Dict):
        super().__init__(config)

        self.required_columns = ["code", "language"]
        self.supported_languages = self.config["supported_languages"]

    def validate(self, dataset: DJDataset) -> None:
        # Implement code-specific validation logic...
        pass


@DataValidatorRegistry.register("required_fields")
class RequiredFieldsValidator(DataValidator):
    """Validator that checks for required fields in dataset.

    This validator ensures that specified fields exist in the dataset and
    optionally checks their types and missing value ratios.

    Args:
        config (Dict): Configuration dictionary containing:
            required_fields (List[str]): List of field names that must exist
            field_types (Dict[str, type], optional): Map of field names to
            expected types allow_missing (float, optional): Maximum ratio of
            missing values allowed. Defaults to 0.0.

    Example Config:
        .. code-block:: python

            {
                "required_fields": ["field1", "field2"],
                "field_types": {"field1": str, "field2": int},
                "allow_missing": 0.0
            }

        Or from YAML:
        .. code-block:: yaml

            field_types:
              field1: 'str'
              field2: 'int'

    Raises:
        DataValidationError: If validation fails
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["required_fields"],
        "field_types": {
            "required_fields": (list, tuple),
            "field_types": dict,
            "allow_missing": (float, int),
            "sample_size": int,
        },
        "defaults": {"field_types": {}, "allow_missing": 0.0, "sample_size": 100},
    }

    # Mapping from type name strings to actual Python types
    TYPE_NAME_MAPPING: Dict[str, type] = {
        "str": str,
        "string": str,
        "int": int,
        "integer": int,
        "float": float,
        "bool": bool,
        "boolean": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "bytes": bytes,
    }

    def __init__(self, config: Dict):
        """
        Initialize validator with config

        Args:
            config: Dict containing:
                - required_fields: List of field names that must exist
                - field_types: Optional map of field names to expected types
                  (can be type objects or type name strings)
                - allow_missing: Optional float for max ratio missing allowed
        """
        super().__init__(config)

        self.required_fields = config["required_fields"]
        self.field_types = self.config["field_types"]
        # Default no missing allowed
        self.allow_missing = self.config["allow_missing"]
        self.sample_size = self.config["sample_size"]

    @classmethod
    def prepare_config(cls, config):
        prepared = super().prepare_config(config)
        prepared["field_types"] = cls._normalize_field_types(prepared["field_types"])
        return prepared

    @classmethod
    def _normalize_field_types(cls, field_types: Dict[str, object]) -> Dict[str, type]:
        """
        Convert field type specifications to actual Python type objects.

        Args:
            field_types: Dictionary mapping field names to types (as type
                objects or strings)

        Returns:
            Dictionary mapping field names to Python type objects

        Raises:
            DataValidationError: If an unknown type name string is provided
        """
        normalized = {}
        for field, type_spec in field_types.items():
            if isinstance(type_spec, type):
                normalized[field] = type_spec
            elif isinstance(type_spec, str):
                type_name = type_spec.lower()
                if type_name not in cls.TYPE_NAME_MAPPING:
                    supported_types = ", ".join(sorted(cls.TYPE_NAME_MAPPING.keys()))
                    raise DataValidationError(
                        f"Unknown type name '{type_spec}' for field " f"'{field}'. Supported types: {supported_types}"
                    )
                normalized[field] = cls.TYPE_NAME_MAPPING[type_name]
            else:
                raise DataValidationError(
                    f"Invalid type specification for field '{field}': "
                    f"expected type object or string, got {type(type_spec)}"
                )
        return normalized

    def validate(self, dataset: DJDataset) -> None:
        """
        Validate dataset has required fields with correct types

        Args:
            dataset: NestedDataset or RayDataset to validate

        Raises:
            DataValidationError: If validation fails
        """
        super().validate(dataset)

        # Check if fields exist in dataset
        available_fields = set(dataset.schema().columns)

        missing_fields = set(self.required_fields) - available_fields
        if missing_fields:
            raise DataValidationError(f"Dataset missing required fields: {missing_fields}")

        # Check field types and missing values
        for field in self.required_fields:
            # Get expected type if specified
            expected_type = self.field_types.get(field)

            # Sample head part of data for validation
            sample_values = dataset.get_column(field, self.sample_size)

            # Check for missing values
            missing_count = sum(1 for v in sample_values if v is None)
            missing_ratio = missing_count / len(sample_values)
            if missing_ratio > self.allow_missing:
                raise DataValidationError(
                    f"Field '{field}' has {missing_ratio:.1%} missing values, "
                    f"exceeding allowed {self.allow_missing:.1%}"
                )

            # Check types if specified
            if expected_type:
                invalid_types = [type(v) for v in sample_values if v is not None and not isinstance(v, expected_type)]
                if invalid_types:
                    raise DataValidationError(
                        f"Field '{field}' contains values of incorrect type. "
                        f"Expected {expected_type.__name__}, "
                        f"got {set(t.__name__ for t in invalid_types)}"
                    )
