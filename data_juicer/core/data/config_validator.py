from typing import Dict

from data_juicer.utils.parameter_description import type_name


class ConfigValidationError(ValueError):
    """Custom exception for validation errors"""

    def __init__(self, message, field=None):
        super().__init__(message)
        self.field = field


class ConfigValidator:
    """Mixin class for configuration validation"""

    # Define validation rules for each strategy type
    CONFIG_VALIDATION_RULES = {
        "required_fields": [],  # Fields that must be present
        "optional_fields": [],  # Fields that are optional
        "field_types": {},  # Expected types for fields
        "custom_validators": {},  # Custom validation functions
    }

    def validate_config(self, ds_config: Dict) -> None:
        self.validate_rules(ds_config, self.CONFIG_VALIDATION_RULES)

    @staticmethod
    def validate_rules(ds_config: Dict, rules: Dict) -> None:
        """
        Validate the configuration dictionary.

        Args:
            ds_config: Configuration dictionary to validate

        Raises:
            ValidationError: If validation fails
        """
        # Check required fields
        missing_fields = [field for field in rules.get("required_fields", ()) if field not in ds_config]
        if missing_fields:
            raise ConfigValidationError(f"Missing required fields: {', '.join(missing_fields)}", missing_fields[0])

        # Optional fields
        # no need for any special checks

        # Check field types
        for field, expected_type in rules.get("field_types", {}).items():
            if field in ds_config:
                value = ds_config[field]
                if not isinstance(value, expected_type):
                    raise ConfigValidationError(
                        f"Field '{field}' must be of "
                        f"type '{type_name(expected_type)}', "
                        f"got '{type(value).__name__}'",
                        field,
                    )

        # Run custom validators
        for field, validator in rules.get("custom_validators", {}).items():
            if field in ds_config:
                try:
                    valid = validator(ds_config[field])
                except Exception as e:
                    raise ConfigValidationError(f"Validation failed for field '{field}': {e}", field) from e
                if valid is False:
                    raise ConfigValidationError(f"Validation failed for field '{field}'", field)
