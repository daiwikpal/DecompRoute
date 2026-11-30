from typing import Any


def validate_classification_output(
    output: Any,
    allowed_labels: list[str],
) -> dict[str, Any]:
    """Validate a classification result's label and confidence."""

    errors = []

    if not isinstance(output, dict):
        return {
            "valid": False,
            "errors": ["Classification output must be an object."],
        }

    if not allowed_labels:
        errors.append("Allowed labels must not be empty.")

    label = output.get("label")
    confidence = output.get("confidence")

    if not isinstance(label, str):
        errors.append("Label must be a string.")
    elif label not in allowed_labels:
        errors.append(f"Label '{label}' is not an allowed label.")

    if confidence is not None:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            errors.append(
                "Confidence must be a number between 0 and 1."
            )

    return {
        "valid": not errors,
        "errors": errors,
        "label": label,
        "confidence": confidence,
    }
