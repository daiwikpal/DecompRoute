import ast
import math
import operator
from typing import Any


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate(node: ast.AST) -> int | float:
    """Evaluate a restricted arithmetic expression without eval()."""

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("Only numeric constants are allowed.")

        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("Non-finite numbers are not allowed.")

        return node.value

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)

        if operator_type not in _BINARY_OPERATORS:
            raise ValueError("Unsupported arithmetic operator.")

        left = _evaluate(node.left)
        right = _evaluate(node.right)

        if operator_type is ast.Pow and abs(right) > 100:
            raise ValueError("Exponent magnitude cannot exceed 100.")

        result = _BINARY_OPERATORS[operator_type](left, right)

        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not finite.")

        return result

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)

        if operator_type not in _UNARY_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        return _UNARY_OPERATORS[operator_type](
            _evaluate(node.operand)
        )

    raise ValueError(
        "Only numeric constants and basic arithmetic are supported."
    )


def verify_math_output(
    expression: str,
    claimed_result: int | float,
) -> dict[str, Any]:
    """Check a claimed arithmetic result against its expression."""

    if not isinstance(expression, str) or not expression.strip():
        return {
            "valid": False,
            "matches": False,
            "errors": ["Expression must be a non-empty string."],
        }

    if len(expression) > 200:
        return {
            "valid": False,
            "matches": False,
            "errors": ["Expression exceeds 200 characters."],
        }

    if (
        isinstance(claimed_result, bool)
        or not isinstance(claimed_result, (int, float))
        or not math.isfinite(claimed_result)
    ):
        return {
            "valid": False,
            "matches": False,
            "errors": ["Claimed result must be a finite number."],
        }

    try:
        tree = ast.parse(expression, mode="eval")

        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Expression is too complex.")

        computed = _evaluate(tree.body)

        matches = math.isclose(
            computed,
            claimed_result,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

        errors = [] if matches else [
            f"Claimed result {claimed_result} does not match "
            f"computed result {computed}."
        ]

        return {
            "valid": matches,
            "matches": matches,
            "expression": expression,
            "claimed_result": claimed_result,
            "computed_result": computed,
            "errors": errors,
        }

    except (SyntaxError, ValueError, TypeError, ArithmeticError,
            OverflowError, RecursionError) as exc:
        return {
            "valid": False,
            "matches": False,
            "expression": expression,
            "claimed_result": claimed_result,
            "errors": [f"Could not verify expression: {exc}"],
        }
