from app.core.settings import settings


def anti_hallucination_filter(
    classified_amounts: list[dict[str, object]],
    normalized_amounts: list[float],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    warnings: list[dict[str, object]] = []
    filtered: list[dict[str, object]] = []

    for item in classified_amounts:
        value = float(item.get("value"))
        if _value_in_list(value, normalized_amounts):
            filtered.append(item)
        else:
            warnings.append({"hallucinated_value_rejected": [value]})

    return filtered, warnings


def math_integrity_check(
    classified_amounts: list[dict[str, object]],
) -> tuple[bool, dict[str, object] | None]:
    totals = _extract_by_type(classified_amounts)
    if not all(k in totals for k in ("total_bill", "paid", "due")):
        return True, None

    total = totals["total_bill"]
    paid = totals["paid"]
    due = totals["due"]
    if total == 0:
        return True, None

    delta = abs((paid + due) - total) / total
    if delta <= 0.05:
        return True, None

    warning = {
        "math_check_failed": {
            "total": total,
            "paid": paid,
            "due": due,
            "delta": round(delta, 6),
        }
    }
    if settings.strict_mode:
        return False, warning

    return True, warning


def _value_in_list(value: float, values: list[float]) -> bool:
    for candidate in values:
        if abs(candidate - value) <= 0.005:
            return True
    return False


def _extract_by_type(classified_amounts: list[dict[str, object]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in classified_amounts:
        label = str(item.get("type"))
        value = float(item.get("value"))
        if label in ("total_bill", "paid", "due"):
            result[label] = value
    return result
