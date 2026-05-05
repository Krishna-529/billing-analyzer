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
    totals = [float(item["value"]) for item in classified_amounts if item["type"] == "total_bill"]
    paids = [float(item["value"]) for item in classified_amounts if item["type"] == "paid"]
    dues = [float(item["value"]) for item in classified_amounts if item["type"] == "due"]

    if not totals or not paids or not dues:
        return True, None

    grand_total = max(totals)
    sum_paid = sum(paids)
    sum_due = sum(dues)
    if grand_total == 0:
        return True, None

    delta = abs((sum_paid + sum_due) - grand_total) / grand_total
    if delta <= 0.05:
        return True, None

    warning = {
        "math_check_failed": {
            "grand_total": grand_total,
            "sum_paid": sum_paid,
            "sum_due": sum_due,
            "delta": round(delta, 6),
        }
    }
    if settings.strict_mode:
        return False, warning

    return True, warning


def reconcile_amounts(
    classified_amounts: list[dict],
) -> tuple[list[dict], list[dict]]:
    warnings: list[dict] = []
    totals = [item for item in classified_amounts if item.get("type") == "total_bill"]
    paids = [item for item in classified_amounts if item.get("type") == "paid"]
    dues = [item for item in classified_amounts if item.get("type") == "due"]

    if any(len(items) > 1 for items in (totals, paids, dues)):
        return classified_amounts, warnings

    total_val = float(totals[0].get("value")) if totals else None
    paid_val = float(paids[0].get("value")) if paids else None
    due_val = float(dues[0].get("value")) if dues else None

    present = [total_val is not None, paid_val is not None, due_val is not None]
    if sum(present) == 2:
        if total_val is None:
            total_val = paid_val + due_val
            classified_amounts.append(
                {
                    "type": "total_bill",
                    "value": float(total_val),
                    "label_confidence": 0.75,
                    "inferred": True,
                }
            )
        elif paid_val is None:
            paid_val = total_val - due_val
            classified_amounts.append(
                {
                    "type": "paid",
                    "value": float(paid_val),
                    "label_confidence": 0.75,
                    "inferred": True,
                }
            )
        else:
            due_val = total_val - paid_val
            classified_amounts.append(
                {
                    "type": "due",
                    "value": float(due_val),
                    "label_confidence": 0.75,
                    "inferred": True,
                }
            )
        return classified_amounts, warnings

    if all(present):
        delta = abs((paid_val + due_val) - total_val)
        if delta > 1.0:
            warnings.append(
                {
                    "arithmetic_contradiction": {
                        "total": total_val,
                        "paid": paid_val,
                        "due": due_val,
                        "delta": round(delta, 2),
                    }
                }
            )

    return classified_amounts, warnings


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
