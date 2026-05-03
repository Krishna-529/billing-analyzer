from app.models.final import FinalAmount


def attach_provenance(
    raw_text: str,
    classified_amounts: list[dict[str, object]],
    normalized_spans: list[dict[str, object]],
) -> tuple[list[FinalAmount], list[dict[str, object]]]:
    warnings: list[dict[str, object]] = []
    span_lookup = {int(item["span_id"]): item for item in normalized_spans}
    results: list[FinalAmount] = []

    for item in classified_amounts:
        span_id = int(item.get("span_id", -1))
        span = span_lookup.get(span_id)
        if not span:
            source = "unresolved"
            warnings.append({"provenance_unresolved": [float(item.get("value"))]})
        else:
            source = _extract_source(raw_text, span)
            if source == "unresolved":
                warnings.append({"provenance_unresolved": [float(item.get("value"))]})

        results.append(
            FinalAmount(
                type=str(item.get("type")),
                value=float(item.get("value")),
                source=source,
            )
        )

    return results, warnings


def _extract_source(raw_text: str, span: dict[str, object]) -> str:
    start = max(int(span["start"]) - 20, 0)
    end = int(span["end"])
    snippet = raw_text[start:end]
    snippet = snippet.strip()

    if snippet and snippet in raw_text:
        return f"text: '{snippet}'"
    return "unresolved"
