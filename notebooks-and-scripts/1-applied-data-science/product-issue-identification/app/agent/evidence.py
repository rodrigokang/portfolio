"""Evidence rules for named comparisons and customer quotations."""

import re


def named_pair(question, labels):
    """Resolve two explicit topic names or their unambiguous short forms."""
    text = question.casefold()
    if not re.search(r"\b(compare|versus|vs|comparison)\b", text):
        return []
    matches = []
    for label in labels:
        short = label.casefold().split(" or ")[0].removesuffix(" (residual)")
        aliases = {
            "limited durability": "durability",
            "poor value for money": "value for money",
        }
        term = aliases.get(short, short)
        match = re.search(r"\b" + re.escape(term) + r"\b", text)
        if match:
            matches.append((match.start(), label))
    return [name for _, name in sorted(matches)] if len(matches) == 2 else []


def wants_quote(question):
    return bool(re.search(r"\b(quot(?:e|es|ation|ations)|verbatim|customer comments?)\b",
                          question, re.I))


def summary(rows):
    """Format counts and shares directly from tool results."""
    lines = []
    for row in rows:
        lines.append(
            f"- {row['topic_label']} — {row['reviews']:,} reviews, "
            f"{row['products']:,} parent products, "
            f"{row['negative_share']:.2%} with one or two stars."
        )
        if row["topic_label"].endswith("(residual)"):
            lines.append("  This category groups broad complaints.")
    return "\n".join(lines)


def unsupported_quote(answer, evidence, labels):
    """Check double-quoted passages against labels and retrieved review text."""
    texts = [row["analysis_text"] for item in evidence
             if item["name"] == "get_representative_reviews" for row in item["result"]]
    for passage in re.findall(r'["“]([^"”]+)["”]', answer):
        if passage.rstrip(".,") in labels:
            continue
        if not any(passage in text for text in texts):
            return True
    return False
