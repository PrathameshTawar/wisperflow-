"""Output safety guard for Drishti narration.

The VLM prompt tells the model never to give metric distances or declare a path
"clear"/"safe". A prompt is a request, not a guarantee, so this module enforces
the rule in code: any sentence that violates it is removed before the text is
spoken to a blind or low-vision user.
"""

import re

# A number followed by a distance unit (English + Hindi/Marathi), e.g. "2 meters", "5ft", "3 कदम".
_DISTANCE_UNITS = (
    r"(?:km|kilomet(?:er|re)s?|met(?:er|re)s?|m|cm|centimet(?:er|re)s?|"
    r"feet|foot|ft|inch(?:es)?|yards?|yd|miles?|steps?|paces?|"
    r"मीटर|मी|फीट|फुट|फूट|कदम|क़दम|क़दमों|कदमों|किलोमीटर|सेंटीमीटर|पाऊल|पावले)"
)
_NUMBER = r"(?:\d+(?:[.,]\d+)?|[०-९]+|one|two|three|four|five|six|seven|eight|nine|ten|a few|couple of)"
DISTANCE_PATTERN = re.compile(rf"\b{_NUMBER}\s*-?\s*{_DISTANCE_UNITS}(?![A-Za-z])", re.IGNORECASE)
# Unit written as a word without a number is also suspicious ("a meter away").
BARE_UNIT_PATTERN = re.compile(r"\b(?:met(?:er|re)s?|feet|foot|yards?)\s+(?:away|ahead|from)\b", re.IGNORECASE)

# Claims the system cannot support: it cannot reliably see glass doors, potholes or vehicles.
FALSE_SAFETY_PATTERN = re.compile(
    r"(?:path|way|road|route|walkway|area|hallway|corridor|street)\s+(?:is|looks|seems|appears)\s+"
    r"(?:clear|safe|free|open|unobstructed)"
    r"|safe\s+to\s+(?:walk|cross|proceed|move|go|step)"
    r"|no\s+(?:obstacles?|obstructions?|hazards?|dangers?|vehicles?)"
    r"|nothing\s+(?:in\s+your\s+way|blocking)"
    r"|(?:clear|safe)\s+to\s+(?:walk|cross|proceed|go)"
    r"|रास्ता\s+(?:साफ|खाली|सुरक्षित)"
    r"|सुरक्षित\s+(?:है|रूप)"
    r"|रस्ता\s+(?:मोकळा|सुरक्षित)",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+")

BLOCKED_REASON_DISTANCE = "metric_distance"
BLOCKED_REASON_SAFETY = "false_safety_claim"


def violation_reason(sentence: str) -> str | None:
    """Return why a sentence is unsafe to speak, or None if it is acceptable."""
    if DISTANCE_PATTERN.search(sentence) or BARE_UNIT_PATTERN.search(sentence):
        return BLOCKED_REASON_DISTANCE
    if FALSE_SAFETY_PATTERN.search(sentence):
        return BLOCKED_REASON_SAFETY
    return None


def enforce_narration_safety(text: str) -> tuple[str, list[str]]:
    """Strip sentences that give metric distances or claim a path is clear/safe.

    Returns (safe_text, reasons). `safe_text` is empty when every sentence was
    removed, in which case the caller should fall back to the local narration.
    """
    if not text or not text.strip():
        return "", []

    kept: list[str] = []
    reasons: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text.strip()):
        reason = violation_reason(sentence)
        if reason:
            reasons.append(reason)
        elif sentence.strip():
            kept.append(sentence.strip())
    return " ".join(kept), reasons
