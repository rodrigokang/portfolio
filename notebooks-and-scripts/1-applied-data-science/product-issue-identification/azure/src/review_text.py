"""Text normalisation shared by training and the prediction service."""

import html
import re


url_pattern = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
html_tag_pattern = re.compile(r"<[^>]+>")
platform_token_pattern = re.compile(r"\[\[(?:VIDEOID|IMAGEID):[^\]]+\]\]", flags=re.IGNORECASE)
non_word_pattern = re.compile(r"[^a-z0-9']+")
space_pattern = re.compile(r"\s+")
contractions = {
    r"\bcan't\b": "can not",
    r"\bwon't\b": "will not",
    r"\bdidn't\b": "did not",
    r"\bdoesn't\b": "does not",
    r"\bdon't\b": "do not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhasn't\b": "has not",
    r"\bhaven't\b": "have not",
    r"\bhadn't\b": "had not",
    r"\bwouldn't\b": "would not",
    r"\bcouldn't\b": "could not",
    r"\bshouldn't\b": "should not",
}


def normalise_review_text(text: str) -> str:
    """
    Clean and standardise review text for natural language processing.

    Inputs:
    -------
    text : str
        Raw review text.

    Outputs:
    --------
    str
        Normalised review text ready for feature extraction.
    """
    normalised = (
        html.unescape(str(text))
        .replace("’", "'")
        .replace("`", "'")
    )

    normalised = platform_token_pattern.sub(" ", normalised)
    normalised = url_pattern.sub(" ", normalised)
    normalised = html_tag_pattern.sub(" ", normalised).lower()

    for pattern, replacement in contractions.items():
        normalised = re.sub(pattern, replacement, normalised)

    normalised = non_word_pattern.sub(" ", normalised)

    return space_pattern.sub(" ", normalised).strip()
