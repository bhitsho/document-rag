import re


def fix_hyphenated_linebreaks(text: str) -> str:
    return re.sub(
        r"([a-zA-Z]+)-[ \t]*\r?\n[ \t]*([a-zA-Z]+)",
        r"\1\2",
        text
    )

def normalize_newlines(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")

def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text 

def reconstruct_paragraphs(text: str) -> str:
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def preprocess_prose(text: str) -> str:
    text = fix_hyphenated_linebreaks(text)
    text = normalize_whitespace(text)
    text = normalize_newlines(text)
    text = reconstruct_paragraphs(text)
    return text