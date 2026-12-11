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

def reconstruct_paragraphs(text: str) -> str:
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    
# Example usage (common in extracted PDF text)
sample_text ="                                                                         7\n\n\n\n            Table 3.1: Sentinel-2 Spectral Band Configuration and Utilization\n\n    Band ID        Spectral Region                  Spatial Res. (m)\n\n   B2             Blue (490 nm)                 10\n   B3            Green (560 nm)                10\n   B4           Red (665 nm)                  10\n   B8          NIR (842 nm)                  10\n    B11          SWIR-1 (1610 nm)              20\n    B12          SWIR-2 (2190 nm)              20\n\n\n\n\n\nFigure 3.1: Sentinel-2 SR single day multiband imagery (5 km × 5 km, Chennai) showing\n            spectral responses across bands B01–B12.\n\n\n3.3  Preprocessing and Monthly Compositing\n\n\nOne of the main problems for satellite monitoring of epidemiology is frequent cloud "

print(sample_text)