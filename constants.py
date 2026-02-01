#!/usr/bin/env python3
"""
Constants and configuration for Hebrew corpus analysis.
"""

# ===== MODEL CONFIGURATION =====
MODEL_NAME = "dicta-il/dictabert-joint"
BATCH_SIZE = 10  # Process multiple sentences at once
MAX_LINES = 100  # Set to a number to limit processing (fallback for non-Bible/Mishna/Modern files)

# ===== LINGUISTIC FEATURES =====

# Subordinating conjunctions (מילות שעבוד)
SUBORDINATORS = ["ש", "אשר", "כי", "כאשר", "מאשר", "אם", "פן"]

# Gerund candidates (שמות פועל) - words that can be gerunds
GERUND_CANDIDATES = [
    "לצאת",
    "בצאת",
    "צאת",
    "לעשות",
    "בעשות",
    "עשות",
    "לשבת",
    "בשבת",
    "שבת",
    "ללכת",
    "בלכת",
    "לכת",
    "לתת",
    "בתת",
    "לקחת",
    "בקחת",
    "לדבר",
    "בדבר",
    "לאמור",
    "באמור",
    "לשמוע",
    "בשמוע",
    "לראות",
    "בראות",
    "למות",
    "במות",
    "להיות",
    "בהיות",
    "היות",
    "לאכול",
    "באכול",
    "לדעת",
    "בדעת",
    "לשוב",
    "בשוב",
]

# ===== OUTPUT DIRECTORY =====
OUTPUT_DIR = "output"

# ===== OUTPUT FILE NAMES =====
OUTPUT_CSV = "hebrew_linguistic_features.csv"


# ===== MODERN HEBREW SUB-GENRES =====
# Sub-folders within data/modern/ that represent different genres
# Maps folder names to canonical sub-genre names
MODERN_SUBGENRE_FOLDERS = {
    "news": "news",
    "literary": "literature",  # Folder is "literary" but we call it "literature"
    "literature": "literature",  # Also accept "literature" if folder is renamed
    "medical": "medical",
    "blogs": "blogs",
    "tapuz": "forums",  # Folder is "tapuz" but we call it "forums"
    "forums": "forums",  # Also accept "forums" if folder is renamed
}

# List of canonical sub-genre names (for source naming)
MODERN_SUBGENRES = ["news", "literature", "medical", "blogs", "forums"]

# ===== PROCESSING LIMITS =====
# Maximum sentences to process per modern sub-genre (to get ~3000 total across all sub-genres)
MODERN_SUBGENRE_LIMIT = 600  # 5 sub-genres × 600 = 3,000 sentences total

# ===== FEATURE COLUMN ORDER =====
FEATURE_COLUMNS = [
    "source",
    "text_id",
    "sentence_text",
    "length",
    "tree_depth",
    "structure_type",
    "count_gerunds",
    "count_infinitives",
    "count_subordinators",
    "noun_count",
    "verb_count",
    "adj_count",
    # Possessive structures
    "count_construct_state",
    "count_shel_possession",
    "construct_to_shel_ratio",
    # Specific subordinator counts
    "count_sh",
    "count_asher",
    "count_ki",
    "count_keasher",
    "count_measher",
    "count_im",
    "count_pen",
    # Specific subordinator frequencies (per 1000 words)
    "freq_sh",
    "freq_asher",
    "freq_ki",
    "freq_keasher",
    "freq_measher",
    "freq_im",
    "freq_pen",
]
