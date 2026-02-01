#!/usr/bin/env python3
"""
Hebrew Corpus Analysis Script - Processes texts using DictaBERT-Joint model
Extracts specific linguistic features for research comparison.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import torch

from constants import (
    SUBORDINATORS,
    GERUND_CANDIDATES,
    MODEL_NAME,
    BATCH_SIZE,
    MAX_LINES,
    FEATURE_COLUMNS,
    OUTPUT_DIR,
    OUTPUT_CSV,
    MODERN_SUBGENRES,
    MODERN_SUBGENRE_LIMIT,
    MODERN_SUBGENRE_FOLDERS,
)


def load_model():
    """Load the DictaBERT-Joint model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model.to(device)
    model.eval()

    print("✓ Model loaded!")
    return tokenizer, model


def extract_features(
    response_json: Dict, source: str, text_id: str, sentence_text: str
) -> Dict:
    """
    Extract specific linguistic features from DictaBERT-Joint JSON response.

    Args:
        response_json: JSON response from the model
        source: Source corpus name
        text_id: Identifier for this text segment
        sentence_text: The original sentence text

    Returns:
        Dictionary with extracted features
    """
    features = {
        "source": source,
        "text_id": text_id,
        "sentence_text": sentence_text,
        "length": 0,
        "tree_depth": 0,
        "structure_type": "N/A",
        "count_gerunds": 0,
        "count_infinitives": 0,
        "count_subordinators": 0,
        "noun_count": 0,
        "verb_count": 0,
        "adj_count": 0,
        # Possessive structures
        "count_construct_state": 0,
        "count_shel_possession": 0,
        "construct_to_shel_ratio": 0.0,
        # Specific subordinator frequencies (raw counts)
        "count_sh": 0,
        "count_asher": 0,
        "count_ki": 0,
        "count_keasher": 0,
        "count_measher": 0,
        "count_im": 0,
        "count_pen": 0,
        # Specific subordinator frequencies (per 1000 words)
        "freq_sh": 0.0,
        "freq_asher": 0.0,
        "freq_ki": 0.0,
        "freq_keasher": 0.0,
        "freq_measher": 0.0,
        "freq_im": 0.0,
        "freq_pen": 0.0,
    }

    # Extract tokens
    tokens = response_json.get("tokens", [])
    if not tokens:
        return features

    features["length"] = len(tokens)

    # ===== SYNTAX - V1 vs V2 =====
    root_verb_idx = None
    subject_idx = None

    # Find root verb
    for i, token in enumerate(tokens):
        syntax = token.get("syntax", {})
        dep_func = syntax.get("dep_func", "")
        morph = token.get("morph", {})
        pos = morph.get("pos", "")

        if dep_func == "root" and pos == "VERB":
            root_verb_idx = i
            break

    # Find subject of root verb
    if root_verb_idx is not None:
        for i, token in enumerate(tokens):
            syntax = token.get("syntax", {})
            dep_head_idx = syntax.get("dep_head_idx", -1)
            dep_func = syntax.get("dep_func", "")

            if dep_head_idx == root_verb_idx and dep_func == "nsubj":
                subject_idx = i
                break

    # Determine structure type
    if root_verb_idx is not None and subject_idx is not None:
        if root_verb_idx < subject_idx:
            features["structure_type"] = "V1"
        elif root_verb_idx > subject_idx:
            features["structure_type"] = "V2"
        else:
            features["structure_type"] = "N/A"
    elif root_verb_idx is not None:
        features["structure_type"] = "No_Subject"
    else:
        features["structure_type"] = "N/A"

    # ===== SYNTAX - TREE DEPTH =====
    # Build dependency tree and calculate max depth
    children = {i: [] for i in range(len(tokens))}
    root_node = None

    for i, token in enumerate(tokens):
        syntax = token.get("syntax", {})
        dep_head_idx = syntax.get("dep_head_idx", -1)

        if dep_head_idx == -1:
            root_node = i
        elif 0 <= dep_head_idx < len(tokens):
            children[dep_head_idx].append(i)

    def get_depth(node_idx: int, visited: set) -> int:
        if node_idx in visited or node_idx is None:
            return 0
        visited.add(node_idx)
        if not children[node_idx]:
            return 1
        return 1 + max(
            (get_depth(child, visited) for child in children[node_idx]), default=0
        )

    if root_node is not None:
        features["tree_depth"] = get_depth(root_node, set())

    # ===== MORPHOLOGY - GERUNDS vs INFINITIVES =====
    gerund_count = 0
    infinitive_count = 0

    # Precompute incoming nsubj edges for each token (who has a subject attached)
    incoming_nsubj = set()
    for i, token in enumerate(tokens):
        syntax = token.get("syntax", {})
        dep_head_idx = syntax.get("dep_head_idx", -1)
        dep_func = syntax.get("dep_func", "")
        if dep_func == "nsubj" and 0 <= dep_head_idx < len(tokens):
            incoming_nsubj.add(dep_head_idx)

    for idx, token in enumerate(tokens):
        token_text = token.get("token", "")
        morph = token.get("morph", {})
        pos = morph.get("pos", "")
        feats = morph.get("feats", {}) or {}
        syntax = token.get("syntax", {})
        dep_func = syntax.get("dep_func", "")

        # Check for infinitive: starts with 'ל', is VERB, no person/gender/number, and no incoming nsubj
        if token_text.startswith("ל") and pos == "VERB":
            has_person = "Person" in feats
            has_gender = "Gender" in feats
            has_number = "Number" in feats
            has_incoming_nsubj = idx in incoming_nsubj

            if (
                not has_person
                and not has_gender
                and not has_number
                and not has_incoming_nsubj
            ):
                infinitive_count += 1

        # Check for gerund: candidate and (pronominal suffix OR has incoming nsubj)
        if token_text in GERUND_CANDIDATES:
            # Heuristics for pronominal suffix
            has_suffix_flag = morph.get("suffix", False)
            has_suffix_feat = any(
                "Suff" in str(k) or "Suff" in str(v) or "Pron" in str(v)
                for k, v in feats.items()
            )
            has_suffix = has_suffix_flag or has_suffix_feat
            has_incoming_nsubj = idx in incoming_nsubj

            if has_suffix or has_incoming_nsubj:
                gerund_count += 1

    features["count_gerunds"] = gerund_count
    features["count_infinitives"] = infinitive_count

    # ===== SUBORDINATORS =====
    subordinator_count = 0
    for token in tokens:
        token_text = token.get("token", "")
        if token_text in SUBORDINATORS:
            subordinator_count += 1

    features["count_subordinators"] = subordinator_count

    # ===== GENERAL COUNTS =====
    noun_count = 0
    verb_count = 0
    adj_count = 0

    for token in tokens:
        morph = token.get("morph", {})
        pos = morph.get("pos", "")

        if pos == "NOUN" or pos == "PROPN":
            noun_count += 1
        elif pos == "VERB":
            verb_count += 1
        elif pos == "ADJ":
            adj_count += 1

    features["noun_count"] = noun_count
    features["verb_count"] = verb_count
    features["adj_count"] = adj_count

    # ===== POSSESSIVE STRUCTURES =====
    construct_count = 0
    shel_count = 0

    # Precompute which tokens are heads of compound relationships
    # (tokens that have dependents with compound-related dependency functions)
    compound_heads = set()
    for idx, token in enumerate(tokens):
        syntax = token.get("syntax", {})
        dep_head_idx = syntax.get("dep_head_idx", -1)
        dep_func = syntax.get("dep_func", "")
        # If this token is a dependent in a compound relationship, mark its head
        if dep_func in ["nmod", "compound", "compound:smixut"] and 0 <= dep_head_idx < len(tokens):
            compound_heads.add(dep_head_idx)

    for idx, token in enumerate(tokens):
        token_text = token.get("token", "")
        morph = token.get("morph", {})
        pos = morph.get("pos", "")
        feats = morph.get("feats", {}) or {}
        syntax = token.get("syntax", {})
        dep_func = syntax.get("dep_func", "")
        lemma = morph.get("lemma", "")  # Try to get lemma if available

        # Count construct state nouns
        # Check for morphological features indicating construct state
        is_construct_morph = (
            "State" in feats and "Construct" in str(feats.get("State", ""))
        ) or (
            "State=Construct" in str(feats) or "Construct" in str(feats)
        )
        
        # Check for dependency labels that imply compound noun (smichut)
        # A noun is in construct state if:
        # 1. It has a dependent with compound-related dependency, OR
        # 2. It is itself a dependent in a compound relationship
        is_construct_dep = (
            idx in compound_heads  # This noun is the head of a compound
            or dep_func in ["nmod", "compound", "compound:smixut"]  # This noun is dependent in compound
        )
        
        # If it's a noun and has construct state indicators
        if (pos == "NOUN" or pos == "PROPN") and (is_construct_morph or is_construct_dep):
            construct_count += 1

        # Count 'של' (shel) occurrences
        # Check both token text and lemma
        if token_text == "של" or lemma == "של":
            shel_count += 1

    features["count_construct_state"] = construct_count
    features["count_shel_possession"] = shel_count
    
    # Calculate construct to shel ratio
    if shel_count > 0:
        features["construct_to_shel_ratio"] = construct_count / shel_count
    else:
        features["construct_to_shel_ratio"] = (
            float("inf") if construct_count > 0 else 0.0
        )

    # ===== SPECIFIC SUBORDINATOR FREQUENCIES =====
    # Map of subordinators to their feature names
    subordinator_map = {
        "ש": ("count_sh", "freq_sh"),
        "אשר": ("count_asher", "freq_asher"),
        "כי": ("count_ki", "freq_ki"),
        "כאשר": ("count_keasher", "freq_keasher"),
        "מאשר": ("count_measher", "freq_measher"),
        "אם": ("count_im", "freq_im"),
        "פן": ("count_pen", "freq_pen"),
    }

    # Count each subordinator
    for token in tokens:
        token_text = token.get("token", "")
        if token_text in subordinator_map:
            count_key, freq_key = subordinator_map[token_text]
            features[count_key] = features.get(count_key, 0) + 1

    # Calculate frequencies per 1000 words
    word_count = features["length"]
    if word_count > 0:
        for subord, (count_key, freq_key) in subordinator_map.items():
            count = features.get(count_key, 0)
            features[freq_key] = (count / word_count) * 1000.0

    return features


def analyze_batch(texts: List[str], tokenizer, model) -> List[Dict]:
    """
    Analyze a batch of texts at once (much faster!).
    """
    if not texts:
        return []

    try:
        with torch.no_grad():
            # The model's predict method can handle lists
            results = model.predict(
                texts, tokenizer=tokenizer, output_style="json"  # List of texts
            )

            # If single result, wrap in list
            if isinstance(results, dict):
                return [results]
            return results
    except Exception as e:
        print(f"Error in batch: {e}")
        # Fallback to individual processing
        results = []
        for text in texts:
            try:
                result = model.predict(text, tokenizer=tokenizer, output_style="json")
                results.append(result)
            except:
                results.append(None)
        return results


def parse_xml_file(xml_file: Path) -> List[str]:
    """Extract verses from XML file (Tanach format)."""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Find all verse elements (<v n="...">)
        verses = root.findall(".//v")

        lines = []
        for verse in verses:
            # Extract all word elements within this verse
            words = verse.findall(".//w")
            # Join words with spaces to form the verse text
            verse_text = " ".join([word.text.strip() for word in words if word.text])
            if verse_text:
                lines.append(verse_text)

        return lines
    except Exception as e:
        print(f"  ⚠️  Error parsing XML {xml_file.name}: {e}")
        return []


def read_text_file(text_file: Path) -> List[str]:
    """Read text file with encoding fallback."""
    try:
        with open(text_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    except UnicodeDecodeError:
        try:
            with open(text_file, "r", encoding="cp1255") as f:
                lines = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"  ⚠️  Error reading {text_file.name}: {e}")
            return []
    return lines


def get_processed_files(csv_file: Path) -> Dict[str, float]:
    """Get dictionary of already processed files and their modification times."""
    processed = {}
    if not csv_file.exists():
        return processed

    try:
        df = pd.read_csv(csv_file)
        if "text_id" not in df.columns:
            return processed

        # Extract file names from text_id (format: filename_line_123)
        for text_id in df["text_id"].unique():
            # Extract base filename (before _line_)
            if "_line_" in text_id:
                file_stem = text_id.split("_line_")[0]
                # Find the actual file to get its modification time
                # We'll track this by checking all possible files
                processed[file_stem] = None  # Placeholder, will update with mtime
    except Exception as e:
        print(f"  ⚠️  Error reading processed files: {e}")

    return processed


def should_process_file(
    file_path: Path, processed_files: Dict[str, float], csv_file: Path, base_dir: Path = None
) -> bool:
    """Check if file should be processed (new or modified)."""
    # For nested files (Mishna, modern sub-genres), use relative path
    # For flat files (Bible), use just the stem
    if base_dir and file_path.parent != base_dir:
        # Nested file: use relative path (matching text_id format)
        rel_path = file_path.relative_to(base_dir)
        file_key = str(rel_path).replace("/", "_").replace("\\", "_")
    else:
        # Flat file: use just the stem
        file_key = file_path.stem

    # If file not in processed list, process it
    if file_key not in processed_files:
        return True

    # Check if file was modified since last processing
    file_mtime = file_path.stat().st_mtime

    # If we have CSV, check if file was modified after CSV was created
    if csv_file.exists():
        csv_mtime = csv_file.stat().st_mtime
        if file_mtime > csv_mtime:
            return True

    # File already processed and not modified
    return False


def process_corpus_fast(
    data_dir: Path,
    source_name: str,
    tokenizer,
    model,
    processed_files: Dict[str, float] = None,
    csv_file: Path = None,
) -> List[Dict]:
    """Process files in batches for speed. Supports incremental processing."""
    all_features = []

    if not data_dir.exists():
        print(f"Warning: {data_dir} does not exist. Skipping.")
        return all_features
    
    # Store base directory for relative path calculation
    base_dir = data_dir

    # Load existing text_ids to skip already processed sentences
    existing_text_ids = set()
    if csv_file is not None and csv_file.exists():
        try:
            existing_df = pd.read_csv(csv_file)
            if "text_id" in existing_df.columns and "source" in existing_df.columns:
                # Only get text_ids from the same source
                existing_text_ids = set(
                    existing_df[existing_df["source"] == source_name]["text_id"].unique()
                )
        except Exception as e:
            print(f"  ⚠️  Could not read existing CSV for text_id check: {e}")

    # Find all text and XML files
    # For mishna and modern sub-genres, recursively search subdirectories
    if source_name == "mishna" or source_name.startswith("modern_"):
        text_files = list(data_dir.glob("**/*.txt")) + list(data_dir.glob("**/*.txt.gz"))
    else:
        text_files = list(data_dir.glob("*.txt")) + list(data_dir.glob("*.txt.gz"))
    xml_files = list(data_dir.glob("*.xml")) + list(data_dir.glob("**/*.xml"))
    all_files = text_files + xml_files

    if not all_files:
        print(f"Warning: No text or XML files in {data_dir}")
        return all_features

    # Filter files for incremental processing
    if processed_files is not None and csv_file is not None:
        files_to_process = [
            f for f in all_files if should_process_file(f, processed_files, csv_file, base_dir)
        ]
        skipped = len(all_files) - len(files_to_process)
        if skipped > 0:
            print(f"  ⏭️  Skipping {skipped} already processed file(s)")
    else:
        files_to_process = all_files

    if not files_to_process:
        print(f"  ✓ All files in {source_name} already processed (no changes detected)")
        return all_features

    print(
        f"\nProcessing {source_name} corpus ({len(files_to_process)} new/changed files, {len(all_files)} total)..."
    )
    if existing_text_ids:
        print(f"  📋 Found {len(existing_text_ids)} already processed sentences for {source_name}")

    skipped_sentences = 0
    # Track total sentences processed for modern sub-genres (to limit per sub-genre, not per file)
    total_sentences_processed = 0
    is_modern_subgenre = source_name.startswith("modern_")
    
    for file_path in tqdm(files_to_process, desc=f"Files in {source_name}"):
        # Check if we've reached the limit for this modern sub-genre
        if is_modern_subgenre and total_sentences_processed >= MODERN_SUBGENRE_LIMIT:
            print(f"  ✓ Reached limit of {MODERN_SUBGENRE_LIMIT} sentences for {source_name}, skipping remaining files")
            break
            
        try:
            # Determine file type and read accordingly
            if file_path.suffix == ".xml":
                lines = parse_xml_file(file_path)
            else:
                lines = read_text_file(file_path)

            if not lines:
                print(f"  ⚠️  No content extracted from {file_path.name}")
                continue

            # Limit lines per file if needed
            # Use 400 for Bible files (5 files × 400 = 2,000 total)
            # Use 4 for Mishna files (~511 files × 4 ≈ 2,044, matching Bible amount)
            # For modern sub-genres, limit is applied at sub-genre level (total), not per file
            if source_name == "bible":
                limit_per_file = 400  # 5 files × 400 = 2,000 sentences
            elif source_name == "mishna":
                limit_per_file = 4  # ~511 files × 4 ≈ 2,044 sentences (matching Bible amount)
            elif is_modern_subgenre:
                # For modern sub-genres, calculate how many more we can process from this file
                remaining_quota = MODERN_SUBGENRE_LIMIT - total_sentences_processed
                limit_per_file = min(len(lines), remaining_quota) if remaining_quota > 0 else 0
            else:
                limit_per_file = MAX_LINES
            
            if limit_per_file and limit_per_file < len(lines):
                lines = lines[:limit_per_file]
                if is_modern_subgenre:
                    print(f"  (Limited to {limit_per_file} lines from this file, {total_sentences_processed} total processed so far)")
                else:
                    print(f"  (Limited to {limit_per_file} lines for testing)")

            print(f"  Processing {len(lines)} lines from {file_path.name}...")

            # Process in batches
            batch_features = []
            limit_reached = False
            for i in tqdm(
                range(0, len(lines), BATCH_SIZE),
                desc=f"  {file_path.name}",
                leave=False,
            ):
                # Check limit before processing batch
                if is_modern_subgenre and total_sentences_processed >= MODERN_SUBGENRE_LIMIT:
                    limit_reached = True
                    break
                    
                batch = lines[i : i + BATCH_SIZE]

                # Analyze batch
                results = analyze_batch(batch, tokenizer, model)

                # Extract features for each result
                for j, result in enumerate(results):
                    if result is None:
                        continue

                    # Check limit for modern sub-genres (before processing each sentence)
                    if is_modern_subgenre and total_sentences_processed >= MODERN_SUBGENRE_LIMIT:
                        limit_reached = True
                        break

                    line_num = i + j + 1
                    # For nested files (like mishna or modern sub-genres), include relative path in text_id
                    if (source_name == "mishna" or source_name.startswith("modern_")) and file_path.parent != base_dir:
                        rel_path = file_path.relative_to(base_dir)
                        # Replace path separators with underscores for text_id
                        path_str = str(rel_path).replace("/", "_").replace("\\", "_")
                        text_id = f"{path_str}_line_{line_num}"
                    else:
                        text_id = f"{file_path.stem}_line_{line_num}"
                    
                    # Skip if this sentence was already processed
                    if text_id in existing_text_ids:
                        skipped_sentences += 1
                        continue
                    
                    sentence_text = (
                        batch[j] if j < len(batch) else result.get("text", "")
                    )
                    features = extract_features(
                        result, source_name, text_id, sentence_text
                    )
                    batch_features.append(features)
                    total_sentences_processed += 1
                
                if limit_reached:
                    break

            all_features.extend(batch_features)
            print(f"  ✓ Processed {len(batch_features)} new lines from {file_path.name}")
            if is_modern_subgenre:
                print(f"  📊 Total processed for {source_name}: {total_sentences_processed}/{MODERN_SUBGENRE_LIMIT}")
            
            # Break out of file loop if limit reached
            if limit_reached:
                break

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            import traceback

            traceback.print_exc()
            continue
    
    if skipped_sentences > 0:
        print(f"  ⏭️  Skipped {skipped_sentences} already processed sentences")
    
    if is_modern_subgenre:
        print(f"  ✓ Finished processing {source_name}: {total_sentences_processed} sentences processed (limit: {MODERN_SUBGENRE_LIMIT})")

    return all_features


def main():
    """Main function."""
    print("=" * 70)
    print("Hebrew Corpus Analysis - Research Features")
    print("=" * 70)

    if MAX_LINES:
        print(f"⚠️  LIMITED MODE: Processing max {MAX_LINES} lines per file")
        print("   (Bible files: 400 lines per file = ~2,000 total)")
        print("   (Mishna files: 4 lines per file = ~2,000 total)")
        print("   (Modern sub-genres: {MODERN_SUBGENRE_LIMIT} sentences per sub-genre = ~{total} total)".format(
            MODERN_SUBGENRE_LIMIT=MODERN_SUBGENRE_LIMIT,
            total=MODERN_SUBGENRE_LIMIT * len(MODERN_SUBGENRES)
        ))
        print("   (Set MAX_LINES = None in script to process all)")

    # Load model
    try:
        tokenizer, model = load_model()
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return

    # Test
    print("\nTesting...")
    test_result = analyze_batch(["בראשית ברא"], tokenizer, model)
    if test_result:
        print("✓ Test successful!")
    else:
        print("✗ Test failed")
        return

    # Process
    base_dir = Path(__file__).parent
    output_dir = base_dir / OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)  # Create output directory if it doesn't exist
    output_file = output_dir / OUTPUT_CSV

    # Load existing data for incremental processing
    existing_df = None
    processed_files = {}
    if output_file.exists():
        try:
            existing_df = pd.read_csv(output_file)
            print(f"\n📂 Found existing data: {len(existing_df)} rows")
            # Build set of processed file stems
            if "text_id" in existing_df.columns:
                for text_id in existing_df["text_id"].unique():
                    if "_line_" in text_id:
                        file_stem = text_id.split("_line_")[0]
                        processed_files[file_stem] = None
            print(f"  Found {len(processed_files)} previously processed files")
        except Exception as e:
            print(f"  ⚠️  Could not read existing CSV: {e}")
            existing_df = None

    # Process Bible and Mishna
    data_dirs = {
        "bible": base_dir / "data" / "bible",
        "mishna": base_dir / "data" / "mishna",
    }

    # Process new/changed files for Bible and Mishna
    new_results = []
    for source_name, data_dir in data_dirs.items():
        features = process_corpus_fast(
            data_dir, source_name, tokenizer, model, processed_files, output_file
        )
        new_results.extend(features)

    # Process Modern Hebrew sub-genres
    modern_base_dir = base_dir / "data" / "modern"
    if modern_base_dir.exists():
        print(f"\n📁 Processing Modern Hebrew sub-genres from: {modern_base_dir}")
        # Check for actual folder names and map to canonical sub-genre names
        for folder_name, canonical_name in MODERN_SUBGENRE_FOLDERS.items():
            subgenre_dir = modern_base_dir / folder_name
            if subgenre_dir.exists() and subgenre_dir.is_dir():
                source_name = f"modern_{canonical_name}"
                print(f"  📂 Found folder '{folder_name}' → processing as '{source_name}'")
                features = process_corpus_fast(
                    subgenre_dir, source_name, tokenizer, model, processed_files, output_file
                )
                new_results.extend(features)
            # Don't print warning if folder doesn't exist - it's normal if not all sub-genres are present
    else:
        print(f"\n⚠️  Modern Hebrew directory not found: {modern_base_dir}")

    # Combine with existing data
    if existing_df is not None and len(new_results) > 0:
        print(
            f"\n📊 Combining {len(new_results)} new rows with {len(existing_df)} existing rows..."
        )
        new_df = pd.DataFrame(new_results)
        df = pd.concat([existing_df, new_df], ignore_index=True)
        # Remove duplicates based on text_id (in case file was reprocessed)
        df = df.drop_duplicates(subset=["text_id"], keep="last")
        print(f"  ✓ Total rows after deduplication: {len(df)}")
    elif existing_df is not None:
        print(
            f"\n✓ No new files to process. Using existing data ({len(existing_df)} rows)."
        )
        df = existing_df
    elif len(new_results) > 0:
        df = pd.DataFrame(new_results)
    else:
        print("\nNo results to save.")
        return

    # Ensure columns are in the specified order
    existing_cols = [col for col in FEATURE_COLUMNS if col in df.columns]
    other_cols = [col for col in df.columns if col not in FEATURE_COLUMNS]
    df = df[existing_cols + other_cols]

    # Save
    df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"\n✓ Complete!")
    if len(new_results) > 0:
        print(f"✓ Processed {len(new_results)} new text segments")
    print(f"✓ Total rows in dataset: {len(df)}")
    print(f"✓ Saved to: {output_file}")

    # Display organized tables
    print("\n" + "=" * 70)
    print("ORGANIZED DATA SUMMARY")
    print("=" * 70)

    # Summary by source
    summary_cols = [
        "length",
        "tree_depth",
        "count_gerunds",
        "count_infinitives",
        "count_subordinators",
        "noun_count",
        "verb_count",
        "adj_count",
    ]
    summary = df.groupby("source")[summary_cols].agg(["mean", "sum"]).round(2)
    print("\nSummary Statistics by Source:")
    print(summary)

    # Structure type distribution
    print("\nStructure Type Distribution:")
    structure_dist = pd.crosstab(df["source"], df["structure_type"], margins=True)
    print(structure_dist)

    # Structure percentages
    print("\nStructure Type Percentages:")
    structure_pct = (
        pd.crosstab(df["source"], df["structure_type"], normalize="index") * 100
    )
    print(structure_pct.round(2))

    print(f"\n📊 Preview of data (first 5 rows):")
    print(df.head().to_string(index=False))

    print(f"\n💡 Tip: Run 'python3 organize_data.py' for more detailed tables")
    print(f"💡 Tip: Run 'python3 display_results.py' for comprehensive analysis")


if __name__ == "__main__":
    main()
