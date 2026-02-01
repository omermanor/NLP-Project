#!/usr/bin/env python3
"""
Organize the processed data into well-formatted tables and save to multiple formats.
"""

import pandas as pd
from pathlib import Path


def organize_data(csv_file="output/hebrew_linguistic_features.csv"):
    """Organize data into readable tables and save in multiple formats."""

    # Load data
    df = pd.read_csv(csv_file)

    print("Organizing data into tables...")

    # ===== 1. SUMMARY TABLE BY SOURCE =====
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

    summary_stats = (
        df.groupby("source")[summary_cols]
        .agg(
            {
                "length": ["mean", "sum", "count"],
                "tree_depth": "mean",
                "count_gerunds": "sum",
                "count_infinitives": "sum",
                "count_subordinators": "sum",
                "noun_count": "sum",
                "verb_count": "sum",
                "adj_count": "sum",
            }
        )
        .round(2)
    )

    # Flatten column names
    summary_stats.columns = [
        "_".join(col).strip() for col in summary_stats.columns.values
    ]
    summary_stats = summary_stats.reset_index()

    # ===== 2. STRUCTURE TYPE TABLE =====
    structure_table = pd.crosstab(df["source"], df["structure_type"], margins=True)
    structure_table_pct = (
        pd.crosstab(df["source"], df["structure_type"], normalize="index") * 100
    )

    # ===== 3. DETAILED DATA TABLE (organized) =====
    detailed_table = df[
        [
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
        ]
    ].copy()

    # ===== 4. FEATURE RATIOS TABLE =====
    ratio_data = []
    for source in df["source"].unique():
        source_df = df[df["source"] == source]
        ratios = {
            "source": source,
            "sentences": len(source_df),
            "avg_length": source_df["length"].mean(),
            "avg_tree_depth": source_df["tree_depth"].mean(),
            "gerund_infinitive_ratio": (
                source_df["count_gerunds"].sum() / source_df["count_infinitives"].sum()
                if source_df["count_infinitives"].sum() > 0
                else 0
            ),
            "verb_noun_ratio": (
                source_df["verb_count"].sum() / source_df["noun_count"].sum()
                if source_df["noun_count"].sum() > 0
                else 0
            ),
            "subordinator_rate": source_df["count_subordinators"].sum()
            / len(source_df),
            "v1_percentage": (source_df["structure_type"] == "V1").sum()
            / len(source_df)
            * 100,
            "v2_percentage": (source_df["structure_type"] == "V2").sum()
            / len(source_df)
            * 100,
        }
        ratio_data.append(ratios)

    ratio_table = pd.DataFrame(ratio_data).round(3)

    # ===== SAVE TO FILES =====
    base_dir = Path(csv_file).parent
    statistics_dir = base_dir / "statistics"
    statistics_dir.mkdir(
        exist_ok=True
    )  # Create statistics directory if it doesn't exist

    # Save summary
    summary_file = statistics_dir / "summary_by_source.csv"
    summary_stats.to_csv(summary_file, index=False)
    print(f"✓ Saved summary to: {summary_file}")

    # Save structure type distribution
    structure_file = statistics_dir / "structure_type_distribution.csv"
    structure_table.to_csv(structure_file)
    print(f"✓ Saved structure distribution to: {structure_file}")

    # Save structure percentages
    structure_pct_file = statistics_dir / "structure_type_percentages.csv"
    structure_table_pct.to_csv(structure_pct_file)
    print(f"✓ Saved structure percentages to: {structure_pct_file}")

    # Save ratios
    ratio_file = statistics_dir / "feature_ratios.csv"
    ratio_table.to_csv(ratio_file, index=False)
    print(f"✓ Saved feature ratios to: {ratio_file}")

    # Save organized detailed table
    organized_file = statistics_dir / "organized_data.csv"
    detailed_table.to_csv(organized_file, index=False)
    print(f"✓ Saved organized data to: {organized_file}")

    # ===== 5. MODERN HEBREW SIMILARITY STATISTICS =====
    similarity_summary_file = statistics_dir / "modern_similarity_summary.csv"
    if similarity_summary_file.exists():
        similarity_df = pd.read_csv(similarity_summary_file)
        
        # Create a nicely formatted similarity statistics table
        similarity_stats = []
        
        # Process each sub-genre
        for _, row in similarity_df.iterrows():
            subgenre = row['subgenre']
            if subgenre == 'all_modern':
                continue  # Skip the all_modern row, we'll add it at the end
            
            similarity_stats.append({
                'subgenre': subgenre.upper(),
                'total_sentences': int(row['total_sentences']),
                'bible_like_count': int(row['bible_like_count']),
                'bible_like_percent': round(row['bible_like_percent'], 2),
                'mishna_like_count': int(row['mishna_like_count']),
                'mishna_like_percent': round(row['mishna_like_percent'], 2),
                'avg_bible_similarity': round(row['avg_bible_probability'], 2),
                'avg_mishna_similarity': round(row['avg_mishna_probability'], 2),
                'conclusion': 'BIBLICAL HEBREW' if row['bible_like_percent'] > 50 else 'MISHNAIC HEBREW'
            })
        
        # Add overall modern Hebrew conclusion
        all_modern_row = similarity_df[similarity_df['subgenre'] == 'all_modern'].iloc[0]
        similarity_stats.insert(0, {
            'subgenre': 'ALL MODERN HEBREW',
            'total_sentences': int(all_modern_row['total_sentences']),
            'bible_like_count': int(all_modern_row['bible_like_count']),
            'bible_like_percent': round(all_modern_row['bible_like_percent'], 2),
            'mishna_like_count': int(all_modern_row['mishna_like_count']),
            'mishna_like_percent': round(all_modern_row['mishna_like_percent'], 2),
            'avg_bible_similarity': round(all_modern_row['avg_bible_probability'], 2),
            'avg_mishna_similarity': round(all_modern_row['avg_mishna_probability'], 2),
            'conclusion': 'BIBLICAL HEBREW' if all_modern_row['bible_like_percent'] > 50 else 'MISHNAIC HEBREW'
        })
        
        similarity_stats_df = pd.DataFrame(similarity_stats)
        
        # Save formatted similarity statistics
        similarity_stats_file = statistics_dir / "modern_similarity_statistics.csv"
        similarity_stats_df.to_csv(similarity_stats_file, index=False)
        print(f"✓ Saved modern similarity statistics to: {similarity_stats_file}")

    # ===== DISPLAY TABLES =====
    print("\n" + "=" * 80)
    print("SUMMARY BY SOURCE")
    print("=" * 80)
    print(summary_stats.to_string(index=False))

    print("\n" + "=" * 80)
    print("STRUCTURE TYPE DISTRIBUTION")
    print("=" * 80)
    print(structure_table)

    print("\n" + "=" * 80)
    print("STRUCTURE TYPE PERCENTAGES")
    print("=" * 80)
    print(structure_table_pct.round(2))

    print("\n" + "=" * 80)
    print("FEATURE RATIOS")
    print("=" * 80)
    print(ratio_table.to_string(index=False))

    # Display similarity statistics if available
    similarity_stats_file = statistics_dir / "modern_similarity_statistics.csv"
    if similarity_stats_file.exists():
        print("\n" + "=" * 80)
        print("MODERN HEBREW SIMILARITY STATISTICS")
        print("=" * 80)
        similarity_stats_df = pd.read_csv(similarity_stats_file)
        print(similarity_stats_df.to_string(index=False))
        
        print("\n" + "=" * 80)
        print("CONCLUSIONS")
        print("=" * 80)
        for _, row in similarity_stats_df.iterrows():
            subgenre = row['subgenre']
            bible_pct = row['bible_like_percent']
            mishna_pct = row['mishna_like_percent']
            conclusion = row['conclusion']
            print(f"{subgenre}:")
            print(f"  - {bible_pct}% similar to Biblical Hebrew")
            print(f"  - {mishna_pct}% similar to Mishnaic Hebrew")
            print(f"  → CONCLUSION: More similar to {conclusion}")
            print()

    print("\n" + "=" * 80)
    print("✓ All tables organized and saved!")
    print("=" * 80)

    return {
        "summary": summary_stats,
        "structure": structure_table,
        "structure_pct": structure_table_pct,
        "ratios": ratio_table,
        "detailed": detailed_table,
    }


if __name__ == "__main__":
    import sys
    from constants import OUTPUT_DIR, OUTPUT_CSV

    # Default to output directory
    default_csv = f"{OUTPUT_DIR}/{OUTPUT_CSV}"
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv

    if not Path(csv_file).exists():
        print(f"Error: File '{csv_file}' not found!")
        print(
            f"Please run 'python3 extract_features.py' first to generate the data."
        )
        sys.exit(1)

    organize_data(csv_file)
