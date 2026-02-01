#!/usr/bin/env python3
"""
Calculate Distribution Distance Metrics between Modern Hebrew sub-genres 
and Biblical/Mishnaic Hebrew.

- Calculates centroids (mean vectors) for each linguistic style
- Computes Euclidean and Cosine distances
- Determines which historical period is mathematically closer to each modern genre
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_distances
import sys

from constants import OUTPUT_DIR, OUTPUT_CSV


def get_numerical_features(df):
    """
    Identify all numerical feature columns (exclude text metadata).
    
    Args:
        df: DataFrame with features
    
    Returns:
        List of numerical feature column names
    """
    # Columns to exclude (non-numerical or metadata)
    exclude_cols = {
        "source",
        "text_id", 
        "sentence_text",
        "structure_type",  # Categorical, will handle separately if needed
    }
    
    # Get all numerical columns
    numerical_cols = []
    for col in df.columns:
        if col not in exclude_cols:
            # Check if column is numeric
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical_cols.append(col)
    
    return numerical_cols


def calculate_centroids(df, feature_cols):
    """
    Calculate centroid (mean vector) for each source/genre.
    
    Args:
        df: DataFrame with features
        feature_cols: List of feature column names to use
    
    Returns:
        Dictionary mapping source -> centroid vector
    """
    centroids = {}
    
    for source in df["source"].unique():
        source_df = df[df["source"] == source]
        
        # Calculate mean for each feature
        centroid = source_df[feature_cols].mean().values
        centroids[source] = centroid
    
    return centroids


def euclidean_distance(vec1, vec2):
    """
    Calculate Euclidean distance between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
    
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(vec1 - vec2)


def cosine_distance(vec1, vec2):
    """
    Calculate Cosine distance (1 - cosine similarity) between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
    
    Returns:
        Cosine distance (0 = identical, 2 = opposite)
    """
    # Reshape for sklearn function
    vec1_2d = vec1.reshape(1, -1)
    vec2_2d = vec2.reshape(1, -1)
    
    # cosine_distances returns 1 - cosine_similarity
    return cosine_distances(vec1_2d, vec2_2d)[0, 0]


def calculate_distances(
    csv_file=f"{OUTPUT_DIR}/{OUTPUT_CSV}",
    output_dir=None
):
    """
    Main function to calculate distribution distances.
    
    Args:
        csv_file: Path to the features CSV file
        output_dir: Directory to save output (defaults to statistics subdirectory)
    """
    print("=" * 80)
    print("DISTRIBUTION DISTANCE METRICS CALCULATION")
    print("=" * 80)
    
    # Load data
    if not Path(csv_file).exists():
        raise FileNotFoundError(
            f"File '{csv_file}' not found! Please run extract_features.py first."
        )
    
    print(f"\n📂 Loading data from: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"✓ Loaded {len(df)} sentences")
    
    # Identify sources
    sources = sorted(df["source"].unique())
    print(f"\n📊 Sources found: {', '.join(sources)}")
    
    # Separate historical and modern sources
    historical_sources = [s for s in sources if s in ["bible", "mishna"]]
    modern_sources = [s for s in sources if s.startswith("modern_")]
    
    print(f"\n📚 Historical sources: {', '.join(historical_sources)}")
    print(f"📰 Modern sources: {', '.join(modern_sources)}")
    
    # Get numerical features
    feature_cols = get_numerical_features(df)
    print(f"\n🔧 Using {len(feature_cols)} numerical features:")
    print(f"   {', '.join(feature_cols[:10])}{'...' if len(feature_cols) > 10 else ''}")
    
    # Prepare feature matrix (fill NaN with 0, replace inf with 0)
    X = df[feature_cols].copy()
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    # Normalize features using StandardScaler
    print("\n📊 Normalizing features (StandardScaler)...")
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)
    X_normalized_df = pd.DataFrame(X_normalized, columns=feature_cols, index=df.index)
    
    # Add normalized features to dataframe
    df_normalized = df.copy()
    for col in feature_cols:
        df_normalized[col] = X_normalized_df[col]
    
    print("✓ Features normalized")
    
    # Calculate centroids for each source
    print("\n🎯 Calculating centroids (mean vectors) for each source...")
    centroids = calculate_centroids(df_normalized, feature_cols)
    
    for source, centroid in centroids.items():
        print(f"   {source:20s}: centroid shape {centroid.shape}")
    
    # Calculate distances between modern sub-genres and historical sources
    print("\n📏 Calculating distances...")
    print("-" * 80)
    
    results = []
    
    for modern_source in modern_sources:
        if modern_source not in centroids:
            print(f"⚠️  Warning: {modern_source} not found in centroids, skipping")
            continue
        
        modern_centroid = centroids[modern_source]
        modern_name = modern_source.replace("modern_", "")
        
        # Calculate distances to each historical source
        distances = {}
        for hist_source in historical_sources:
            if hist_source not in centroids:
                print(f"⚠️  Warning: {hist_source} not found in centroids")
                continue
            
            hist_centroid = centroids[hist_source]
            
            # Euclidean distance
            eucl_dist = euclidean_distance(modern_centroid, hist_centroid)
            
            # Cosine distance
            cos_dist = cosine_distance(modern_centroid, hist_centroid)
            
            distances[hist_source] = {
                "euclidean": eucl_dist,
                "cosine": cos_dist,
            }
        
        # Determine which historical source is closer (using Euclidean as primary metric)
        if "bible" in distances and "mishna" in distances:
            bible_eucl = distances["bible"]["euclidean"]
            mishna_eucl = distances["mishna"]["euclidean"]
            
            if bible_eucl < mishna_eucl:
                closer_to = "Biblical"
            elif mishna_eucl < bible_eucl:
                closer_to = "Mishnaic"
            else:
                closer_to = "Equal"
            
            results.append({
                "Genre": modern_name,
                "Euclidean_Distance_to_Bible": round(bible_eucl, 4),
                "Euclidean_Distance_to_Mishna": round(mishna_eucl, 4),
                "Cosine_Distance_to_Bible": round(distances["bible"]["cosine"], 4),
                "Cosine_Distance_to_Mishna": round(distances["mishna"]["cosine"], 4),
                "Closer_To_Euclidean": closer_to,
                "Closer_To_Cosine": "Biblical" if distances["bible"]["cosine"] < distances["mishna"]["cosine"] else "Mishnaic" if distances["mishna"]["cosine"] < distances["bible"]["cosine"] else "Equal",
            })
            
            print(f"\n{modern_name.upper()}:")
            print(f"  Euclidean distance to Bible:  {bible_eucl:.4f}")
            print(f"  Euclidean distance to Mishna: {mishna_eucl:.4f}")
            print(f"  Cosine distance to Bible:     {distances['bible']['cosine']:.4f}")
            print(f"  Cosine distance to Mishna:  {distances['mishna']['cosine']:.4f}")
            print(f"  → Closer to: {closer_to} (Euclidean)")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Display summary
    print("\n" + "=" * 80)
    print("SUMMARY RESULTS")
    print("=" * 80)
    print("\n" + results_df.to_string(index=False))
    
    # Save results
    if output_dir is None:
        output_dir = Path(csv_file).parent / "statistics"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "distribution_distances.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\n💾 Results saved to: {output_file}")
    
    # Additional analysis: Show which metric agrees/disagrees
    print("\n" + "=" * 80)
    print("METRIC AGREEMENT ANALYSIS")
    print("=" * 80)
    
    agreement_count = sum(
        results_df["Closer_To_Euclidean"] == results_df["Closer_To_Cosine"]
    )
    total_count = len(results_df)
    
    print(f"\nEuclidean and Cosine metrics agree on {agreement_count}/{total_count} genres")
    
    if agreement_count < total_count:
        print("\nGenres where metrics disagree:")
        disagree_df = results_df[
            results_df["Closer_To_Euclidean"] != results_df["Closer_To_Cosine"]
        ]
        print(disagree_df[["Genre", "Closer_To_Euclidean", "Closer_To_Cosine"]].to_string(index=False))
    
    # Overall conclusion
    print("\n" + "=" * 80)
    print("OVERALL CONCLUSION")
    print("=" * 80)
    
    euclidean_closer = results_df["Closer_To_Euclidean"].value_counts()
    cosine_closer = results_df["Closer_To_Cosine"].value_counts()
    
    print("\nBy Euclidean Distance:")
    for period, count in euclidean_closer.items():
        print(f"  {period}: {count} genres")
    
    print("\nBy Cosine Distance:")
    for period, count in cosine_closer.items():
        print(f"  {period}: {count} genres")
    
    print("\n" + "=" * 80)
    print("✓ DISTANCE CALCULATION COMPLETE!")
    print("=" * 80)
    
    return results_df, centroids


def main():
    """Main entry point."""
    import sys
    from constants import OUTPUT_DIR, OUTPUT_CSV
    
    # Default to output directory
    default_csv = f"{OUTPUT_DIR}/{OUTPUT_CSV}"
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv
    
    try:
        results_df, centroids = calculate_distances(csv_file)
        print("\n✅ Successfully completed distance calculation!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

