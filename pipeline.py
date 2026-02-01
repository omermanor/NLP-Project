#!/usr/bin/env python3
"""
Pipeline script to run the complete Hebrew Syntax Research analysis.

Orchestrates all analysis steps:
1. Feature extraction from corpus
2. Data organization and statistics
3. Model training and classification
4. Distance metrics calculation
"""

import logging
from pathlib import Path
import sys

# Import constants
from constants import OUTPUT_DIR, OUTPUT_CSV

# Note: We use lazy imports to avoid loading heavy dependencies (torch/transformers)
# until they're actually needed

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def run_pipeline(csv_file=None, n_folds=10, skip_extraction=False):
    """
    Run the complete analysis pipeline.
    
    Args:
        csv_file: Path to CSV file (defaults to output/hebrew_linguistic_features.csv)
        n_folds: Number of folds for cross-validation (default: 10)
        skip_extraction: If True, skip feature extraction even if CSV doesn't exist
    """
    logger.info("🚀 Starting Hebrew Syntax Research Pipeline")
    logger.info("=" * 70)
    
    # Determine CSV path
    if csv_file is None:
        csv_path = Path(OUTPUT_DIR) / OUTPUT_CSV
    else:
        csv_path = Path(csv_file)
    
    csv_path_str = str(csv_path)
    
    # Step 1: Feature Extraction
    logger.info("")
    logger.info("Step 1: Extracting linguistic features from corpus...")
    logger.info("-" * 70)
    
    if not csv_path.exists():
        if skip_extraction:
            logger.warning(f"⚠️  Features file not found at {csv_path}")
            logger.warning("⚠️  Skipping extraction (skip_extraction=True)")
            logger.warning("⚠️  Pipeline will fail if CSV is required for subsequent steps")
        else:
            logger.info("Features file not found. Running feature extraction...")
            try:
                # Lazy import to avoid loading torch/transformers if not needed
                import extract_features
                extract_features.main()
                logger.info("✅ Feature extraction completed successfully")
            except Exception as e:
                logger.error(f"❌ Feature extraction failed: {e}")
                raise
    else:
        logger.info(f"✅ Features file already exists at {csv_path}")
        logger.info("   Skipping extraction. To re-extract, delete the file first.")
    
    # Step 2: Data Organization
    logger.info("")
    logger.info("Step 2: Organizing data and generating statistics tables...")
    logger.info("-" * 70)
    
    try:
        import organize_data
        organize_data.organize_data(csv_path_str)
        logger.info("✅ Data organization completed successfully")
    except Exception as e:
        logger.error(f"❌ Data organization failed: {e}")
        raise
    
    # Step 3: Model Training & Classification
    logger.info("")
    logger.info("Step 3: Training classifiers and classifying Modern Hebrew...")
    logger.info(f"   Training 4 models (Lexical, Morphological, Syntactic, Combined)")
    logger.info(f"   Using {n_folds}-fold cross-validation")
    logger.info("-" * 70)
    
    try:
        import train_classifiers
        train_classifiers.main(csv_path_str, n_folds)
        logger.info("✅ Model training and classification completed successfully")
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}")
        raise
    
    # Step 4: Distance Metrics Calculation
    logger.info("")
    logger.info("Step 4: Calculating distribution distances and metrics...")
    logger.info("   Computing Euclidean and Cosine distances between genres")
    logger.info("-" * 70)
    
    try:
        import analysis
        analysis.calculate_distances(csv_path_str)
        logger.info("✅ Distance calculation completed successfully")
    except Exception as e:
        logger.error(f"❌ Distance calculation failed: {e}")
        raise
    
    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("✅ Pipeline completed successfully!")
    logger.info("=" * 70)
    logger.info("")
    logger.info("📊 Results are available in:")
    logger.info(f"   - Main data: {csv_path}")
    logger.info(f"   - Statistics: {Path(OUTPUT_DIR) / 'statistics'}")
    logger.info("")
    logger.info("📄 See RESEARCH_SUMMARY.md and QUICK_REFERENCE.md for findings")
    logger.info("")


def main():
    """Main entry point with command-line argument parsing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run the complete Hebrew Syntax Research analysis pipeline"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to CSV file (defaults to output/hebrew_linguistic_features.csv)"
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=10,
        help="Number of folds for cross-validation (default: 10)"
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip feature extraction even if CSV doesn't exist"
    )
    
    args = parser.parse_args()
    
    try:
        run_pipeline(
            csv_file=args.csv,
            n_folds=args.n_folds,
            skip_extraction=args.skip_extraction
        )
    except KeyboardInterrupt:
        logger.info("\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

