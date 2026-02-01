#!/usr/bin/env python3
"""
Evaluate Hebrew text period classifier using 10-fold cross validation.
Calculates Precision, Recall, F-Measure, and Accuracy as required by the assignment.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


def prepare_features(df):
    """
    Prepare feature matrix from the dataframe.
    Uses the same features as interactive_classifier.py for consistency.
    """
    X = pd.DataFrame()

    # 1. structure_type_binary (0 for V2, 1 for V1, 0.5 for No_Subject/N/A)
    def structure_to_binary(structure):
        if structure == "V1":
            return 1
        elif structure == "V2":
            return 0
        else:  # No_Subject or N/A
            return 0.5

    X["structure_type_binary"] = df["structure_type"].apply(structure_to_binary)

    # 2. tree_depth
    X["tree_depth"] = df["tree_depth"]

    # 3. normalized_gerunds (gerund_count / length)
    X["normalized_gerunds"] = df["count_gerunds"] / df["length"].replace(0, 1)

    # 4. normalized_infinitives (infinitive_count / length)
    X["normalized_infinitives"] = df["count_infinitives"] / df["length"].replace(0, 1)

    # 5. subordinator_ratio (subordinators / length)
    X["subordinator_ratio"] = df["count_subordinators"] / df["length"].replace(0, 1)

    # 6. sentence_length
    X["sentence_length"] = df["length"]

    return X


def evaluate_with_cross_validation(
    csv_file="output/hebrew_linguistic_features.csv", n_folds=10
):
    """
    Evaluate classifier using 10-fold cross validation.

    Args:
        csv_file: Path to the CSV file with features
        n_folds: Number of folds for cross validation (default: 10)

    Returns:
        Dictionary with all evaluation metrics
    """
    print("=" * 80)
    print("HEBREW TEXT PERIOD CLASSIFIER - 10-FOLD CROSS VALIDATION")
    print("=" * 80)

    # Load data
    if not Path(csv_file).exists():
        raise FileNotFoundError(
            f"File '{csv_file}' not found! Please run extract_features.py first."
        )

    print(f"\n📂 Loading data from: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"✓ Loaded {len(df)} sentences")

    # Check sources
    sources = df["source"].unique()
    print(f"✓ Sources: {', '.join(sources)}")
    for source in sources:
        count = len(df[df["source"] == source])
        print(f"  - {source}: {count} sentences")

    # Prepare features
    print("\n🔧 Preparing features...")
    X = prepare_features(df)
    y = df["source"].values

    print(f"✓ Features: {list(X.columns)}")
    print(f"✓ Feature matrix shape: {X.shape}")

    # Scale features
    print("\n📊 Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("✓ Features scaled")

    # Initialize classifier
    print("\n🤖 Initializing classifier...")
    knn = KNeighborsClassifier(
        n_neighbors=min(15, len(X_scaled) // 10), weights="distance"
    )
    print("✓ Classifier: K-Nearest Neighbors")

    # 10-fold cross validation
    print(f"\n🔄 Running {n_folds}-fold cross validation...")
    print("   (This may take a few minutes...)")

    # Use StratifiedKFold to maintain class distribution in each fold
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    # Run cross validation with multiple metrics
    scores = cross_validate(
        knn,
        X_scaled,
        y,
        cv=cv,
        scoring=[
            "accuracy",
            "precision_macro",  # Macro-averaged precision
            "precision_micro",  # Micro-averaged precision
            "precision_weighted",  # Weighted precision
            "recall_macro",  # Macro-averaged recall
            "recall_micro",  # Micro-averaged recall
            "recall_weighted",  # Weighted recall
            "f1_macro",  # Macro-averaged F1
            "f1_micro",  # Micro-averaged F1
            "f1_weighted",  # Weighted F1
        ],
        return_train_score=True,
        return_estimator=True,
    )

    print("✓ Cross validation complete!")

    # Calculate per-class metrics
    print("\n📈 Calculating per-class metrics...")

    # Collect predictions from all folds for detailed per-class metrics
    all_y_true = []
    all_y_pred = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y)):
        # Train on this fold
        X_train_fold = X_scaled[train_idx]
        y_train_fold = y[train_idx]
        X_test_fold = X_scaled[test_idx]
        y_test_fold = y[test_idx]

        # Train and predict
        knn_fold = KNeighborsClassifier(
            n_neighbors=min(15, len(X_train_fold) // 10), weights="distance"
        )
        knn_fold.fit(X_train_fold, y_train_fold)
        y_pred_fold = knn_fold.predict(X_test_fold)

        # Collect
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)

    # Calculate per-class metrics
    unique_labels = np.unique(y)
    precision_per_class, recall_per_class, f1_per_class, support_per_class = (
        precision_recall_fscore_support(
            all_y_true, all_y_pred, labels=unique_labels, zero_division=0
        )
    )

    # ===== DISPLAY RESULTS =====
    print("\n" + "=" * 80)
    print("CROSS VALIDATION RESULTS")
    print("=" * 80)

    # Overall metrics
    print("\n📊 OVERALL METRICS (Macro-Averaged):")
    print("-" * 80)
    print(
        f"Accuracy:  {scores['test_accuracy'].mean():.4f} (±{scores['test_accuracy'].std():.4f})"
    )
    print(
        f"Precision: {scores['test_precision_macro'].mean():.4f} (±{scores['test_precision_macro'].std():.4f})"
    )
    print(
        f"Recall:    {scores['test_recall_macro'].mean():.4f} (±{scores['test_recall_macro'].std():.4f})"
    )
    print(
        f"F-Measure: {scores['test_f1_macro'].mean():.4f} (±{scores['test_f1_macro'].std():.4f})"
    )

    # Per-fold breakdown
    print("\n📋 PER-FOLD BREAKDOWN:")
    print("-" * 80)
    print(
        f"{'Fold':<6} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F-Measure':<12}"
    )
    print("-" * 80)
    for i in range(n_folds):
        print(
            f"{i+1:<6} "
            f"{scores['test_accuracy'][i]:<12.4f} "
            f"{scores['test_precision_macro'][i]:<12.4f} "
            f"{scores['test_recall_macro'][i]:<12.4f} "
            f"{scores['test_f1_macro'][i]:<12.4f}"
        )

    # Per-class metrics
    print("\n" + "=" * 80)
    print("PER-CLASS METRICS")
    print("=" * 80)
    print(
        f"\n{'Class':<12} {'Precision':<12} {'Recall':<12} {'F-Measure':<12} {'Support':<12}"
    )
    print("-" * 80)

    for i, label in enumerate(unique_labels):
        print(
            f"{label:<12} "
            f"{precision_per_class[i]:<12.4f} "
            f"{recall_per_class[i]:<12.4f} "
            f"{f1_per_class[i]:<12.4f} "
            f"{support_per_class[i]:<12}"
        )

    # Confusion matrix
    print("\n" + "=" * 80)
    print("CONFUSION MATRIX")
    print("=" * 80)
    cm = confusion_matrix(all_y_true, all_y_pred, labels=unique_labels)

    # Print header
    print(f"\n{'Actual \\ Predicted':<15}", end="")
    for label in unique_labels:
        print(f"{label:<12}", end="")
    print()
    print("-" * (15 + 12 * len(unique_labels)))

    # Print rows
    for i, true_label in enumerate(unique_labels):
        print(f"{true_label:<15}", end="")
        for j, pred_label in enumerate(unique_labels):
            print(f"{cm[i, j]:<12}", end="")
        print()

    # Classification report
    print("\n" + "=" * 80)
    print("DETAILED CLASSIFICATION REPORT")
    print("=" * 80)
    print("\n" + classification_report(all_y_true, all_y_pred, labels=unique_labels))

    # ===== SAVE RESULTS =====
    results = {
        "overall_metrics": {
            "accuracy": {
                "mean": float(scores["test_accuracy"].mean()),
                "std": float(scores["test_accuracy"].std()),
            },
            "precision_macro": {
                "mean": float(scores["test_precision_macro"].mean()),
                "std": float(scores["test_precision_macro"].std()),
            },
            "recall_macro": {
                "mean": float(scores["test_recall_macro"].mean()),
                "std": float(scores["test_recall_macro"].std()),
            },
            "f1_macro": {
                "mean": float(scores["test_f1_macro"].mean()),
                "std": float(scores["test_f1_macro"].std()),
            },
        },
        "per_class_metrics": {},
        "per_fold_results": [],
    }

    # Per-class metrics
    for i, label in enumerate(unique_labels):
        results["per_class_metrics"][label] = {
            "precision": float(precision_per_class[i]),
            "recall": float(recall_per_class[i]),
            "f1": float(f1_per_class[i]),
            "support": int(support_per_class[i]),
        }

    # Per-fold results
    for i in range(n_folds):
        results["per_fold_results"].append(
            {
                "fold": i + 1,
                "accuracy": float(scores["test_accuracy"][i]),
                "precision": float(scores["test_precision_macro"][i]),
                "recall": float(scores["test_recall_macro"][i]),
                "f1": float(scores["test_f1_macro"][i]),
            }
        )

    # Create statistics directory
    statistics_dir = Path(csv_file).parent / "statistics"
    statistics_dir.mkdir(exist_ok=True)

    # Save to CSV - create comprehensive CSV with all metrics
    csv_data = []

    # Overall metrics row
    csv_data.append(
        {
            "metric_type": "overall",
            "metric_name": "accuracy",
            "value": results["overall_metrics"]["accuracy"]["mean"],
            "std": results["overall_metrics"]["accuracy"]["std"],
            "class": "all",
            "fold": "all",
        }
    )
    csv_data.append(
        {
            "metric_type": "overall",
            "metric_name": "precision",
            "value": results["overall_metrics"]["precision_macro"]["mean"],
            "std": results["overall_metrics"]["precision_macro"]["std"],
            "class": "all",
            "fold": "all",
        }
    )
    csv_data.append(
        {
            "metric_type": "overall",
            "metric_name": "recall",
            "value": results["overall_metrics"]["recall_macro"]["mean"],
            "std": results["overall_metrics"]["recall_macro"]["std"],
            "class": "all",
            "fold": "all",
        }
    )
    csv_data.append(
        {
            "metric_type": "overall",
            "metric_name": "f1",
            "value": results["overall_metrics"]["f1_macro"]["mean"],
            "std": results["overall_metrics"]["f1_macro"]["std"],
            "class": "all",
            "fold": "all",
        }
    )

    # Per-class metrics
    for class_name, class_metrics in results["per_class_metrics"].items():
        csv_data.append(
            {
                "metric_type": "per_class",
                "metric_name": "precision",
                "value": class_metrics["precision"],
                "std": 0.0,
                "class": class_name,
                "fold": "all",
            }
        )
        csv_data.append(
            {
                "metric_type": "per_class",
                "metric_name": "recall",
                "value": class_metrics["recall"],
                "std": 0.0,
                "class": class_name,
                "fold": "all",
            }
        )
        csv_data.append(
            {
                "metric_type": "per_class",
                "metric_name": "f1",
                "value": class_metrics["f1"],
                "std": 0.0,
                "class": class_name,
                "fold": "all",
            }
        )
        csv_data.append(
            {
                "metric_type": "per_class",
                "metric_name": "support",
                "value": class_metrics["support"],
                "std": 0.0,
                "class": class_name,
                "fold": "all",
            }
        )

    # Per-fold results
    for fold_result in results["per_fold_results"]:
        csv_data.append(
            {
                "metric_type": "per_fold",
                "metric_name": "accuracy",
                "value": fold_result["accuracy"],
                "std": 0.0,
                "class": "all",
                "fold": fold_result["fold"],
            }
        )
        csv_data.append(
            {
                "metric_type": "per_fold",
                "metric_name": "precision",
                "value": fold_result["precision"],
                "std": 0.0,
                "class": "all",
                "fold": fold_result["fold"],
            }
        )
        csv_data.append(
            {
                "metric_type": "per_fold",
                "metric_name": "recall",
                "value": fold_result["recall"],
                "std": 0.0,
                "class": "all",
                "fold": fold_result["fold"],
            }
        )
        csv_data.append(
            {
                "metric_type": "per_fold",
                "metric_name": "f1",
                "value": fold_result["f1"],
                "std": 0.0,
                "class": "all",
                "fold": fold_result["fold"],
            }
        )

    # Save to CSV
    csv_file = statistics_dir / "classifier_evaluation_results.csv"
    csv_df = pd.DataFrame(csv_data)
    csv_df.to_csv(csv_file, index=False)
    print(f"💾 Results saved to CSV: {csv_file}")

    # Save confusion matrix to CSV
    cm_df = pd.DataFrame(cm, index=unique_labels, columns=unique_labels)
    cm_file = statistics_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_file)
    print(f"💾 Confusion matrix saved to: {cm_file}")

    # Save per-class metrics to CSV
    metrics_df = pd.DataFrame(
        {
            "class": unique_labels,
            "precision": precision_per_class,
            "recall": recall_per_class,
            "f1": f1_per_class,
            "support": support_per_class,
        }
    )
    metrics_file = statistics_dir / "per_class_metrics.csv"
    metrics_df.to_csv(metrics_file, index=False)
    print(f"💾 Per-class metrics saved to: {metrics_file}")

    print("\n" + "=" * 80)
    print("✓ EVALUATION COMPLETE!")
    print("=" * 80)

    return results, scores


def compare_modern_to_historical(
    csv_file="output/hebrew_linguistic_features.csv"
):
    """
    Train on bible and mishna, then predict modern sentences.
    Shows if modern Hebrew is more similar to bible or mishna.
    
    Args:
        csv_file: Path to the CSV file with features
    
    Returns:
        Dictionary with results
    """
    print("=" * 80)
    print("MODERN HEBREW SIMILARITY ANALYSIS")
    print("Training on Bible + Mishna, Testing on Modern")
    print("=" * 80)

    # Load data
    if not Path(csv_file).exists():
        raise FileNotFoundError(
            f"File '{csv_file}' not found! Please run extract_features.py first."
        )

    print(f"\n📂 Loading data from: {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"✓ Loaded {len(df)} sentences")

    # Separate into training (bible + mishna) and test (modern sub-genres)
    train_df = df[df["source"].isin(["bible", "mishna"])].copy()
    # Get all modern sub-genres (modern_news, modern_literature, etc.)
    modern_sources = [col for col in df["source"].unique() if col.startswith("modern_")]
    test_df = df[df["source"].isin(modern_sources)].copy()

    print(f"\n📊 Data Split:")
    print(f"  Training (bible + mishna): {len(train_df)} sentences")
    for source in ["bible", "mishna"]:
        count = len(train_df[train_df["source"] == source])
        print(f"    - {source}: {count} sentences")
    print(f"  Test (modern sub-genres): {len(test_df)} sentences")
    for subgenre in sorted(modern_sources):
        count = len(test_df[test_df["source"] == subgenre])
        print(f"    - {subgenre}: {count} sentences")

    # Prepare features
    print("\n🔧 Preparing features...")
    X_train = prepare_features(train_df)
    y_train = train_df["source"].values
    X_test = prepare_features(test_df)

    print(f"✓ Features: {list(X_train.columns)}")
    print(f"✓ Training features shape: {X_train.shape}")
    print(f"✓ Test features shape: {X_test.shape}")

    # Scale features
    print("\n📊 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✓ Features scaled")

    # Initialize classifier
    print("\n🤖 Training binary classifier (bible vs mishna)...")
    knn = KNeighborsClassifier(
        n_neighbors=min(15, len(X_train_scaled) // 10), weights="distance"
    )
    knn.fit(X_train_scaled, y_train)
    print("✓ Classifier trained")

    # Predict on modern sentences with probabilities
    print("\n🔮 Predicting modern sentences...")
    y_pred = knn.predict(X_test_scaled)
    y_proba = knn.predict_proba(X_test_scaled)
    
    # Get class labels (should be ['bible', 'mishna'] or ['mishna', 'bible'])
    class_labels = knn.classes_
    bible_idx = np.where(class_labels == "bible")[0][0]
    mishna_idx = np.where(class_labels == "mishna")[0][0]

    # Create results dataframe
    results_df = test_df[["text_id", "sentence_text", "source"]].copy()
    results_df["predicted_class"] = y_pred
    results_df["bible_probability"] = y_proba[:, bible_idx] * 100
    results_df["mishna_probability"] = y_proba[:, mishna_idx] * 100
    results_df["more_similar_to"] = results_df["predicted_class"]
    # Extract sub-genre from source (e.g., "modern_news" -> "news")
    results_df["subgenre"] = results_df["source"].str.replace("modern_", "", regex=False)

    # Calculate statistics
    bible_count = np.sum(y_pred == "bible")
    mishna_count = np.sum(y_pred == "mishna")
    bible_percent = (bible_count / len(y_pred)) * 100
    mishna_percent = (mishna_count / len(y_pred)) * 100

    avg_bible_prob = np.mean(y_proba[:, bible_idx]) * 100
    avg_mishna_prob = np.mean(y_proba[:, mishna_idx]) * 100

    # Display results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    print(f"\n📈 OVERALL STATISTICS (All Modern Hebrew):")
    print("-" * 80)
    print(f"Total modern sentences analyzed: {len(test_df)}")
    print(f"\nClassification Results:")
    print(f"  - More Bible-like: {bible_count} sentences ({bible_percent:.2f}%)")
    print(f"  - More Mishna-like: {mishna_count} sentences ({mishna_percent:.2f}%)")
    print(f"\nAverage Probabilities:")
    print(f"  - Average Bible similarity: {avg_bible_prob:.2f}%")
    print(f"  - Average Mishna similarity: {avg_mishna_prob:.2f}%")
    print(f"\n💡 Note: 100% probabilities occur when a sentence is very similar to")
    print(f"   training examples. This is normal with distance-weighted KNN.")

    # Breakdown by sub-genre
    print(f"\n" + "=" * 80)
    print("BREAKDOWN BY MODERN HEBREW SUB-GENRE")
    print("=" * 80)
    for subgenre in sorted(modern_sources):
        subgenre_df = results_df[results_df["source"] == subgenre]
        if len(subgenre_df) > 0:
            subgenre_name = subgenre.replace("modern_", "")
            sub_bible_count = np.sum(subgenre_df["predicted_class"] == "bible")
            sub_mishna_count = np.sum(subgenre_df["predicted_class"] == "mishna")
            sub_bible_pct = (sub_bible_count / len(subgenre_df)) * 100
            sub_mishna_pct = (sub_mishna_count / len(subgenre_df)) * 100
            sub_avg_bible = subgenre_df["bible_probability"].mean()
            sub_avg_mishna = subgenre_df["mishna_probability"].mean()
            
            print(f"\n📚 {subgenre_name.upper()}:")
            print(f"  Total sentences: {len(subgenre_df)}")
            print(f"  More Bible-like: {sub_bible_count} ({sub_bible_pct:.2f}%)")
            print(f"  More Mishna-like: {sub_mishna_count} ({sub_mishna_pct:.2f}%)")
            print(f"  Avg Bible similarity: {sub_avg_bible:.2f}%")
            print(f"  Avg Mishna similarity: {sub_avg_mishna:.2f}%")

    # Final conclusion
    print(f"\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)
    if bible_percent > mishna_percent:
        print(f"✓ Modern Hebrew is MORE SIMILAR to BIBLICAL HEBREW")
        print(f"  ({bible_percent:.2f}% vs {mishna_percent:.2f}%)")
    elif mishna_percent > bible_percent:
        print(f"✓ Modern Hebrew is MORE SIMILAR to MISHNAIC HEBREW")
        print(f"  ({mishna_percent:.2f}% vs {bible_percent:.2f}%)")
    else:
        print(f"✓ Modern Hebrew shows EQUAL similarity to both")
        print(f"  (Bible: {bible_percent:.2f}%, Mishna: {mishna_percent:.2f}%)")

    # Save detailed results
    output_dir = Path(csv_file).parent / "statistics"
    output_dir.mkdir(exist_ok=True)
    
    results_file = output_dir / "modern_similarity_results.csv"
    results_df.to_csv(results_file, index=False, encoding="utf-8")
    print(f"\n💾 Detailed results saved to: {results_file}")

    # Save summary statistics (overall)
    summary = {
        "subgenre": "all_modern",
        "total_sentences": len(test_df),
        "bible_like_count": int(bible_count),
        "bible_like_percent": float(bible_percent),
        "mishna_like_count": int(mishna_count),
        "mishna_like_percent": float(mishna_percent),
        "avg_bible_probability": float(avg_bible_prob),
        "avg_mishna_probability": float(avg_mishna_prob),
    }
    
    # Add per-subgenre summaries
    summary_rows = [summary]
    for subgenre in sorted(modern_sources):
        subgenre_df = results_df[results_df["source"] == subgenre]
        if len(subgenre_df) > 0:
            subgenre_name = subgenre.replace("modern_", "")
            sub_bible_count = np.sum(subgenre_df["predicted_class"] == "bible")
            sub_mishna_count = np.sum(subgenre_df["predicted_class"] == "mishna")
            sub_bible_pct = (sub_bible_count / len(subgenre_df)) * 100
            sub_mishna_pct = (sub_mishna_count / len(subgenre_df)) * 100
            sub_avg_bible = subgenre_df["bible_probability"].mean()
            sub_avg_mishna = subgenre_df["mishna_probability"].mean()
            
            summary_rows.append({
                "subgenre": subgenre_name,
                "total_sentences": len(subgenre_df),
                "bible_like_count": int(sub_bible_count),
                "bible_like_percent": float(sub_bible_pct),
                "mishna_like_count": int(sub_mishna_count),
                "mishna_like_percent": float(sub_mishna_pct),
                "avg_bible_probability": float(sub_avg_bible),
                "avg_mishna_probability": float(sub_avg_mishna),
            })
    
    summary_file = output_dir / "modern_similarity_summary.csv"
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_file, index=False)
    print(f"💾 Summary statistics saved to: {summary_file}")

    # Show sample predictions (first 20 sentences)
    print(f"\n📋 Sample Predictions (first 20 sentences):")
    print("-" * 80)
    for idx, row in results_df.head(20).iterrows():
        print(f"\nSentence {idx + 1}:")
        print(f"  Text: {row['sentence_text'][:80]}..." if len(row['sentence_text']) > 80 else f"  Text: {row['sentence_text']}")
        print(f"  Bible-like: {row['bible_probability']:.2f}%")
        print(f"  Mishna-like: {row['mishna_probability']:.2f}%")
        print(f"  → More similar to: {row['more_similar_to']}")
    
    print(f"\n💡 Note: All {len(results_df)} sentences were analyzed and saved to CSV.")
    print(f"   Showing first 20 as sample above.")

    print("\n" + "=" * 80)
    print("✓ ANALYSIS COMPLETE!")
    print("=" * 80)

    return {
        "results_df": results_df,
        "summary": summary,
        "classifier": knn,
        "scaler": scaler,
    }


def main():
    """Main function."""
    import sys
    from constants import OUTPUT_DIR, OUTPUT_CSV

    # Default to output directory
    default_csv = f"{OUTPUT_DIR}/{OUTPUT_CSV}"
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv
    
    # Check if user wants the new comparison analysis
    if len(sys.argv) > 2 and sys.argv[2] == "compare":
        try:
            results = compare_modern_to_historical(csv_file)
            print("\n✅ Successfully completed comparison analysis!")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        # Default: cross-validation
        n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        try:
            results, scores = evaluate_with_cross_validation(csv_file, n_folds)
            print("\n✅ Successfully completed evaluation!")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
