#!/usr/bin/env python3
"""
Train and evaluate Hebrew text period classifiers using different feature sets.
Trains separate models for Lexical, Morphological, Syntactic, and Combined features.
Evaluates each model on Modern Hebrew sub-genres.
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


# ===== FEATURE GROUP DEFINITIONS =====

def get_feature_groups():
    """
    Define feature groups for different model types.
    
    Returns:
        Dictionary mapping model type names to lists of feature column names
    """
    feature_groups = {
        "Lexical": [
            "freq_sh",
            "freq_asher",
            "freq_ki",
            "freq_keasher",
            "freq_measher",
            "freq_im",
            "freq_pen",
        ],
        "Morphological": [
            "normalized_noun_count",  # noun_count / length
            "normalized_verb_count",   # verb_count / length
            "normalized_adj_count",    # adj_count / length
            "normalized_gerunds",      # count_gerunds / length
            "normalized_infinitives",  # count_infinitives / length
        ],
        "Syntactic": [
            "tree_depth",
            "structure_type_binary",   # V1/V2 encoding
            "construct_to_shel_ratio",
            "normalized_construct_state",  # count_construct_state / length
            "normalized_shel_possession",  # count_shel_possession / length
            "normalized_gerunds",      # gerund_ratio
            "normalized_infinitives",  # infinitive_ratio
        ],
        "Combined": None,  # Will be set to all features combined
    }
    
    # Combined = all features from the three groups above
    combined_features = []
    for group_name in ["Lexical", "Morphological", "Syntactic"]:
        combined_features.extend(feature_groups[group_name])
    # Remove duplicates while preserving order
    combined_features = list(dict.fromkeys(combined_features))
    feature_groups["Combined"] = combined_features
    
    return feature_groups


def prepare_features(df, feature_list):
    """
    Prepare feature matrix from the dataframe using specified features.
    
    Args:
        df: DataFrame with raw features
        feature_list: List of feature names to extract
    
    Returns:
        DataFrame with prepared features
    """
    X = pd.DataFrame()
    
    # Helper function to normalize counts by sentence length
    def normalize_count(count_col, length_col):
        result = df[count_col].fillna(0) / df[length_col].replace(0, 1)
        # Replace inf and NaN with 0
        result = result.replace([np.inf, -np.inf], 0).fillna(0)
        return result
    
    # Process each requested feature
    for feature in feature_list:
        if feature == "structure_type_binary":
            # Convert structure_type to binary (0 for V2, 1 for V1, 0.5 for No_Subject/N/A)
            def structure_to_binary(structure):
                if pd.isna(structure):
                    return 0.5
                if structure == "V1":
                    return 1
                elif structure == "V2":
                    return 0
                else:  # No_Subject or N/A
                    return 0.5
            X["structure_type_binary"] = df["structure_type"].apply(structure_to_binary)
        
        elif feature == "normalized_noun_count":
            X["normalized_noun_count"] = normalize_count("noun_count", "length")
        
        elif feature == "normalized_verb_count":
            X["normalized_verb_count"] = normalize_count("verb_count", "length")
        
        elif feature == "normalized_adj_count":
            X["normalized_adj_count"] = normalize_count("adj_count", "length")
        
        elif feature == "normalized_gerunds":
            X["normalized_gerunds"] = normalize_count("count_gerunds", "length")
        
        elif feature == "normalized_infinitives":
            X["normalized_infinitives"] = normalize_count("count_infinitives", "length")
        
        elif feature == "normalized_construct_state":
            X["normalized_construct_state"] = normalize_count("count_construct_state", "length")
        
        elif feature == "normalized_shel_possession":
            X["normalized_shel_possession"] = normalize_count("count_shel_possession", "length")
        
        elif feature in df.columns:
            # Direct column mapping (tree_depth, construct_to_shel_ratio, freq_*)
            # Fill NaN with 0 and replace inf with 0
            X[feature] = df[feature].fillna(0).replace([np.inf, -np.inf], 0)
        
        else:
            # Feature not found - fill with zeros
            print(f"⚠️  Warning: Feature '{feature}' not found in dataframe. Filling with zeros.")
            X[feature] = 0
    
    # Final check: replace any remaining NaN or inf values with 0
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    return X


def train_and_validate_model(X_train, y_train, model_type, n_folds=10):
    """
    Train a model and perform 10-fold cross-validation.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        model_type: Name of the model type (for display)
        n_folds: Number of folds for cross-validation
    
    Returns:
        Dictionary with validation results and trained scaler
    """
    print(f"\n{'='*80}")
    print(f"Training {model_type} Model")
    print(f"{'='*80}")
    print(f"Features: {list(X_train.columns)}")
    print(f"Feature matrix shape: {X_train.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Initialize classifier
    knn = KNeighborsClassifier(
        n_neighbors=min(15, len(X_train_scaled) // 10), weights="distance"
    )
    
    # 10-fold cross validation
    print(f"\n🔄 Running {n_folds}-fold cross validation...")
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    scores = cross_validate(
        knn,
        X_train_scaled,
        y_train,
        cv=cv,
        scoring=[
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
        ],
        return_train_score=True,
        return_estimator=True,
    )
    
    # Train final model on all training data
    knn.fit(X_train_scaled, y_train)
    
    # Display validation results
    print(f"\n📊 Cross-Validation Results ({model_type}):")
    print("-" * 80)
    print(f"Accuracy:  {scores['test_accuracy'].mean():.4f} (±{scores['test_accuracy'].std():.4f})")
    print(f"Precision: {scores['test_precision_macro'].mean():.4f} (±{scores['test_precision_macro'].std():.4f})")
    print(f"Recall:    {scores['test_recall_macro'].mean():.4f} (±{scores['test_recall_macro'].std():.4f})")
    print(f"F-Measure: {scores['test_f1_macro'].mean():.4f} (±{scores['test_f1_macro'].std():.4f})")
    
    return {
        "model": knn,
        "scaler": scaler,
        "cv_scores": scores,
        "feature_names": list(X_train.columns),
    }


def predict_modern_subgenres(model, scaler, X_test, test_df):
    """
    Predict Modern Hebrew sub-genres using trained model.
    
    Args:
        model: Trained classifier
        scaler: Fitted scaler
        X_test: Test feature matrix
        test_df: Test dataframe with source information
    
    Returns:
        Dictionary with prediction results
    """
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    # Get class indices
    class_labels = model.classes_
    bible_idx = np.where(class_labels == "bible")[0][0]
    mishna_idx = np.where(class_labels == "mishna")[0][0]
    
    # Create results dataframe
    results_df = test_df[["text_id", "sentence_text", "source"]].copy()
    results_df["predicted_class"] = y_pred
    results_df["bible_probability"] = y_proba[:, bible_idx] * 100
    results_df["mishna_probability"] = y_proba[:, mishna_idx] * 100
    
    # Extract sub-genre from source (e.g., "modern_news" -> "news")
    results_df["subgenre"] = results_df["source"].str.replace("modern_", "", regex=False)
    
    return results_df


def generate_comparative_results(all_results):
    """
    Generate comparative results table showing predictions for each sub-genre and model type.
    
    Args:
        all_results: Dictionary mapping model_type -> results_df
    
    Returns:
        DataFrame with comparative results
    """
    comparative_data = []
    
    for model_type, results_df in all_results.items():
        # Get unique sub-genres
        subgenres = sorted(results_df["subgenre"].unique())
        
        for subgenre in subgenres:
            subgenre_df = results_df[results_df["subgenre"] == subgenre]
            
            if len(subgenre_df) > 0:
                bible_count = np.sum(subgenre_df["predicted_class"] == "bible")
                mishna_count = np.sum(subgenre_df["predicted_class"] == "mishna")
                total = len(subgenre_df)
                
                bible_percent = (bible_count / total) * 100 if total > 0 else 0.0
                mishna_percent = (mishna_count / total) * 100 if total > 0 else 0.0
                
                comparative_data.append({
                    "Sub-Genre": subgenre,
                    "Model_Type": model_type,
                    "% Predicted as Biblical": round(bible_percent, 2),
                    "% Predicted as Mishnaic": round(mishna_percent, 2),
                    "Total_Sentences": total,
                })
    
    return pd.DataFrame(comparative_data)


def main(csv_file="output/hebrew_linguistic_features.csv", n_folds=10):
    """
    Main function to train classifiers and evaluate on Modern Hebrew sub-genres.
    
    Args:
        csv_file: Path to the CSV file with features
        n_folds: Number of folds for cross-validation
    """
    print("=" * 80)
    print("HEBREW TEXT PERIOD CLASSIFIER - MULTI-MODEL TRAINING")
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
    
    # Get feature groups
    feature_groups = get_feature_groups()
    
    # Store results for each model type
    all_results = {}
    all_models = {}
    
    # Train models for each feature group
    for model_type, feature_list in feature_groups.items():
        print(f"\n{'='*80}")
        print(f"PROCESSING {model_type.upper()} MODEL")
        print(f"{'='*80}")
        
        # Prepare features for training
        X_train = prepare_features(train_df, feature_list)
        y_train = train_df["source"].values
        
        # Train and validate
        model_results = train_and_validate_model(X_train, y_train, model_type, n_folds)
        all_models[model_type] = model_results
        
        # Prepare features for testing
        X_test = prepare_features(test_df, feature_list)
        
        # Predict on modern sub-genres
        print(f"\n🔮 Predicting Modern Hebrew sub-genres with {model_type} model...")
        results_df = predict_modern_subgenres(
            model_results["model"],
            model_results["scaler"],
            X_test,
            test_df
        )
        all_results[model_type] = results_df
        
        # Display per-subgenre results
        print(f"\n📈 Results by Sub-Genre ({model_type} Model):")
        print("-" * 80)
        subgenres = sorted(results_df["subgenre"].unique())
        for subgenre in subgenres:
            subgenre_df = results_df[results_df["subgenre"] == subgenre]
            if len(subgenre_df) > 0:
                bible_count = np.sum(subgenre_df["predicted_class"] == "bible")
                mishna_count = np.sum(subgenre_df["predicted_class"] == "mishna")
                bible_pct = (bible_count / len(subgenre_df)) * 100
                mishna_pct = (mishna_count / len(subgenre_df)) * 100
                print(f"  {subgenre:15s}: {bible_pct:6.2f}% Biblical, {mishna_pct:6.2f}% Mishnaic (n={len(subgenre_df)})")
    
    # Generate comparative results table
    print(f"\n{'='*80}")
    print("COMPARATIVE RESULTS TABLE")
    print(f"{'='*80}")
    comparative_df = generate_comparative_results(all_results)
    
    # Display the table
    print("\n" + comparative_df.to_string(index=False))
    
    # Save results
    output_dir = Path(csv_file).parent / "statistics"
    output_dir.mkdir(exist_ok=True)
    
    # Save comparative results
    comparative_file = output_dir / "model_comparison_results.csv"
    comparative_df.to_csv(comparative_file, index=False)
    print(f"\n💾 Comparative results saved to: {comparative_file}")
    
    # Save detailed results for each model type
    for model_type, results_df in all_results.items():
        detailed_file = output_dir / f"detailed_results_{model_type.lower()}.csv"
        results_df.to_csv(detailed_file, index=False, encoding="utf-8")
        print(f"💾 Detailed {model_type} results saved to: {detailed_file}")
    
    # Save validation metrics
    validation_data = []
    for model_type, model_results in all_models.items():
        scores = model_results["cv_scores"]
        validation_data.append({
            "Model_Type": model_type,
            "CV_Accuracy_Mean": float(scores["test_accuracy"].mean()),
            "CV_Accuracy_Std": float(scores["test_accuracy"].std()),
            "CV_Precision_Mean": float(scores["test_precision_macro"].mean()),
            "CV_Precision_Std": float(scores["test_precision_macro"].std()),
            "CV_Recall_Mean": float(scores["test_recall_macro"].mean()),
            "CV_Recall_Std": float(scores["test_recall_macro"].std()),
            "CV_F1_Mean": float(scores["test_f1_macro"].mean()),
            "CV_F1_Std": float(scores["test_f1_macro"].std()),
        })
    
    validation_df = pd.DataFrame(validation_data)
    validation_file = output_dir / "model_validation_metrics.csv"
    validation_df.to_csv(validation_file, index=False)
    print(f"💾 Validation metrics saved to: {validation_file}")
    
    print(f"\n{'='*80}")
    print("✓ TRAINING AND EVALUATION COMPLETE!")
    print(f"{'='*80}")
    
    return {
        "comparative_results": comparative_df,
        "all_results": all_results,
        "all_models": all_models,
        "validation_metrics": validation_df,
    }


if __name__ == "__main__":
    import sys
    from constants import OUTPUT_DIR, OUTPUT_CSV
    
    # Default to output directory
    default_csv = f"{OUTPUT_DIR}/{OUTPUT_CSV}"
    csv_file = sys.argv[1] if len(sys.argv) > 1 else default_csv
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    try:
        results = main(csv_file, n_folds)
        print("\n✅ Successfully completed training and evaluation!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

