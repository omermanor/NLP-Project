#!/usr/bin/env python3
"""
Streamlit web app for Hebrew text period classification.
Compares input sentences to Biblical, Mishnaic, and Modern Hebrew.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt

# Handle pandas NA checking
pd.options.mode.use_inf_as_na = True

# Import functions from existing script
from extract_features import extract_features, load_model

# Set page config
st.set_page_config(
    page_title="Hebrew Text Period Classifier", page_icon="📜", layout="wide"
)


# Cache the model loading
@st.cache_resource
def load_ml_model():
    """Load the DictaBERT model (cached)."""
    tokenizer, model = load_model()
    return tokenizer, model


# Cache the corpus profiles and scaler
@st.cache_data
def build_training_data(csv_file="output/hebrew_linguistic_features.csv"):
    """
    Load and preprocess training data.
    Only uses bible and mishna for training (binary classifier).
    Returns: (X_scaled, y, scaler, knn, feature_names)
    """
    if not Path(csv_file).exists():
        st.error(
            f"File '{csv_file}' not found! Please run extract_features.py first."
        )
        return None, None, None, None, None

    df = pd.read_csv(csv_file)

    # Filter to only bible and mishna for training
    train_df = df[df["source"].isin(["bible", "mishna"])].copy()
    
    # Create feature matrix with specific features as requested
    X = pd.DataFrame()

    # 1. structure_type_binary (0 for V2, 1 for V1, 0.5 for No_Subject/N/A as middle ground)
    def structure_to_binary(structure):
        if structure == "V1":
            return 1
        elif structure == "V2":
            return 0
        else:  # No_Subject or N/A
            return 0.5

    X["structure_type_binary"] = train_df["structure_type"].apply(structure_to_binary)

    # 2. tree_depth
    X["tree_depth"] = train_df["tree_depth"]

    # 3. normalized_gerunds (gerund_count / length)
    X["normalized_gerunds"] = train_df["count_gerunds"] / train_df["length"].replace(
        0, 1
    )  # Avoid division by zero

    # 4. normalized_infinitives (infinitive_count / length)
    X["normalized_infinitives"] = train_df["count_infinitives"] / train_df["length"].replace(0, 1)

    # 5. subordinator_ratio (subordinators / length)
    X["subordinator_ratio"] = train_df["count_subordinators"] / train_df["length"].replace(0, 1)

    # 6. sentence_length
    X["sentence_length"] = train_df["length"]

    # Labels (only bible and mishna)
    y = train_df["source"].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train KNN classifier (binary: bible vs mishna)
    knn = KNeighborsClassifier(
        n_neighbors=min(15, len(X_scaled) // 10), weights="distance"
    )
    knn.fit(X_scaled, y)

    # Feature names for reference
    feature_names = X.columns.tolist()

    return X_scaled, y, scaler, knn, feature_names


def predict_with_knn(features_scaled, knn):
    """Predict using KNN (binary: bible vs mishna)."""
    prediction = knn.predict(features_scaled.reshape(1, -1))[0]
    probabilities = knn.predict_proba(features_scaled.reshape(1, -1))[0]
    classes = knn.classes_

    prob_dict = {classes[i]: prob * 100 for i, prob in enumerate(probabilities)}

    return prediction, prob_dict


def main():
    """Main Streamlit app."""
    st.title("📜 Hebrew Text Similarity Analysis")
    st.markdown(
        "Enter a Hebrew sentence to determine if it's more similar to **Biblical Hebrew** (תנ\"ך) or **Mishnaic Hebrew** (משנה)."
    )
    st.info("💡 **Research Question:** Is Modern Hebrew more similar to Biblical or Mishnaic Hebrew?")

    # Load training data
    with st.spinner("Loading classifier (trained on Bible + Mishna)..."):
        training_data = build_training_data()

        if training_data is None:
            st.stop()

        X_scaled, y, scaler, knn, feature_names = training_data

    # Load model
    with st.spinner("Loading DictaBERT model..."):
        tokenizer, model = load_ml_model()

    st.success("✓ Ready to analyze!")

    # User input
    st.markdown("---")
    sentence = st.text_area(
        "Enter Hebrew sentence:",
        height=100,
        placeholder="בראשית ברא אלהים את השמים ואת הארץ",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_button = st.button(
            "🔍 Analyze", type="primary", use_container_width=True
        )

    # Analysis
    if analyze_button and sentence.strip():
        with st.spinner("Analyzing sentence..."):
            try:
                # Analyze with DictaBERT
                result = model.predict(
                    sentence, tokenizer=tokenizer, output_style="json"
                )
                features = extract_features(result, "input", "input_1", sentence)

                # Prepare features for prediction (must match training data order)
                sentence_length = features["length"]

                # Convert structure type to binary
                sentence_struct = features.get("structure_type", "N/A")
                structure_binary = (
                    1
                    if sentence_struct == "V1"
                    else (0 if sentence_struct == "V2" else 0.5)
                )

                # Normalize counts by sentence length
                normalized_gerunds = (
                    features["count_gerunds"] / sentence_length
                    if sentence_length > 0
                    else 0
                )
                normalized_infinitives = (
                    features["count_infinitives"] / sentence_length
                    if sentence_length > 0
                    else 0
                )
                subordinator_ratio = (
                    features["count_subordinators"] / sentence_length
                    if sentence_length > 0
                    else 0
                )

                # Display extracted features
                with st.expander("📊 Extracted Features", expanded=False):
                    st.markdown("**Raw Features:**")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Length", features["length"])
                        st.metric("Tree Depth", features["tree_depth"])
                        st.metric("Structure", features["structure_type"])
                    with col2:
                        st.metric("Gerunds", features["count_gerunds"])
                        st.metric("Infinitives", features["count_infinitives"])
                        st.metric("Subordinators", features["count_subordinators"])
                    with col3:
                        st.metric("Nouns", features["noun_count"])
                        st.metric("Verbs", features["verb_count"])
                        st.metric("Adjectives", features["adj_count"])

                    st.markdown("**Normalized Features (Used for Classification):**")
                    norm_col1, norm_col2 = st.columns(2)
                    with norm_col1:
                        st.metric(
                            "Structure Binary",
                            f"{structure_binary:.2f}",
                            help="1=V1, 0=V2, 0.5=No_Subject/N/A",
                        )
                        st.metric("Tree Depth", features["tree_depth"])
                        st.metric("Normalized Gerunds", f"{normalized_gerunds:.4f}")
                    with norm_col2:
                        st.metric(
                            "Normalized Infinitives", f"{normalized_infinitives:.4f}"
                        )
                        st.metric("Subordinator Ratio", f"{subordinator_ratio:.4f}")
                        st.metric("Sentence Length", sentence_length)

                # Create feature array in the same order as training
                feature_values = [
                    structure_binary,
                    features["tree_depth"],
                    normalized_gerunds,
                    normalized_infinitives,
                    subordinator_ratio,
                    sentence_length,
                ]

                # Convert to array and scale
                features_array = np.array(feature_values).reshape(1, -1)

                # Verify feature count matches
                if features_array.shape[1] != len(feature_names):
                    st.error(
                        f"Feature mismatch! Expected {len(feature_names)} features, got {features_array.shape[1]}"
                    )
                    st.write(f"Feature names: {feature_names}")
                    st.write(f"Feature values: {feature_values}")
                    st.stop()

                features_scaled = scaler.transform(features_array)[0]

                st.markdown("---")

                # Predict with KNN (binary: bible vs mishna)
                prediction, probabilities = predict_with_knn(features_scaled, knn)

                # Display result
                bible_prob = probabilities.get("bible", 0)
                mishna_prob = probabilities.get("mishna", 0)
                
                if bible_prob > mishna_prob:
                    st.success(
                        f"**This sentence is more similar to: BIBLICAL HEBREW** ({bible_prob:.2f}% bible-like, {mishna_prob:.2f}% mishna-like)"
                    )
                else:
                    st.success(
                        f"**This sentence is more similar to: MISHNAIC HEBREW** ({mishna_prob:.2f}% mishna-like, {bible_prob:.2f}% bible-like)"
                    )
                
                # Note about 100% probabilities
                if bible_prob == 100.0 or mishna_prob == 100.0:
                    st.info("💡 **Note:** 100% probability occurs when the sentence is very similar to training examples. This is normal with distance-weighted KNN.")

                # Bar chart
                st.subheader("Similarity Probabilities")
                fig, ax = plt.subplots(figsize=(10, 6))
                sources = ["bible", "mishna"]
                prob_values = [probabilities.get("bible", 0), probabilities.get("mishna", 0)]
                colors = ["#FF6B6B", "#4ECDC4"]

                bars = ax.barh(sources, prob_values, color=colors)
                ax.set_xlabel("Similarity (%)", fontsize=12)
                ax.set_title(
                    "Similarity to Biblical vs Mishnaic Hebrew",
                    fontsize=14,
                    fontweight="bold",
                )
                ax.set_xlim(0, 100)

                # Add value labels
                for i, (bar, val) in enumerate(zip(bars, prob_values)):
                    ax.text(
                        val + 1, i, f"{val:.2f}%", va="center", fontweight="bold", fontsize=12
                    )

                plt.tight_layout()
                st.pyplot(fig)

                # Probability table
                with st.expander("📊 Detailed Probabilities"):
                    prob_df = pd.DataFrame(
                        {
                            "Period": ["Biblical Hebrew (תנ\"ך)", "Mishnaic Hebrew (משנה)"],
                            "Similarity": [
                                f"{probabilities.get('bible', 0):.2f}%",
                                f"{probabilities.get('mishna', 0):.2f}%"
                            ],
                        }
                    )
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

                # Show feature comparison
                with st.expander("🔍 Why this classification?", expanded=False):
                    st.markdown("**Feature comparison:**")
                    source_data = pd.read_csv(
                        "output/hebrew_linguistic_features.csv"
                    )
                    for source in ["bible", "mishna"]:
                        source_df = source_data[source_data["source"] == source]
                        st.write(f"**{source.upper()}**:")
                        st.write(
                            f"  - Avg length: {source_df['length'].mean():.1f} (your sentence: {features['length']})"
                        )
                        st.write(
                            f"  - Avg tree depth: {source_df['tree_depth'].mean():.1f} (your sentence: {features['tree_depth']})"
                        )
                        structure_pct = (
                            (
                                source_df["structure_type"]
                                == features["structure_type"]
                            ).sum()
                            / len(source_df)
                            * 100
                        )
                        st.write(
                            f"  - Structure match: {features['structure_type']} appears in {structure_pct:.1f}% of {source} sentences"
                        )

            except Exception as e:
                st.error(f"Error analyzing sentence: {e}")
                import traceback

                with st.expander("Error Details"):
                    st.code(traceback.format_exc())

    elif analyze_button:
        st.warning("Please enter a sentence to analyze.")

    # Sidebar info
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown(
            """
        This app determines if a Hebrew sentence is more similar to:
        - **Biblical Hebrew** (תנ\"ך)
        - **Mishnaic Hebrew** (משנה)
        
        The classifier is trained on Bible and Mishna texts, then predicts
        which historical period the input sentence is more similar to.
        
        Uses linguistic features extracted by DictaBERT-Joint model.
        """
        )

        st.header("📈 Training Data")
        if y is not None:
            st.info(f"Total training samples: {len(y)}")
            source_counts = pd.Series(y).value_counts()
            for source, count in source_counts.items():
                st.metric(source.capitalize(), count)
        else:
            st.info("No training data loaded")

        st.header("🔧 Method")
        st.markdown(
            """
        **K-Nearest Neighbors (KNN):**
        - Trained on Bible + Mishna texts
        - Uses k nearest neighbors from training data
        - Returns probability distribution (bible vs mishna)
        """
        )

        st.markdown("---")
        st.caption("Built with Streamlit & DictaBERT-Joint")


if __name__ == "__main__":
    main()
