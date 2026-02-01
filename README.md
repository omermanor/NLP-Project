# Hebrew Corpus Analysis Project

Analyzes whether **Modern Hebrew is more similar to Biblical Hebrew or Mishnaic Hebrew** using DictaBERT-Joint for feature extraction and machine learning classifiers.

## 🎯 Research Question

**Is Modern Hebrew more similar to Biblical Hebrew (תנ"ך) or Mishnaic Hebrew (משנה)?**

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip3 install -r requirements.txt
   ```

2. **Add text files:**
   - `data/bible/` - 5 XML files
   - `data/mishna/` - Nested .txt files
   - `data/modern/` - Modern Hebrew by sub-genre (news, literature, medical, blogs, forums)

3. **Run analysis:**
   
   **Option A: Run complete pipeline (recommended):**
   ```bash
   python3 pipeline.py
   ```
   
   **Option B: Run steps individually:**
   ```bash
   python3 extract_features.py         # Extract features
   python3 train_classifiers.py        # Train 4 models (Lexical, Morphological, Syntactic, Combined)
   python3 analysis.py                 # Calculate distance metrics
   python3 organize_data.py            # Generate statistics
   ```

## 📁 Main Scripts

- **`pipeline.py`** - Run complete analysis pipeline (all steps in sequence)
- **`extract_features.py`** - Extract linguistic features from texts
- **`train_classifiers.py`** - Train 4 models, 10-fold CV, test on Modern Hebrew
- **`analysis.py`** - Calculate Euclidean/Cosine distances between genres
- **`organize_data.py`** - Generate summary statistics tables
- **`interactive_classifier.py`** - Streamlit web interface (optional)

## 📊 Features Extracted

Sentence length, tree depth, V1/V2 structures, gerunds/infinitives, subordinators, POS counts, construct state ratios.

## 🔍 Method

1. Train 4 binary classifiers (Bible vs Mishna) with different feature types
2. 10-fold cross-validation for each model
3. Test on Modern Hebrew sub-genres
4. Calculate distribution distances (Euclidean, Cosine)

## 📈 Key Results

- **Combined model**: 80.07% accuracy (best)
- **Morphological features** → Biblical similarity (52-78%)
- **Syntactic features** → Mishnaic similarity (78-86%)
- **Distance metrics** → All genres closer to Biblical by Euclidean distance

## 📂 Output Files

**Core results** (`output/statistics/`):
- `model_comparison_results.csv` - Main classifier results
- `distribution_distances.csv` - Distance metrics
- `model_validation_metrics.csv` - CV performance
- `RESEARCH_SUMMARY.md` - Full analysis
- `QUICK_REFERENCE.md` - Key findings

**Main data**: `output/hebrew_linguistic_features.csv` (11,884 sentences)

---

Built with DictaBERT-Joint and scikit-learn.
