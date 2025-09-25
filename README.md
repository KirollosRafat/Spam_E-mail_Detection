# SMS Spam Classifier

A machine learning project that classifies SMS messages as spam or non-spam using various classification algorithms. The project compares the performance of different models including Logistic Regression, XGBoost, and Naive Bayes.

## Overview

This project implements a complete machine learning pipeline for SMS spam detection, including data preprocessing, feature extraction, model training, and evaluation. The classifier uses TF-IDF vectorization and SMOTE for handling class imbalance.

## Features

- **Text Preprocessing**: Lemmatization and stopword removal using spaCy
- **Feature Engineering**: TF-IDF vectorization for text representation
- **Class Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Multiple Models**: Comparison of Logistic Regression, XGBoost, and Naive Bayes
- **Comprehensive Evaluation**: Accuracy scores, classification reports, and confusion matrices

## Dataset

The project uses SMS message datasets:
- Training set: `SMS_train.csv`
- Test set: `SMS_test.csv`

Dataset structure:
- `Message_body`: The SMS text content
- `Label`: Classification (Spam/Non-Spam)

## Requirements

```python
pandas
numpy
scikit-learn
imblearn
spacy
xgboost
seaborn
matplotlib
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/sms-spam-classifier.git
cd sms-spam-classifier
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download spaCy English model:
```bash
python -m spacy download en_core_web_sm
```

## Usage

1. Ensure your dataset files (`SMS_train.csv` and `SMS_test.csv`) are in the project directory

2. Run the Jupyter notebook:
```bash
jupyter notebook Classifier.ipynb
```

3. Execute all cells to train and evaluate the models

## Model Performance

The project evaluates three different classification algorithms:

### Results Summary:

| Model | Accuracy | Key Characteristics |
|-------|----------|-------------------|
| **Naive Bayes** | **91%** | Best overall performance, lowest false positives |
| **XGBoost** | 90% | Strong performance but higher false positives |
| **Logistic Regression** | 87% | Baseline performance |

### Detailed Performance:

**Naive Bayes (Recommended):**
- Accuracy: 91%
- Precision (Non-Spam): 95%
- Precision (Spam): 89%
- Recall (Non-Spam): 82%
- Recall (Spam): 97%
- F1-Score: Highest for both classes

## Project Structure

```
├── Classifier.ipynb          # Main notebook with complete pipeline
├── SMS_train.csv            # Training dataset
├── SMS_test.csv             # Test dataset
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## Methodology

1. **Data Loading & Exploration**
   - Load SMS datasets
   - Analyze class distribution
   - Identify data imbalance (835 non-spam vs 122 spam messages)

2. **Text Preprocessing**
   - Lemmatization using spaCy
   - Stopword removal
   - Text cleaning and normalization

3. **Feature Engineering**
   - TF-IDF vectorization
   - Convert text to numerical features

4. **Class Imbalance Handling**
   - Apply SMOTE to balance the dataset
   - Generate synthetic samples for minority class

5. **Model Training & Evaluation**
   - Train multiple classification models
   - Evaluate using accuracy, precision, recall, F1-score
   - Generate confusion matrices for visual analysis

## Key Insights

- **Naive Bayes** emerges as the best model with 91% accuracy and the lowest false positive rate
- **SMOTE** effectively addresses class imbalance in the training data
- **Text preprocessing** (lemmatization and stopword removal) improves model performance
- **False positives** are particularly important in spam detection to avoid blocking legitimate messages

## Future Improvements

- Experiment with deep learning models (LSTM, BERT)
- Implement ensemble methods
- Add more sophisticated text preprocessing techniques
- Explore different feature extraction methods (Word2Vec, FastText)
- Implement real-time classification API

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or suggestions, please open an issue or contact [your-email@example.com]

---

**Note**: This classifier is designed for educational and research purposes. For production use, consider additional validation and testing with diverse datasets.