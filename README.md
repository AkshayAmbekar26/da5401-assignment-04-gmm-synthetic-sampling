# DA5401 A4: GMM-Based Synthetic Sampling for Imbalanced Data

[cite_start]This repository contains the Jupyter Notebook submission for the assignment "DA5401 A4: GMM-Based Synthetic Sampling for Imbalanced Data"[cite: 1].

## Assignment Objective

This project addresses the challenge of building a robust fraud detection model from a highly imbalanced dataset. The primary objective is to implement a sophisticated, model-based approach using a Gaussian Mixture Model (GMM) to generate synthetic samples for the minority (fraudulent) class.

The effectiveness of this probabilistic data augmentation technique is then evaluated by comparing the performance (Precision, Recall, and F1-Score) of classifiers trained on the balanced data against a baseline model trained on the original, imbalanced data.

## The Problem: Class Imbalance in Fraud Detection

[cite_start]The dataset used, `creditcard.csv`[cite: 12, 17], demonstrates severe class imbalance:

* **Legitimate Transactions (Class 0):** 284,315
* **Fraudulent Transactions (Class 1):** 492

Fraudulent transactions constitute a mere **0.1727%** of the entire dataset. This imbalance poses a significant problem for standard classifiers, which tend to achieve high accuracy by predicting the majority class, thereby failing to learn the patterns of the rare minority (fraud) class.

## Methodology

This analysis is divided into three parts as outlined in the notebook and the assignment prompt:

### Part A: Baseline Model and Data Analysis
1.  **Data Analysis:** The dataset is loaded and the extreme class imbalance (0.1727% minority) is quantified and visualized.
2.  **Preprocessing:** `Time` and `Amount` features are scaled using `StandardScaler`.
3.  **Data Splitting:** The data is split into training and testing sets, ensuring the test set maintains the original, severe class imbalance via stratification, as required.
4.  **Baseline Model:** A Logistic Regression classifier is trained on the original, imbalanced training data to establish baseline performance metrics (Precision, Recall, F1-Score).

### Part B: GMM for Synthetic Sampling
1.  **Theoretical Foundation:** A markdown discussion contrasts the geometric approach of SMOTE with the probabilistic, model-based approach of GMM, arguing that GMM is theoretically superior for capturing complex, multi-modal minority distributions (like different types of fraud).
2.  **GMM Implementation:** A Gaussian Mixture Model is fitted *only* to the minority (fraud) class data from the training set.
3.  **Optimal Component Selection:** The optimal number of components ($k$) for the GMM is determined using the Bayesian Information Criterion (BIC), which minimized at **$k=3$**. This suggests the fraud data is best modeled as a mixture of three distinct distributions.
4.  **Dataset 1 (GMM Oversampling):** The fitted GMM (with $k=3$) is used to generate new synthetic fraud samples to create a fully balanced (1:1 ratio) dataset by oversampling the minority class to match the majority class.
5.  **Dataset 2 (Hybrid CBU+GMM):** A second, smaller balanced dataset is created using a hybrid technique:
    * **Clustering-Based Undersampling (CBU):** The majority (legitimate) class is undersampled using `ClusterCentroids` to reduce its population while preserving its informational structure.
    * **GMM Oversampling:** The GMM is then used to generate just enough synthetic fraud samples to match this new, smaller majority population.

### Part C: Performance Evaluation and Conclusion
1.  **Model Training:** Two new Logistic Regression classifiers are trained, one on each of the balanced datasets (GMM Oversampling and Hybrid CBU+GMM).
2.  **Comparative Analysis:** The performance of all three models (Baseline, GMM-Oversampled, Hybrid) is evaluated on the original, imbalanced test set. A summary table and bar chart are generated to compare their Precision, Recall, and F1-scores for the fraud class.

## Key Findings & Recommendation

The analysis revealed a dramatic trade-off between Recall and Precision:

* **Recall (Fraud Detection):** The GMM-based techniques were a major success in improving detection. The baseline model caught only 64.3% of frauds, while the GMM-Oversampling and Hybrid models detected 90.8% and 88.8%, respectively. This confirms the GMM successfully modeled the fraud class.
* **Precision (False Positives):** This success came at a catastrophic cost. The baseline model's precision was 82.9% (highly reliable when it raised an alarm). The GMM-Oversampling model's precision collapsed to 8.3%, and the Hybrid model's fell to just 4.7%. This indicates an enormous volume of false positives, rendering the models operationally unusable.
* **F1-Score:** Consequently, the baseline's balanced F1-Score (0.7241) significantly outperformed the F1-Scores of the GMM models (0.1528 and 0.0888).

**Final Recommendation:** As a standalone solution paired with a Logistic Regression classifier, GMM-based sampling is **not recommended** for this problem.

**Justification:** The GMM is theoretically sound and successfully generated complex synthetic samples that taught the model to identify fraud (hence the high recall). However, these samples created a massive, complex overlap with the majority class. The required Logistic Regression classifier, being a linear model, was incapable of finding a clean boundary. It became hyper-sensitive, sacrificing all precision to capture the new synthetic data, leading to an overwhelming number of false positives. This technique would likely be more effective if paired with sophisticated, non-linear classifiers (e.g., Gradient Boosting or Neural Networks) capable of handling the complex decision boundaries it creates.

## Libraries & Environment

This notebook utilizes the following core Python libraries:

* **Data Handling:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Scikit-learn:** `sklearn.model_selection.train_test_split`, `sklearn.preprocessing.StandardScaler`, `sklearn.linear_model.LogisticRegression`, `sklearn.mixture.GaussianMixture`, and various `sklearn.metrics`.
* **Imbalanced-learn:** `imblearn.under_sampling.ClusterCentroids`

## How to Run

1.  Clone this repository.
2.  Ensure you have the required libraries installed (e.g., `pip install pandas scikit-learn seaborn imbalanced-learn`).
3.  Place the `creditcard.csv` dataset in the same directory as the notebook.
4.  Run all cells in the Jupyter Notebook `da5401-a4-gmm.ipynb`.
