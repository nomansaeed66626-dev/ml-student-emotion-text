# Comparative Analysis of Machine Learning Models for Predicting Student Emotional State from Text

**Group members:** Noman Saeed and Altaf Hussain
**University:** University of Lahore, Department of Computer Science and Information Technology
**Course:** Introduction to Machine Learning (course project)

## Overview
This project predicts which emotional-state category a piece of text belongs to: Normal, Stress, Anxiety, Low mood or Needs urgent attention. It combines three public datasets into one dataset, trains a dummy baseline and six machine learning models, and compares them with metrics that suit imbalanced classes. The result is a screening aid that could point people to human support. It is not a diagnosis.

## Dataset
The final dataset has 54,280 rows and 18 columns: the text, the label, the source, and 15 engineered features. The source column is used for analysis only, not as a model feature.

| Source | Rows used | Link |
|---|---|---|
| Sentiment Analysis for Mental Health (Kaggle) | 47,645 | https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health |
| GoEmotions (Hugging Face) | 6,268 | https://huggingface.co/datasets/google-research-datasets/go_emotions |
| Dreaddit (Hugging Face) | 367 | https://huggingface.co/datasets/andreagasparini/dreaddit |

Class counts: Normal 19,032, Low mood 17,632, Needs urgent attention 10,631, Anxiety 4,329, Stress 2,656. More detail is in `Dataset/Dataset_Information.txt`.

## Methods
- **Cleaning:** web links and extra spaces removed, empty texts, duplicate texts and texts with conflicting labels removed
- **Features:** TF-IDF on the text, plus 15 engineered features (length, punctuation, first-person words, negation words, writing style and VADER sentiment scores)
- **Split:** 70 percent train (37,996 rows) and 30 percent test (16,284 rows), stratified, random seed 42
- **Models:** Dummy baseline, Logistic Regression, Naive Bayes, Linear SVM, Decision Tree, Random Forest, XGBoost
- **Tuning:** randomized search with 3-fold cross-validation, scored by macro F1
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and recall on the urgent class

## Results (test set, 16,284 rows)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Dummy baseline | 0.351 | 0.104 |
| Logistic Regression | 0.771 | 0.737 |
| Naive Bayes | 0.709 | 0.634 |
| Linear SVM | 0.778 | 0.739 |
| Decision Tree | 0.692 | 0.642 |
| Random Forest | 0.720 | 0.679 |
| XGBoost | 0.778 | 0.751 |

XGBoost gave the best macro F1 (0.751), with a recall of 0.758 on the Needs urgent attention class. The top three models are close. About 1 in 4 urgent cases is still missed, so the model should only be used as a screening aid.

## Repository structure
```
Code/            notebook (ML_Project.ipynb), requirements.txt, figures, outputs
Dataset/         final dataset (zipped) and Dataset_Information.txt
Report/          project report (PDF) and Turnitin similarity report
Presentation/    PowerPoint slides
Links.txt        dataset links, GitHub link and video link
README.md        this file
```

## How to run
1. Install the libraries: `pip install -r Code/requirements.txt`
2. Unzip the dataset and place `final_dataset.csv` in the same folder as the notebook.
3. Open `Code/ML_Project.ipynb` in JupyterLab or Google Colab.
4. Run all cells from the top. The full run takes about 20 to 30 minutes.

## Limitations
- The data comes from social media, not from students
- Labels come from different datasets and are noisy
- Normal texts are much shorter than the others, so text length may help the model
- Results come from one train-test split, and tuning used a sample of the training data
- English only

## Note on data
Check the license of each source dataset before sharing the data further.
