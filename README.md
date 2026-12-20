Alcoholism Detection Using EEG Spectrogram Images and Machine Learning
Using an EEG Alcohol Identifier and Machine Learning for Alcoholism Classification

By Cagla Huner

Github: https://img.shields.io/badge/GitHub-Project-181717?logo=github 

Streamlit app: https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit

1. Project Overview

This project investigates the use of EEG (Electroencephalography) spectrogram images and machine learning techniques to distinguish between alcoholic and non-alcoholic participant groups.
EEG records the electrical activity of the brain at the scalp. Spectrogram images provide a visual representation of how the frequency content of EEG signals changes over time.

The project uses image-derived numerical features extracted from EEG spectrogram images to train and evaluate seven machine learning classifiers. The main focus is to investigate whether these features contain sufficient information to distinguish between the two labelled groups and to compare the performance of linear and non-linear classification models.

An interactive Streamlit application was also developed, allowing users to upload EEG spectrogram images and obtain a predicted classification.

This project is an educational and exploratory research demonstration, not a medical diagnostic tool.

2. Research Aims and Objectives

Research Aim:
To investigate whether numerical features extracted from EEG spectrogram images can distinguish between alcoholic and non-alcoholic participant groups using machine learning classification techniques.

Research Question:
Can numerical image features distinguish the two labelled groups in the EEG spectrogram dataset?

Hypothesis:
Image-derived features from EEG spectrograms can distinguish alcoholic from non-alcoholic participants, and because these differences are expected to be complex rather than linear, non-linear classifiers will outperform linear ones.

Research Objectives:
To investigate EEG spectrogram images as a source of features for classification.
To preprocess and normalize the EEG spectrogram images.
To extract numerical image features for machine learning.
To train and compare seven different classification algorithms.
To evaluate model performance using five-fold stratified cross-validation.
To identify the best-performing classification model.
To develop an interactive Streamlit application for EEG spectrogram image classification.

3. Dataset and Source

The project is created by using a publicly available Kaggle dataset containing EEG spectrogram images for alcoholism detection.

The dataset contains 5,750 EEG spectrogram images, divided equally between two labelled groups.

Dataset Information:
Total images:	5,750
Alcoholic group:	2,875 images
Non-alcoholic group:	2,875 images
Brain channels:	12
Data type:	EEG spectrogram images
Source:	Kaggle

The images are derived from EEG signals recorded across 12 brain channels and represent changes in frequency content over time.

The images were used to extract numerical features, which were subsequently used to train and evaluate the machine learning models.

Dataset Reference:
Shahriar, M. S. (2024). EEG Spectrogram Images for Alcoholism Detection. Kaggle.
https://doi.org/10.34740/KAGGLE/DSV/9335524

4. Methodology and Technologies Used

Methodology:
This project used pre-existing EEG spectrogram images from a publicly available Kaggle dataset. Only the training set of the dataset was analysed.
All analysis was carried out using Python, with GitHub Codespaces used for code development and GitHub used for version control.

The methodology consisted of the following steps:

 Dataset Selection:
 
Pre-existing EEG spectrogram images were obtained from the publicly available Kaggle dataset. The images represented two labelled groups: alcoholic and non-alcoholic participants.

Image Preprocessing:

The spectrogram images were converted to grayscale to simplify image analysis.

Image Normalization:

Pixel intensities were normalized before image features were extracted.

Feature Extraction:

Numerical image features were extracted from the pre-existing EEG spectrogram images to provide input variables for the machine learning classifiers.

Machine Learning Classification:

Seven machine learning classifiers were compared to investigate their ability to distinguish between the alcoholic and non-alcoholic groups.

Model Evaluation:

Five-fold stratified cross-validation was used to evaluate the classifiers. This method preserves the proportion of alcoholic and non-alcoholic samples in each fold.

Results and Visualization:

The classification results were summarized using figures, including model accuracy comparisons, a confusion matrix, and an ROC curve.

Interactive Streamlit Application:

A Streamlit application was developed to allow users to upload an EEG spectrogram image and receive a predicted classification as alcoholic or non-alcoholic.

Machine Learning Algorithms

Seven machine learning classifiers were compared in this project:

Non-linear classifiers:
Random Forest
Support Vector Machine (SVM - RBF)
Gradient Boosting
Decision Tree
K-Nearest Neighbors (KNN)

Linear classifiers:
Linear Discriminant Analysis (LDA)
Logistic Regression

All seven models were evaluated using five-fold stratified cross-validation to compare their classification performance.

Technologies Used:

Python
Streamlit
GitHub
GitHub Codespaces

5. Key Findings and Results

The experimental results showed that non-linear classifiers generally outperformed linear classifiers.

Classification Accuracy:

Random Forest	87.46%
SVM (RBF)	87%
Gradient Boosting	85%
Decision Tree	82%
KNN	80%
LDA	64%
Logistic Regression	62%
Best-Performing Model: Random Forest

Random Forest achieved the highest mean cross-validated accuracy.

Mean accuracy: 87.46%
Standard deviation: 1.26%
ROC-AUC: 0.9441

Confusion Matrix and ROC Analysis

The Random Forest model correctly classified most of the EEG spectrogram images:
2,582 non-alcoholic images were correctly classified.
2,447 alcoholic images were correctly classified.
293 non-alcoholic images were incorrectly classified.
428 alcoholic images were incorrectly classified.

The ROC-AUC score was 0.9441, indicating strong classification performance.

Results:

The results suggest that EEG spectrogram images contain useful information for distinguishing the two dataset groups.
Non-linear models, particularly Random Forest, SVM (RBF), and Gradient Boosting, performed better than the simpler linear models.
These findings support the hypothesis that the relationships between the extracted image features and the class labels may involve complex, non-linear patterns.

6. Limitations and Future Improvements

Limitations:

Multiple images from the same participant may appear in different cross-validation folds, potentially affecting the evaluation.
Image formatting, colour maps, and acquisition artefacts may influence classification results.
Image intensity statistics do not directly measure EEG frequency-band power.
Independent external validation has not been established.
The model cannot diagnose alcoholism or determine an individual's current alcohol consumption.
The results should be interpreted as exploratory rather than clinical evidence.

Potential Future Improvements:

Using participant-level grouped cross-validation to reduce potential data leakage.
Testing the models on independent EEG datasets.
Investigating additional EEG signal-processing and spectral features.
Exploring deep learning approaches for spectrogram image classification.
Improving model robustness and evaluating performance across different datasets.
Investigating model interpretability to better understand which image features contribute to classification.

7. Deployed Streamlit Application

An interactive Streamlit application was developed as part of this project.
The application allows users to upload EEG spectrogram images and explore their classification using the trained machine learning model.
https://alcohol-4m9mrpeizohdnkphmqx7mu.streamlit.app/
Users can upload a compatible EEG spectrogram image through the application and obtain a predicted dataset classification.

The application is intended for research and educational demonstration only. Its predictions should not be used for medical diagnosis or healthcare decisions.

8. Conclusion

This project explored the potential of EEG spectrogram image features for distinguishing between alcoholic and non-alcoholic participant groups using machine learning.
Seven classification algorithms were compared using five-fold stratified cross-validation. Random Forest achieved the highest reported mean accuracy of 87.46%, followed closely by SVM (RBF) and Gradient Boosting.
The results suggest that non-linear machine learning models can capture patterns in EEG spectrogram image features that simpler linear models may not capture as effectively.
An interactive Streamlit application was also developed to demonstrate the classification process.
Further research involving independent datasets and participant-level validation is necessary before drawing stronger conclusions about the generalizability of these findings.

9. References

Shahriar, M. S. (2024). EEG Spectrogram Images for Alcoholism Detection. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/9335524
https://alcohol-4m9mrpeizohdnkphmqx7mu.streamlit.app/


GitHub Repository: https://github.com/caglahuner/alcohol

