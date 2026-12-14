# Project Overview

## Robustness of Missing Data on Supervised Learning

This project investigates how different missing-data handling techniques affect the performance of supervised machine learning models. It is an extension of the research paper *"Effective and Efficient Handling of Missing Data in Supervised Machine Learning"* by Popoola et al. (2025).

The base paper concluded that Complete Case Analysis (CCA) performed better than other missing-data treatment techniques. However, its experiments used only Random Forest for classification and Linear Regression for regression.

Our project addresses this research gap by examining whether the effectiveness of CCA remains consistent across different machine learning models.

## Objectives

- To reproduce the baseline experiments of the original research paper.
- To evaluate the performance of additional machine learning models.
- To compare different missing-data treatment techniques.
- To investigate whether the effectiveness of CCA depends on the machine learning model used.
- To identify the most suitable missing-data treatment approach based on experimental results.

## Methodology

The experiments were conducted using six benchmark datasets from the UCI Machine Learning Repository, covering both classification and regression tasks.

Missing values were introduced at different rates (5%, 25%, 50%, and 75%) using three missing-data mechanisms:

- MCAR (Missing Completely At Random)
- MAR (Missing At Random)
- MNAR (Missing Not At Random)

Five missing-data treatment techniques were evaluated:

1. Complete Case Analysis (CCA)
2. Mean Imputation
3. Hot Deck Imputation
4. Regression Imputation
5. Multiple Imputation (MICE)

The study evaluated five model implementations:

- Random Forest
- Linear Regression
- Decision Tree
- Support Vector Machine with Radial Kernel (SVM Radial)
- Ranger

A 70:30 train-test split and 10-fold cross-validation were used. Classification performance was evaluated using Cohen's Kappa, while regression performance was evaluated using R².

## Key Findings

- CCA performed better than Hot Deck Imputation in all 20 comparisons.
- CCA performed better than Mean Imputation in 16 out of 20 comparisons.
- CCA performed better than Regression Imputation in 15 out of 20 comparisons.
- CCA performed better than Multiple Imputation in 12 out of 20 comparisons.
- The advantage of CCA varied across different machine learning models.
- The direction of CCA's performance difference remained consistent across all four models in only 9 out of 20 dataset-method combinations.
- Ranger and SVM Radial demonstrated strong regression performance compared with the Linear Regression baseline.

## Conclusion

The experimental results partially support the findings of the original research paper. Although Complete Case Analysis is a simple and competitive approach, it is not universally superior to all imputation techniques.

Its effectiveness depends on the dataset and the machine learning model being used. Therefore, missing-data treatment methods should be evaluated alongside the selected machine learning algorithm rather than assuming that one technique is always the best.

## Future Scope

Future work may include:

- Implementing advanced imputation techniques such as KNN and MissForest.
- Testing the methodology on larger and more diverse datasets.
- Applying systematic hyperparameter tuning.
- Conducting statistical significance tests.
- Evaluating performance on larger real-world datasets.

## Research Contribution

The main contribution of this project is demonstrating that the effectiveness of missing-data handling techniques, particularly CCA, can vary depending on the machine learning model. This provides a more comprehensive understanding of missing-data treatment in supervised machine learning.
