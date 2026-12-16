# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compare machine learning models
#
# In this notebook, we will compare 3 pre-trained models that predict the
# **Census Region** of a respondent based on their survey answers.
#
# The 3 models are:
# - **Logistic Regression**: a simple linear model
# - **Random Forest**: a model based on many decision trees
# - **Gradient Boosting**: a model that builds trees sequentially

# %% [markdown]
# ## Load the dataset

# %%
from skrub.datasets import fetch_midwest_survey

dataset = fetch_midwest_survey()
X = dataset.X
y = dataset.y

# %%
# To simplify evaluation, we will group categories in the target to deal with a binary classification problem instead of a multiclass one.
y = y.apply(lambda x: "North Central" if x in ["East North Central", "West North Central"] else "other")

# %%
sample_idx = X.sample(n=1000, random_state=1).index
X_train = X.loc[sample_idx].reset_index(drop=True)
y_train = y.loc[sample_idx].reset_index(drop=True)
X_test = X.drop(sample_idx).reset_index(drop=True)
y_test = y.drop(sample_idx).reset_index(drop=True)

# %% [markdown]
# ## Load the 3 models
#
# The models were saved as `.pkl` files. We use `joblib` to load them.

# %%
import joblib
from midwest_survey_models.transformers import NumericalStabilizer

model_lr = joblib.load("../model_logistic_regression.pkl")
model_rf = joblib.load("../model_random_forest.pkl")
model_gb = joblib.load("../model_gradient_boosting.pkl")

# %% [markdown]
# Let's inspect what each model looks like. They are **pipelines**: they
# first transform the data, then make predictions.

# %%
model_lr

# %%
model_rf

# %%
model_gb

# %% [markdown]
# ## Evaluate the models with cross-validation
#
# To fairly evaluate each model, we use **cross-validation**.
# This means we train and test the model on different parts of the data multiple times, so we can see how well it generalizes.
#
# We use `cross_val_score` to get the score for every fold in cross-validation.

# %%
from sklearn.model_selection import cross_val_score

cv_lr = cross_val_score(model_lr, X, y, cv=5)
cv_rf = cross_val_score(model_rf, X, y, cv=5)
cv_gb = cross_val_score(model_gb, X, y, cv=5)

# %%
import pandas as pd

pd.DataFrame(
    {"Logistic Regression": cv_lr, "Random Forest": cv_rf, "Gradient Boosting": cv_gb}
).agg(["mean", "std"]).round(3)

# %% [markdown]
# ## Question 6: Among the three models, which one has the best recall?
#
# The **classification report** shows precision, recall, and f1-score for each class.
#
# - **Precision**: among all predictions for a class, how many were correct?
# - **Recall**: among all real examples of a class, how many were found?
# - **F1-score**: a balance between precision and recall
#
# We will define the positive class as "North Central".

# %%
y_pred_lr = model_lr.predict(X_test)

# %%
from skore import EstimatorReport
report = EstimatorReport(estimator = model_lr,
                X_test = X_test,
                y_test = y_test)
report.help()

# %%
report.metrics.summarize(pos_label="North Central").frame()

# %%
# Même rapport skore pour les 3 modèles
models = {
    "Logistic Regression": model_lr,
    "Random Forest": model_rf,
    "Gradient Boosting": model_gb,
}
reports = {
    name: EstimatorReport(estimator=m, X_test=X_test, y_test=y_test)
    for name, m in models.items()
}
pd.concat(
    {name: r.metrics.summarize(pos_label="North Central").frame() for name, r in reports.items()},
    axis=1,
)

# %%
# Vérification avec scikit-learn : classification report pour chaque modèle
from sklearn.metrics import classification_report, recall_score

for name, m in models.items():
    print("=" * 60)
    print(name)
    print(classification_report(y_test, m.predict(X_test), zero_division=0))

recalls = {
    name: recall_score(y_test, m.predict(X_test), pos_label="North Central")
    for name, m in models.items()
}
pd.Series(recalls, name="recall (North Central)").round(3)

# %% [markdown]
# Which model has the highest recall?
#
# **Réponse Q6 :** **Gradient Boosting**, avec un rappel de **0,99** sur « North Central »
# (Random Forest : 0,92 ; Logistic Regression : **0,00**).
#
# ⚠️ La régression logistique ne prédit *jamais* « North Central » : son accuracy (~0,55) est
# celle d'un classifieur qui répond toujours « other ». Cause : la colonne `RespondentID`
# (valeurs ~3·10⁹) n'est pas normalisée, le solveur `lbfgs` ne converge pas et le modèle
# reste sur la probabilité a priori (~0,55 pour « other »). C'est ce que corrige le
# `NumericalStabilizer` dans les pipelines d'arbres.

# %% [markdown]
# ## Question 7: Which model has the best practical application?
#
# Let's say that it costs 10 to make a false positive error, while it costs 1 to make a false negative error. Correctly predicting a positive example gains 5, while correctly predicting a negative example gains 2.

# %%
from sklearn.metrics import confusion_matrix

POS = "North Central"
rows = {}
for name, m in models.items():
    tn, fp, fn, tp = confusion_matrix(y_test, m.predict(X_test), labels=["other", POS]).ravel()
    gain = 5 * tp + 2 * tn - 10 * fp - 1 * fn
    rows[name] = {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
                  "gain total": gain, "gain moyen / exemple": round(gain / len(y_test), 2)}
pd.DataFrame(rows).T

# %% [markdown]
# Which model makes the most meaningful predictions in practice?
#
# **Réponse Q7 :** **Gradient Boosting** : gain total de **4 629** (≈ 3,10 par exemple),
# contre 4 293 pour Random Forest et seulement 981 pour la régression logistique.
# Gradient Boosting commet à la fois le moins de faux positifs (27, coût 10 chacun)
# et le moins de faux négatifs (7).
# La régression logistique « gagne » 981 uniquement parce qu'elle répond toujours « other » :
# ses prédictions n'ont aucun sens métier (rappel nul).

# %% [markdown]
# ## Question 8: Which model generalizes the best?
#
# To understand generalization, we compare the **training score** (how well the model fits the data it was trained on) with the **test score** (how well it performs on unseen data).
#
# A big gap between the two means the model is **overfitting**.  
#
# We don't want to do this only once, but several times. Use cross-validation for that. You can either use cross-validation from scikit-learn, or the CrossValidationReport from skore.

# %%
from sklearn.model_selection import cross_validate

gaps = {}
for name, m in models.items():
    res = cross_validate(m, X, y, cv=5, return_train_score=True)
    gaps[name] = {
        "train (moyenne)": res["train_score"].mean(),
        "test (moyenne)": res["test_score"].mean(),
        "écart train - test": res["train_score"].mean() - res["test_score"].mean(),
        "écart-type test": res["test_score"].std(),
    }
pd.DataFrame(gaps).T.round(3)

# %% [markdown]
# Which model has the smallest gap between train and test accuracy?
# That model generalizes the best.
#
# Which model has the largest gap? That model is likely **overfitting**.
#
# **Réponse Q8 :**
# - Régression logistique : écart ≈ **0,00**, mais c'est un faux positif de « bonne généralisation » :
#   train et test valent ~0,55 (classe majoritaire), le modèle **sous-apprend** (underfitting).
# - Random Forest : train 1,00 / test ≈ 0,934, écart ≈ **0,066**.
# - Gradient Boosting : train 1,00 / test ≈ 0,92-0,93, écart ≈ **0,07-0,08** (le plus grand des trois ;
#   scores par fold nettement plus variables : écart-type ≈ 0,06 contre ≈ 0,02 pour Random Forest,
#   avec un fold autour de 0,84).
#
# Parmi les modèles qui apprennent réellement, **Random Forest généralise légèrement mieux**
# (écart plus faible, bien plus stable d'un fold à l'autre). Les deux modèles d'arbres sont en
# **surapprentissage** (score train de 1,00). Gradient Boosting est le plus sujet à l'overfitting.

# %%
