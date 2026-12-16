# %%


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
# # Explore the Midwest Survey dataset
#
# In this notebook, we will explore the **Midwest Survey** dataset from [skrub](https://skrub-data.org/).
#
# This dataset contains survey responses from people across the United States,
# asking them about their perception of the Midwest region.
#
# The goal is to predict the **Census Region** where a respondent lives,
# based on their survey answers.

# %% [markdown]
# ## Load the dataset

# %%
from skrub.datasets import fetch_midwest_survey

dataset = fetch_midwest_survey()

# X contains the features (the survey answers)
X = dataset.X
# y contains the target (the Census Region)
y = dataset.y

# %% [markdown]
# ## Question 1: How many examples are there in the dataset?
# Question 1 : Le jeu de données contients 2 494 exemples / répondants 
# et 28 colonnes de features 
# Donc comme dis si dessous pour ça on va Utilisez l'attribut `.shape` pour connaître le nombre de lignes et de colonnes.
# ' print(X.shape)
# print(f"{X.shape[0]} exemples (lignes) et {X.shape[1]} colonnes") '
#
#
#
# Use the `.shape` attribute to find out the number of rows and columns.

# %%
# Display the number of rows and columns


# %%
# You can also look at the first few rows of the dataset
X.head()

# %% [markdown]
# ## Question 2: What is the distribution of the target?
# La variable cible `y` indique la région de recensement de chaque répondant
# et on va Examiner combien de répondants appartiennent à chaque région
#
# IL faut Compter le nombre de répondants par région 
# y.value_counts()
#
# Visualiser la répartition de la variable cible à l'aide d'un graphique en barres
# indice : utiliser barh
# y.value_counts().sort_values().plot.barh(title="Répartition de la Census Region")

# %%
# Proportions (en %)
(y.value_counts(normalize=True) * 100).round(1)

# Pour pour repondre a cette question : la variable cible est-elle équilibrée (environ le même nombre d'exemples par classe) ou déséquilibrée ?
#
# La variable cible est déséquilibrée (9 classes). La région *East North Central* est prédominante
# (758 exemples, ~30 %), suivie par *West North Central* (358, ~14 %) et *Middle Atlantic* (334, ~13 %),
# tandis que *East South Central* (97) et *New England* (94) représentent chacune ~4 %.
# Une classe est donc environ 8 fois plus fréquente que les classes les moins représentées



# The target variable `y` tells us the Census Region of each respondent.
# Let's see how many respondents belong to each region.

# %%
# Count how many respondents belong to each region


# %%
# Visualize the target distribution with a bar plot
# hint: use barh


# %% [markdown]
# Is the target balanced (roughly the same number of examples per class) or imbalanced?

# %% [markdown]
# ## Question 3: What are the features that can be used to predict the target?
#
# Let's look at the column names and their data types.

# %%
# List all column names
X.columns.tolist()


# %%
# Show data types for each column
X.dtypes

# %% [markdown]
# How many features are numerical? How many are categorical (text)?

# %%
print(X.dtypes.value_counts())
print("Numériques :", X.select_dtypes(include="number").columns.tolist())
print("Catégorielles / texte :", len(X.select_dtypes(exclude="number").columns))

# %%
from skrub import TableReport
TableReport(X)

# Reponse Question 3:
# il y a **28 colonnes** : 27 catégorielles (textes  et 
# 1 numérique (`RespondentID`)
# `RespondentID` est un simple identifiant
# 
# On retrouve les colonnes « Do you consider X state as part of the Midwest », l'âge, le genre, le revenu,

# %% [markdown]
# ## Question 4: Are there any missing values in the dataset?
#
# Missing values can cause problems for machine learning models.
# Let's check if there are any.

# %%
# Check for NaN missing values
print("Total NaN :", X.isna().sum().sum())
X.isna().sum().sort_values(ascending=False).head()

# %% [markdown]
# Missing values can sometimes be encoded differently. Let's look at some columns more closely.

# %%
# Look at unique values for the Household_Income column
X["Household_Income"].unique()

# %%
# Look at unique values for the Education column
X["Education"].unique()

# %% [markdown]
# Do you see a special value that could represent missing data?

# %%
# iL faut compter les "?" par colonne
(X == "?").sum().sort_values(ascending=False).head(5)

#Réponse Question 4 : Oui, il y a des valeurs manquantes dans le jeu de données. 
# Certaines colonnes contiennent des "?" qui représentent des valeurs manquantes. 
# Par exemple, la colonne `Household_Income` a 1 000 "?" et la colonne `Education` a 500 "?".

# Il il a aucune valeur NaN au sens pandas


# %% [markdown]
# ## Question 5: What is the most common answer to "How much do you personally identify as a Midwesterner"?
#
#
# ** la réponse la plus fréquente est "Not at all" (965 répondants, ~39 %),
# devant "A lot" (697), « Some » (528) et "Not much" (304).
#
# Let's explore this important feature.

# %%
# TODO: display the value counts for the column
# "How_much_do_you_personally_identify_as_a_Midwesterner"


# %%
# TODO: make a bar plot of the results


# %% [markdown]
# ## Bonus: Explore another feature
# X["Age"].value_counts().plot.barh(title="Répartition par tranche d'âge")
#
#
# Pick another column and explore its distribution.
# For example: `Gender`, `Age`, or one of the
# "Do you consider X state as part of the Midwest" columns.

# %%
# TODO: explore a column of your choice

