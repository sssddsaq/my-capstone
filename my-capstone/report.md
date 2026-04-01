# Titanic Capstone Project — Report

## 1. Introduction

This project analyzes the Titanic dataset from Kaggle, containing 891 passenger records with 12 features including demographics, ticket information, and survival status. The goal was to explore three key questions: (1) What factors most influenced survival on the Titanic? (2) Did the "women and children first" evacuation policy hold true in the data? (3) How much did wealth — measured by ticket class and fare — affect a passenger's chances of survival?

## 2. Cleaning Summary

The raw data required several cleaning steps before analysis. Column names had extra whitespace and were stripped. Age (19.9% missing) was filled with the median value of 28, chosen over the mean because the distribution is right-skewed. The Cabin column was dropped entirely due to 77% missing values — imputation would have fabricated data for most rows. Embarked (only 2 missing) was filled with the mode "S" (Southampton), since 72% of passengers boarded there. Fare outliers were capped at the 99th percentile ($249) rather than removed, preserving passenger records while reducing extreme influence. A reusable `clean_data()` function wraps all steps and passes 3 assertions confirming no nulls in Survived/Age and correct column count.

## 3. Feature Engineering Summary

Several new features were engineered to capture survival-relevant patterns. `family_size` (SibSp + Parch + 1) measures total family aboard, and `fare_per_person` (Fare / family_size) adjusts for shared tickets. Sex and Embarked were one-hot encoded as nominal categories. Pclass was ordinal-encoded (1st → 3, 2nd → 2, 3rd → 1) so higher values represent better class. Fare was log-transformed with `np.log1p()` to reduce its heavy right skew (skewness dropped from 3.11 to 0.34). Age was binned into life stages: Child (0–12), Teen (13–19), Adult (20–40), Middle-aged (41–60), and Senior (61+). Redundant features with correlation > 0.95 were identified and dropped (Age/Age\_scaled, Fare/Fare\_scaled, Sex\_female/Sex\_male).

## 4. Key Findings

**Finding 1 — Sex was the strongest predictor of survival.** Female passengers survived at 74.2% compared to only 18.9% for males. This confirms the "women and children first" evacuation policy was broadly followed. The correlation between being female and surviving (r = +0.54) was the strongest of any feature.

**Finding 2 — Ticket class had a massive effect.** First-class passengers survived at 63.0%, second-class at 47.3%, and third-class at only 24.2%. The combination was stark: 96.8% of first-class women survived, while only 13.5% of third-class men did. Wealth quite literally bought proximity to lifeboats.

**Finding 3 — Family size had a "sweet spot."** Children (age 0–12) had the highest survival rate at 58.0%, supporting the "children first" narrative. Passengers with 2–3 family members survived at higher rates than solo travelers or very large families (7+ members). Traveling alone offered no one to help you, while very large families may have struggled to stay together during evacuation.

![Survival by Class and Sex](data/cleaned/chart5_groupby.png)

## 5. What I Would Do Next

With more time, the next steps would be to train a logistic regression model to quantify each feature's predictive power, followed by a random forest for comparison. Extracting titles from the Name column (Mr, Mrs, Miss, Master) could reveal additional patterns — "Master" was used for young boys, who likely received evacuation priority. The interaction between sex and class deserves deeper investigation, as the survival gap between 1st-class and 3rd-class women (96.8% vs 50.0%) suggests class mattered even among women.
