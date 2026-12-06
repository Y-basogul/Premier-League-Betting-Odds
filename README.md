# Premier League Match Outcome Prediction & Value Betting Pipeline

A machine learning project that predicts English Premier League 1X2 match outcomes (**Home**, **Draw**, or **Away**) using neural networks and tests whether those probability estimates can identify value betting opportunities against opening bookmaker odds.

---

## Overview

Bookmakers set opening odds based on team strength, market expectations, and public sentiment. This project builds an end-to-end pipeline that:
1. Engineers pre-match football features from historical match data and odds.
2. Trains and tunes neural networks to output calibrated win/draw/loss probabilities.
3. Evaluates the models chronologically on unseen future fixtures to simulate a disciplined value-betting strategy.

---

## Methodology

### 1. Data Cleaning & Feature Engineering
Historical Premier League match results, match statistics, and bookmaker odds are cleaned and merged into a leak-free dataset where every row only contains information known *before* kickoff:
* **Rolling Team Form:** Recent averages for goals scored/conceded, shots, shots on target, and shooting efficiency.
* **Team Strength & Context:** Dynamic Elo ratings, rest days between matches, head-to-head history, and indicators for newly promoted clubs.
* **Market Priors:** Opening bookmaker odds converted into vig-removed implied probabilities for Home, Draw, and Away outcomes.

### 2. Chronological Train / Validation / Test Split
To prevent data leakage and mirror real-world forecasting, matches are split strictly by date rather than randomly:
* **Training Set:** Used to fit the neural networks.
* **Validation Set:** Used for hyperparameter tuning and early stopping.
* **Out-of-Sample Test Set:** Completely unseen future matches used for final probability evaluation and betting simulations.

### 3. Neural Network Models & Ensemble Blending
Two multi-class neural networks are tuned with **Bayesian Optimization** to minimize multi-class log-loss:
* **Model A (Fundamental):** Predicts match outcomes using only team performance, Elo ratings, and match context—without seeing bookmaker odds.
* **Model B (Market-Anchored):** Combines all fundamental features with opening market implied probabilities.
* **50/50 Ensemble Blend:** Averages the predicted probabilities from Model A and Model B to smooth out extreme predictions and improve overall calibration.

### 4. Value Betting Evaluation
For each match in the unseen test set, the model's predicted probabilities are compared against Bet365 opening odds:
* **Edge Detection:** A bet is only placed when the model's estimated win probability exceeds the bookmaker's implied probability by a chosen minimum edge threshold.
* **Diagnostics & Visualizations:** The pipeline exports match-level predictions and generates charts tracking probability calibration, feature importance, cumulative bankroll performance, drawdowns, and risk-adjusted Sharpe ratios across edge thresholds.

---

## Repository Structure

```text
├── data_prep.py                                              # Cleans raw match data and builds pre-match rolling, Elo, and market features
├── Neural Network with Bayesian Optimization_yes_implied.py  # Tunes and trains Model A & Model B, runs the ensemble backtest, and saves plots
├── model_comparison_summary.csv                              # Performance summary across models and minimum edge thresholds
├── test_predictions_and_odds.csv                             # Out-of-sample match predictions, opening/closing odds, and outcomes
└── results/                                                  # Generated calibration curves, feature importance, and bankroll/Sharpe plots