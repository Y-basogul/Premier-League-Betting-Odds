import os
import copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Saves PNG charts cleanly in the background without pop-up windows
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import torch
import torch.nn as nn
import optuna

torch.set_num_threads(1)  # Fixes macOS multi-thread slowdown on small tabular networks (5x-10x faster)

# Silence Optuna's per-trial spam and lock random seeds for reproducibility
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.manual_seed(42)
np.random.seed(42)

# Output folder for all CSV tables and PNG charts
results_dir = "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Results"
os.makedirs(results_dir, exist_ok=True)


# =========================================================================
# STEP 1 & 2: LOAD DATA, CHRONOLOGICAL SPLIT (70/15/15), & LEAK-FREE SCALING
# =========================================================================
df = pd.read_csv("/Users/ybasogul/Desktop/Projects/Sports Betting Odds/footy_data_prep_is_done.csv")
df = df.sort_values("Match_ID").reset_index(drop=True)

market_cols = ["Prob_H", "Prob_D", "Prob_A"]

fundamental_cols = [
    "Home_Elo", "Away_Elo", "Elo_Diff",
    "H_SOT_For", "H_SOT_Ag", "H_SOT_Share", "H_SOT_Diff",
    "A_SOT_For", "A_SOT_Ag", "A_SOT_Share", "A_SOT_Diff",
    "H_Form_vs_Mkt", "A_Form_vs_Mkt",
    "H_Venue_SOT_Share", "A_Venue_SOT_Share",
    "H_Venue_Form_vs_Mkt", "A_Venue_Form_vs_Mkt",
    "H_Rest_Days", "A_Rest_Days", "Rest_Diff",
    "H_Is_Promoted", "A_Is_Promoted",
    "H_H2H_PPG", "A_H2H_PPG", "H2H_Valid",
    "H_Goals_For", "H_Goals_Ag", "A_Goals_For", "A_Goals_Ag"
]

cols_A = fundamental_cols                # 29 features (blind to today's odds)
cols_B = market_cols + fundamental_cols  # 32 features (market-anchored)

train_end = 2275  
val_end   = 2762  

train_df = df.iloc[:train_end].copy()
val_df   = df.iloc[train_end:val_end].copy()
test_df  = df.iloc[val_end:].copy()        # All 788 out-of-sample matches (488 + 170 + 130)

train_df = df.iloc[:train_end].copy()
val_df   = df.iloc[train_end:val_end].copy()
test_df  = df.iloc[val_end:].copy()        

target_map = {"H": 0, "D": 1, "A": 2}
y_train = train_df["FTR"].map(target_map).values
y_val   = val_df["FTR"].map(target_map).values
y_test  = test_df["FTR"].map(target_map).values

scaler_A = StandardScaler()
X_train_A = scaler_A.fit_transform(train_df[cols_A])
X_val_A   = scaler_A.transform(val_df[cols_A])
X_test_A  = scaler_A.transform(test_df[cols_A])

scaler_B = StandardScaler()
X_train_B = scaler_B.fit_transform(train_df[cols_B])
X_val_B   = scaler_B.transform(val_df[cols_B])
X_test_B  = scaler_B.transform(test_df[cols_B])


# =========================================================================
# STEP 3: DEFINE TABULAR NEURAL NETWORK & FAST TRAINING LOOP
# =========================================================================
class TabularMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout_rate, activation_name="GELU"):
        super().__init__()
        act_cls = nn.GELU if activation_name == "GELU" else nn.ReLU
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(act_cls())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 3))  # Raw logits: [Home, Draw, Away]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_and_eval_trial(X_tr_t, y_tr_t, X_va_t, y_va_t, params):
    model = TabularMLP(
        input_dim=X_tr_t.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout_rate=params["dropout"],
        activation_name=params["activation"]
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"]
    )

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    n_samples = X_tr_t.shape[0]
    batch_size = params["batch_size"]

    for epoch in range(150):
        model.train()
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            logits = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_va_t), y_va_t).item()

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 15:
                break

    model.load_state_dict(best_weights)
    return model, best_val_loss


# =========================================================================
# STEP 4: BAYESIAN HYPERPARAMETER OPTIMIZATION (OPTUNA)
# =========================================================================
def run_optuna_study(model_name, X_tr, y_tr, X_va, y_va, n_trials=50):
    print(f"\nStarting Optuna search for {model_name} ({n_trials} trials)...")
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    best_artifacts = {"loss": float("inf"), "model": None, "params": None}


    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        hidden_dims = [
            trial.suggest_categorical(f"units_l{i}", [32, 64, 128])
            for i in range(n_layers)
        ]
        params = {
            "hidden_dims": hidden_dims,
            "dropout": trial.suggest_float("dropout", 0.10, 0.50),
            "activation": trial.suggest_categorical("activation", ["ReLU", "GELU"]),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }

        model, val_loss = train_and_eval_trial(X_tr_t, y_tr_t, X_va_t, y_va_t, params)

        if val_loss < best_artifacts["loss"]:
            best_artifacts["loss"] = val_loss
            best_artifacts["model"] = model
            best_artifacts["params"] = params

        if (trial.number + 1) % 5 == 0:
            print(f"  [{model_name}] Trial {trial.number + 1}/{n_trials} | Best Val Log-Loss: {best_artifacts['loss']:.5f}")

        return val_loss

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    print(f"[{model_name}] DONE -> Best Val Log-Loss: {best_artifacts['loss']:.5f}")
    print(f"[{model_name}] Best Params: {best_artifacts['params']}")
    return best_artifacts["model"], best_artifacts["loss"]


val_mkt_probs = val_df[["Prob_H", "Prob_D", "Prob_A"]].values
val_mkt_loss = log_loss(y_val, val_mkt_probs)
print(f"\nValidation Market Baseline Log-Loss: {val_mkt_loss:.5f}")

best_model_A, val_loss_A = run_optuna_study("Model A (Fundamental 29)", X_train_A, y_train, X_val_A, y_val, n_trials=50)
best_model_B, val_loss_B = run_optuna_study("Model B (Market-Anchored 32)", X_train_B, y_train, X_val_B, y_val, n_trials=50)


# =========================================================================
# STEP 5: TEST SET BENCHMARK, FEATURE IMPORTANCE, & BETTING SIMULATION
# =========================================================================
def predict_probs(model, X_data):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_data, dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


probs_test_A = predict_probs(best_model_A, X_test_A)
probs_test_B = predict_probs(best_model_B, X_test_B)
probs_test_blend = 0.5 * probs_test_A + 0.5 * probs_test_B
probs_test_mkt = test_df[["Prob_H", "Prob_D", "Prob_A"]].values

test_loss_mkt = log_loss(y_test, probs_test_mkt)
test_loss_A = log_loss(y_test, probs_test_A)
test_loss_B = log_loss(y_test, probs_test_B)
test_loss_blend = log_loss(y_test, probs_test_blend)

print("\n" + "=" * 58)
print("TEST SET LOG-LOSS COMPARISON (Lower = Better)")
print("=" * 58)
print(f"Market Baseline (Opening):    {test_loss_mkt:.5f}")
print(f"Model A (Fundamental 29):     {test_loss_A:.5f}")
print(f"Model B (Market-Anchored 32): {test_loss_B:.5f}")
print(f"50/50 Blend (Model A + B):    {test_loss_blend:.5f}")


def compute_permutation_importance(model, X_eval, y_eval, feature_names, n_repeats=25, seed=42):
    rng = np.random.default_rng(seed)
    base_loss = log_loss(y_eval, predict_probs(model, X_eval))
    records = []

    for idx, feat in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_eval.copy()
            X_perm[:, idx] = rng.permutation(X_perm[:, idx])
            perm_loss = log_loss(y_eval, predict_probs(model, X_perm))
            deltas.append(perm_loss - base_loss)

        records.append({
            "Feature": feat,
            "Importance_Delta_LogLoss": np.mean(deltas),
            "Std": np.std(deltas)
        })

    return pd.DataFrame(records).sort_values("Importance_Delta_LogLoss", ascending=False).reset_index(drop=True)


print("\nComputing permutation feature importance...")
imp_A = compute_permutation_importance(best_model_A, X_test_A, y_test, cols_A)
imp_B = compute_permutation_importance(best_model_B, X_test_B, y_test, cols_B)

imp_A.to_csv(os.path.join(results_dir, "feature_importance_model_A.csv"), index=False)
imp_B.to_csv(os.path.join(results_dir, "feature_importance_model_B.csv"), index=False)


def backtest_bets(name, model_probs, df_eval, y_true, min_edge=0.03):
    open_odds = df_eval[["B365H", "B365D", "B365A"]].values
    close_odds = df_eval[["PSCH", "PSCD", "PSCA"]].values
    implied_probs = 1.0 / open_odds
    edges = model_probs - implied_probs

    total_bets = 0
    wins = 0
    profit = 0.0
    cum_profit = []
    clv_list = []

    for i in range(len(df_eval)):
        if np.any(np.isnan(edges[i])):
            cum_profit.append(profit)
            continue

        best_outcome = int(np.argmax(edges[i]))
        best_edge = edges[i, best_outcome]

        if best_edge > min_edge:
            taken_odds = open_odds[i, best_outcome]
            closing_price = close_odds[i, best_outcome]

            total_bets += 1
            if y_true[i] == best_outcome:
                wins += 1
                profit += (taken_odds - 1.0)
            else:
                profit -= 1.0

            if pd.notna(closing_price) and closing_price > 0:
                clv_list.append((taken_odds / closing_price) - 1.0)

        cum_profit.append(profit)

    roi = (profit / total_bets) * 100 if total_bets > 0 else 0.0
    hit_rate = (wins / total_bets) * 100 if total_bets > 0 else 0.0
    avg_clv = np.mean(clv_list) * 100 if clv_list else 0.0

    print(f"\n[{name} | Edge > {min_edge:.0%}]")
    print(f"  Bets Placed: {total_bets} / {len(df_eval)} matches | Win Rate: {hit_rate:.1f}%")
    print(f"  Net Profit:  {profit:+.2f} units | ROI (Yield): {roi:+.2f}%")
    print(f"  Avg CLV vs Pinnacle Close: {avg_clv:+.2f}%")

    return {
        "Model": name,
        "Min_Edge": f"{min_edge:.0%}",
        "Bets_Placed": total_bets,
        "Total_Matches": len(df_eval),
        "Win_Rate_Pct": round(hit_rate, 2),
        "Net_Profit_Units": round(profit, 2),
        "ROI_Yield_Pct": round(roi, 2),
        "Avg_CLV_Pct": round(avg_clv, 2),
        "cum_profit": cum_profit,
    }


print("\n" + "=" * 58)
print("TEST SET BETTING SIMULATION (Bet365 Open -> Pinnacle Close)")
print("=" * 58)

summary_rows = [
    {
        "Model": "Market Baseline (Opening)",
        "Val_LogLoss": round(val_mkt_loss, 5),
        "Test_LogLoss": round(test_loss_mkt, 5),
        "Min_Edge": "-",
        "Bets_Placed": 0,
        "Total_Matches": len(test_df),
        "Win_Rate_Pct": None,
        "Net_Profit_Units": 0.0,
        "ROI_Yield_Pct": 0.0,
        "Avg_CLV_Pct": 0.0
    }
]

curves_6pct = {}
for edge in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1]:
    for m_name, m_probs, v_loss, t_loss in [
        ("Model A (Fundamental 29)", probs_test_A, val_loss_A, test_loss_A),
        ("Model B (Market-Anchored 32)", probs_test_B, val_loss_B, test_loss_B),
        ("50/50 Blend (A + B)", probs_test_blend, None, test_loss_blend)
    ]:
        res = backtest_bets(m_name, m_probs, test_df, y_test, min_edge=edge)
        if edge == 0.06:
            curves_6pct[m_name] = res
        summary_rows.append({
            "Model": m_name,
            "Val_LogLoss": round(v_loss, 5) if v_loss is not None else None,
            "Test_LogLoss": round(t_loss, 5),
            "Min_Edge": res["Min_Edge"],
            "Bets_Placed": res["Bets_Placed"],
            "Total_Matches": res["Total_Matches"],
            "Win_Rate_Pct": res["Win_Rate_Pct"],
            "Net_Profit_Units": res["Net_Profit_Units"],
            "ROI_Yield_Pct": res["ROI_Yield_Pct"],
            "Avg_CLV_Pct": res["Avg_CLV_Pct"],
        })

summary_df = pd.DataFrame(summary_rows)

# Export match-level predictions CSV
pred_export = test_df[["Date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A", "PSCH", "PSCD", "PSCA", "Prob_H", "Prob_D", "Prob_A"]].copy()
pred_export["ModelA_H"], pred_export["ModelA_D"], pred_export["ModelA_A"] = probs_test_A[:, 0], probs_test_A[:, 1], probs_test_A[:, 2]
pred_export["ModelB_H"], pred_export["ModelB_D"], pred_export["ModelB_A"] = probs_test_B[:, 0], probs_test_B[:, 1], probs_test_B[:, 2]
pred_export["Blend_H"],  pred_export["Blend_D"],  pred_export["Blend_A"]  = probs_test_blend[:, 0], probs_test_blend[:, 1], probs_test_blend[:, 2]
pred_export.to_csv(os.path.join(results_dir, "test_predictions_and_odds.csv"), index=False)


#extra sharp chart
prefix_map = {
    "Model A (Fundamental 29)": "ModelA",
    "Model B (Market-Anchored 32)": "ModelB",
    "50/50 Blend (A + B)": "Blend",
}

max_dds, sharpes = [], []
for _, row in summary_df.iterrows():
    if row["Bets_Placed"] == 0 or row["Model"] not in prefix_map:
        max_dds.append(0.0)
        sharpes.append(0.0)
        continue

    prefix = prefix_map[row["Model"]]
    thr = float(str(row["Min_Edge"]).replace("%", "")) / 100.0

    probs = pred_export[[f"{prefix}_H", f"{prefix}_D", f"{prefix}_A"]].values
    open_odds = pred_export[["B365H", "B365D", "B365A"]].values
    outcomes = np.array(["H", "D", "A"])

    edge = probs - (1.0 / open_odds)
    best_idx = np.argmax(edge, axis=1)
    best_edge = edge[np.arange(len(pred_export)), best_idx]

    mask = best_edge > thr
    chosen_odds = open_odds[mask, best_idx[mask]]
    won = pred_export["FTR"].values[mask] == outcomes[best_idx[mask]]
    profit = np.where(won, chosen_odds - 1.0, -1.0)

    cum_curve = np.insert(np.cumsum(profit), 0, 0.0)
    running_peak = np.maximum.accumulate(cum_curve)
    max_dd = float(np.max(running_peak - cum_curve))
    sharpe = (
        float(np.sqrt(len(profit)) * (np.mean(profit) / np.std(profit, ddof=1)))
        if len(profit) > 1
        else 0.0
    )

    max_dds.append(round(max_dd, 2))
    sharpes.append(round(sharpe, 2))

summary_df["Max_Drawdown_Units"] = max_dds
summary_df["Sharpe_Ratio"] = sharpes
summary_df.to_csv(os.path.join(results_dir, "model_comparison_summary.csv"), index=False)

# Save standalone Sharpe Ratio chart into results_dir
plt.style.use("seaborn-v0_8-whitegrid")
plot_df = summary_df[summary_df["Bets_Placed"] > 0].copy()
edges = ["2%", "3%", "4%", "5%", "6%", "8%", "10%"]
x = np.arange(len(edges))
width = 0.26

models_cfg = [
    ("Model A (Fundamental 29)", "#1f77b4", -width),
    ("Model B (Market-Anchored 32)", "#ff7f0e", 0.0),
    ("50/50 Blend (A + B)", "#2ca02c", width),
]

fig, ax = plt.subplots(figsize=(12, 6), dpi=150)

for label, color, offset in models_cfg:
    sub = plot_df[plot_df["Model"] == label].set_index("Min_Edge").reindex(edges)
    vals = sub["Sharpe_Ratio"].values
    bars = ax.bar(
        x + offset, vals, width, label=label, color=color, edgecolor="black", linewidth=0.6
    )
    for bar, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        y_pos = v + 0.03 if v >= 0 else v - 0.03
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{v:.2f}",
            ha="center",
            va=va,
            fontsize=8,
            fontweight="bold",
        )

ax.axhline(0, color="black", linewidth=1)
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.75, label="Sharpe = 1.00 Benchmark")
ax.set_xticks(x)
ax.set_xticklabels([f"Edge > {e}" for e in edges], fontsize=10)
ax.set_ylabel("Risk-Adjusted Sharpe Ratio (Higher = Better)", fontsize=11)
ax.set_title(f"Out-of-Sample Sharpe Ratio by Model & Edge Threshold ({len(pred_export)} Test Matches)", fontsize=13, fontweight="bold")
ax.set_ylim(plot_df["Sharpe_Ratio"].min() - 0.25, plot_df["Sharpe_Ratio"].max() + 0.25)
ax.legend(loc="upper right", frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "5_sharpe_ratio_comparison.png"))
plt.close()

# =========================================================================
# STEP 6: GENERATE & SAVE PNG VISUALIZATIONS
# =========================================================================
plt.style.use("seaborn-v0_8-whitegrid")

# Chart 1: Test Log-Loss Comparison
fig, ax = plt.subplots(figsize=(9, 5))
labels = ["Market Baseline\n(Opening Odds)", "Model A\n(29 Fundamental)", "Model B\n(32 Market-Anchored)", "50/50 Blend\n(A + B)"]
losses = [test_loss_mkt, test_loss_A, test_loss_B, test_loss_blend]
colors = ["#6c757d", "#1f77b4", "#ff7f0e", "#2ca02c"]

bars = ax.bar(labels, losses, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
ax.set_ylim(min(losses) - 0.015, max(losses) + 0.015)
ax.set_ylabel("Multi-Class Log-Loss (Lower = Better)", fontsize=11)
ax.set_title("Out-of-Sample Test Set Log-Loss vs. Opening Market", fontsize=13, fontweight="bold")

for bar, val in zip(bars, losses):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.001, f"{val:.5f}", ha="center", va="bottom", fontweight="bold", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "1_logloss_comparison.png"), dpi=300)
plt.close()

# Chart 2: Top 15 Feature Importances (Model A vs Model B)
fig, axes = plt.subplots(1, 2, figsize=(15, 7))

top_A = imp_A.head(15).iloc[::-1]
axes[0].barh(top_A["Feature"], top_A["Importance_Delta_LogLoss"], xerr=top_A["Std"], color="#1f77b4", alpha=0.9, capsize=3)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Model A (Fundamental 29): Top 15 Features", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Log-Loss Increase When Shuffled (Higher = More Important)")

top_B = imp_B.head(15).iloc[::-1]
axes[1].barh(top_B["Feature"], top_B["Importance_Delta_LogLoss"], xerr=top_B["Std"], color="#ff7f0e", alpha=0.9, capsize=3)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Model B (Market-Anchored 32): Top 15 Features", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Log-Loss Increase When Shuffled (Higher = More Important)")

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "2_feature_importance_top15.png"), dpi=300)
plt.close()

# Chart 3: Cumulative Profit Trajectory (Edge > 6%)
fig, ax = plt.subplots(figsize=(10, 5))
for m_name, color in [
    ("Model A (Fundamental 29)", "#1f77b4"),
    ("Model B (Market-Anchored 32)", "#ff7f0e"),
    ("50/50 Blend (A + B)", "#2ca02c")
]:
    res = curves_6pct[m_name]
    ax.plot(
        res["cum_profit"],
        label=f"{m_name} (ROI: {res['ROI_Yield_Pct']:+.2f}%, CLV: {res['Avg_CLV_Pct']:+.2f}%)",
        linewidth=2,
        color=color
    )

ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Test Set Match Chronological Index", fontsize=11)
ax.set_ylabel("Cumulative Profit (Flat 1-Unit Stakes)", fontsize=11)
ax.set_title("Simulated Bankroll Trajectory on Test Set (Edge > 6%, Bet365 Opening Odds)", fontsize=13, fontweight="bold")
ax.legend(loc="best", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "3_cumulative_bankroll_6pct_edge.png"), dpi=300)
plt.close()

# Chart 4: Probability Calibration Curve (Reliability Diagram)
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

y_onehot = np.eye(3)[y_test].ravel()
for name, probs, color in [
    ("Market Opening Odds", probs_test_mkt, "#6c757d"),
    ("Model A (Fundamental)", probs_test_A, "#1f77b4"),
    ("Model B (Market-Anchored)", probs_test_B, "#ff7f0e"),
    ("50/50 Blend", probs_test_blend, "#2ca02c"),
]:
    p_flat = probs.ravel()
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(p_flat, bins) - 1
    mean_pred = [p_flat[bin_ids == b].mean() for b in range(10) if np.any(bin_ids == b)]
    frac_pos = [y_onehot[bin_ids == b].mean() for b in range(10) if np.any(bin_ids == b)]
    ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.8, label=name, color=color)

ax.set_xlabel("Predicted Outcome Probability", fontsize=11)
ax.set_ylabel("Actual Observed Win Frequency", fontsize=11)
ax.set_title("Probability Calibration Curve (Test Set)", fontsize=13, fontweight="bold")
ax.legend(loc="upper left", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "4_calibration_curve.png"), dpi=300)
plt.close()

print(f"\nAll 4 CSV tables and 4 PNG graphs saved to:\n  {results_dir}")