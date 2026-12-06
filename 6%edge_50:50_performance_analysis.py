# ==============================================================================
# EXPORT EXACT TRADE LOG & PERFORMANCE TEARSHEET FOR 50/50 BLEND (EDGE > 6%)
# ==============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

out_dir = "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Results"
preds_path = os.path.join(out_dir, "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Results/test_predictions_and_odds.csv")
if not os.path.exists(preds_path):
    preds_path = "test_predictions_and_odds.csv"

tp = pd.read_csv(preds_path)

outcomes = np.array(["H", "D", "A"])
blend_probs = tp[["Blend_H", "Blend_D", "Blend_A"]].values
modelA_probs = tp[["ModelA_H", "ModelA_D", "ModelA_A"]].values
modelB_probs = tp[["ModelB_H", "ModelB_D", "ModelB_A"]].values
open_odds = tp[["B365H", "B365D", "B365A"]].values
has_close = all(c in tp.columns for c in ["PSCH", "PSCD", "PSCA"])
if has_close:
    close_odds = tp[["PSCH", "PSCD", "PSCA"]].values

implied_open = 1.0 / open_odds
edges = blend_probs - implied_open
best_idx = np.argmax(edges, axis=1)
best_edge = edges[np.arange(len(tp)), best_idx]

mask = best_edge > 0.06
row_idx = np.where(mask)[0]
col_idx = best_idx[mask]

trades = pd.DataFrame({
    "Bet_Number": np.arange(1, len(row_idx) + 1),
    "Date": tp.loc[row_idx, "Date"].values,
    "HomeTeam": tp.loc[row_idx, "HomeTeam"].values,
    "AwayTeam": tp.loc[row_idx, "AwayTeam"].values,
    "FTR": tp.loc[row_idx, "FTR"].values,
    "Pick": outcomes[col_idx],
    "ModelA_Prob": np.round(modelA_probs[row_idx, col_idx], 4),
    "ModelB_Prob": np.round(modelB_probs[row_idx, col_idx], 4),
    "Blend_Prob": np.round(blend_probs[row_idx, col_idx], 4),
    "Implied_Open_Prob": np.round(implied_open[row_idx, col_idx], 4),
    "Edge_Pct": np.round(edges[row_idx, col_idx] * 100.0, 2),
    "Open_Odds": np.round(open_odds[row_idx, col_idx], 2),
})

if has_close:
    trades["Close_Odds"] = np.round(close_odds[row_idx, col_idx], 2)
    trades["CLV_Pct"] = np.round(((trades["Open_Odds"] / trades["Close_Odds"]) - 1.0) * 100.0, 2)

trades["Won"] = (trades["FTR"] == trades["Pick"]).astype(int)
trades["Profit_Units"] = np.round(np.where(trades["Won"] == 1, trades["Open_Odds"] - 1.0, -1.0), 2)
trades["Cumulative_Profit_Units"] = np.round(trades["Profit_Units"].cumsum(), 2)
trades["Cumulative_ROI_Pct"] = np.round((trades["Cumulative_Profit_Units"] / trades["Bet_Number"]) * 100.0, 2)
trades["Running_Peak_Units"] = np.round(np.maximum(0.0, trades["Cumulative_Profit_Units"].cummax()), 2)
trades["Drawdown_Units"] = np.round(trades["Cumulative_Profit_Units"] - trades["Running_Peak_Units"], 2)

csv_out = os.path.join(out_dir, "blend_6pct_edge_trades.csv")
trades.to_csv(csv_out, index=False)

# --- Summary KPIs ---
n_bets = len(trades)
n_wins = int(trades["Won"].sum())
n_losses = n_bets - n_wins
win_rate = (n_wins / n_bets) * 100.0
net_profit = float(trades["Profit_Units"].sum())
roi_pct = (net_profit / n_bets) * 100.0
max_dd = float(trades["Drawdown_Units"].min())
sharpe = float(np.sqrt(n_bets) * (trades["Profit_Units"].mean() / trades["Profit_Units"].std(ddof=1)))

# --- 4-Panel Performance Tearsheet PNG ---
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)
fig.patch.set_facecolor("white")

fig.suptitle(
    f"50/50 Blend (Edge > 6%) — Complete Trade Log & Performance Tearsheet (N = {n_bets} Bets)",
    fontsize=16, fontweight="bold", y=0.97
)
fig.text(
    0.5, 0.935,
    f"Net Profit: {net_profit:+.2f}u   |   ROI Yield: {roi_pct:+.2f}%   |   "
    f"Win Rate: {win_rate:.2f}% ({n_wins}W - {n_losses}L)   |   "
    f"Max Drawdown: {max_dd:.2f}u   |   Sharpe Ratio: {sharpe:.2f}",
    ha="center", va="center", fontsize=11.5, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f4f8", edgecolor="#b0c4de", lw=1.2)
)

# Panel A: Cumulative Bankroll & Drawdown Curve
ax1 = axes[0, 0]
x_seq = np.insert(trades["Bet_Number"].values, 0, 0)
y_cum = np.insert(trades["Cumulative_Profit_Units"].values, 0, 0.0)
y_peak = np.insert(trades["Running_Peak_Units"].values, 0, 0.0)

ax1.plot(x_seq, y_cum, color="#2ca02c", linewidth=2.3, label="Cumulative Profit (Units)")
ax1.plot(x_seq, y_peak, color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.8, label="Running Peak")
ax1.fill_between(x_seq, y_cum, y_peak, color="#d62728", alpha=0.15, label="Drawdown from Peak")
ax1.axhline(0, color="black", linestyle="--", linewidth=1.0)

dd_idx = int(np.argmin(y_cum - y_peak))
ax1.scatter([x_seq[dd_idx]], [y_cum[dd_idx]], color="#d62728", zorder=5, s=45)
ax1.annotate(
    f"Max DD: {max_dd:.2f}u\n(Bet #{x_seq[dd_idx]})",
    xy=(x_seq[dd_idx], y_cum[dd_idx]),
    xytext=(x_seq[dd_idx] + 10, y_cum[dd_idx] - 2.5),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    fontsize=9.5, fontweight="bold", color="#b22222"
)
ax1.annotate(
    f"Final: {net_profit:+.2f}u",
    xy=(x_seq[-1], y_cum[-1]),
    xytext=(x_seq[-1] - 32, y_cum[-1] + 2.5),
    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
    fontsize=9.5, fontweight="bold", color="#1b6b1b"
)
ax1.set_title("A. Cumulative Bankroll & Drawdown Trajectory", fontsize=12.5, fontweight="bold", pad=10)
ax1.set_xlabel(f"Chronological Bet Number (1 to {n_bets})", fontsize=10.5)
ax1.set_ylabel("Cumulative Profit (Flat 1-Unit Stakes)", fontsize=10.5)
ax1.set_ylim(min(y_cum) - 5, max(y_cum) + 6)
ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.5)

# Panel B: Individual Trade P&L Sequence
ax2 = axes[0, 1]
bar_colors = ["#2ca02c" if w == 1 else "#d62728" for w in trades["Won"]]
ax2.bar(trades["Bet_Number"], trades["Profit_Units"], color=bar_colors, width=0.82, alpha=0.88)
ax2.axhline(0, color="black", linewidth=1.0)

best_trade = trades.loc[trades["Profit_Units"].idxmax()]
ax2.annotate(
    f"Best Win: +{best_trade['Profit_Units']:.2f}u (@{best_trade['Open_Odds']:.2f})\n"
    f"{best_trade['HomeTeam']} vs {best_trade['AwayTeam']} ({best_trade['Pick']})",
    xy=(best_trade["Bet_Number"], best_trade["Profit_Units"]),
    xytext=(max(5, best_trade["Bet_Number"] - 55), best_trade["Profit_Units"] - 0.8),
    arrowprops=dict(arrowstyle="->", color="#1b6b1b", lw=1.2),
    fontsize=9, fontweight="bold", color="#1b6b1b"
)
ax2.set_title("B. Individual Trade Profit / Loss Sequence", fontsize=12.5, fontweight="bold", pad=10)
ax2.set_xlabel(f"Chronological Bet Number (1 to {n_bets})", fontsize=10.5)
ax2.set_ylabel("Single-Bet Return (Units)", fontsize=10.5)
ax2.set_ylim(-2.0, trades["Profit_Units"].max() + 1.3)

# Panel C: Net Profit & ROI by Outcome Pick (H, D, A)
ax3 = axes[1, 0]
pick_order = ["H", "D", "A"]
pick_names = ["Home (H)", "Draw (D)", "Away (A)"]
pick_profits, pick_labels = [], []
for p in pick_order:
    sub_p = trades[trades["Pick"] == p]
    prof = sub_p["Profit_Units"].sum()
    roi = (prof / len(sub_p)) * 100.0 if len(sub_p) > 0 else 0.0
    wr = sub_p["Won"].mean() * 100.0 if len(sub_p) > 0 else 0.0
    pick_profits.append(prof)
    pick_labels.append(f"{prof:+.2f}u\n({roi:+.1f}% ROI | {wr:.1f}% WR | N={len(sub_p)})")

c_pick = ["#2ca02c" if v >= 0 else "#d62728" for v in pick_profits]
bars3 = ax3.bar(pick_names, pick_profits, color=c_pick, edgecolor="black", linewidth=0.9, width=0.52)
ax3.axhline(0, color="black", linewidth=1.0)
for bar, lbl, val in zip(bars3, pick_labels, pick_profits):
    y_pos = val + 0.8 if val >= 0 else val - 3.6
    ax3.text(bar.get_x() + bar.get_width() / 2, y_pos, lbl, ha="center",
             va="bottom" if val >= 0 else "top", fontsize=9.2, fontweight="bold", color="#222222")
ax3.set_title("C. Performance Breakdown by Pick Outcome", fontsize=12.5, fontweight="bold", pad=10)
ax3.set_ylabel("Net Profit (Units)", fontsize=10.5)
ax3.set_ylim(min(pick_profits) - 7.5, max(pick_profits) + 6.5)

# Panel D: Net Profit & ROI by Opening Odds Tier
ax4 = axes[1, 1]
bins = [1.0, 2.0, 3.0, 4.5, 50.0]
tier_names = ["Favorites\n(<2.00)", "Mid-Range\n(2.00–2.99)", "Underdogs\n(3.00–4.49)", "Longshots\n(>=4.50)"]
tier_col = pd.cut(trades["Open_Odds"], bins=bins, labels=tier_names, right=False)
tier_profits, tier_labels = [], []
for t in tier_names:
    sub_t = trades[tier_col == t]
    prof = sub_t["Profit_Units"].sum()
    roi = (prof / len(sub_t)) * 100.0 if len(sub_t) > 0 else 0.0
    wr = sub_t["Won"].mean() * 100.0 if len(sub_t) > 0 else 0.0
    tier_profits.append(prof)
    tier_labels.append(f"{prof:+.2f}u\n({roi:+.1f}% ROI | {wr:.1f}% WR | N={len(sub_t)})")

c_tier = ["#2ca02c" if v >= 0 else "#d62728" for v in tier_profits]
bars4 = ax4.bar(tier_names, tier_profits, color=c_tier, edgecolor="black", linewidth=0.9, width=0.55)
ax4.axhline(0, color="black", linewidth=1.0)
for bar, lbl, val in zip(bars4, tier_labels, tier_profits):
    y_pos = val + 0.8 if val >= 0 else val - 3.6
    ax4.text(bar.get_x() + bar.get_width() / 2, y_pos, lbl, ha="center",
             va="bottom" if val >= 0 else "top", fontsize=8.8, fontweight="bold", color="#222222")
ax4.set_title("D. Performance Breakdown by Opening Odds Tier", fontsize=12.5, fontweight="bold", pad=10)
ax4.set_ylabel("Net Profit (Units)", fontsize=10.5)
ax4.set_ylim(min(tier_profits) - 7.5, max(tier_profits) + 6.5)

plt.tight_layout(rect=[0, 0, 1, 0.91])
png_out = os.path.join(out_dir, "6_blend_6pct_trades_performance.png")
plt.savefig(png_out, dpi=300)
plt.close()
print(f"Saved {csv_out} ({len(trades)} trades) and {png_out}")