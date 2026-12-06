import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

gt_file = 'Dataset Annotated by the First Author.csv'
if not os.path.exists(gt_file):
    gt_file = os.path.join('..', gt_file)

gt_df = pd.read_csv(gt_file)
gt_map = gt_df.set_index('hw')['decision'].str.strip().str.capitalize()


def get_path(fname):
    p = os.path.join('experiments', fname)
    return p if os.path.exists(p) else os.path.join('..', p)


plt.style.use('seaborn-v0_8-whitegrid')

# -------------------------------------------------------------
# Figure 2: Confusion Matrices (Final Post-HITL Labels, tau=0.90)
# -------------------------------------------------------------
df_l90 = pd.read_csv(get_path('Experiment_results_0.90 - Sheet1.csv'))
df_g90 = pd.read_csv(get_path('Experiment_results_0.90_gpt5.5mini - Sheet1.csv'))

for df, out_name in [(df_l90, 'confusion_matrix_llama.pdf'), (df_g90, 'confusion_matrix_gpt.pdf')]:
    y_true = df['hw'].map(gt_map)
    y_pred = df['predicted_decision'].str.strip().str.capitalize()
    cm = confusion_matrix(y_true, y_pred, labels=['Include', 'Exclude'])

    plt.figure(figsize=(4, 3.2), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Include', 'Exclude'],
        yticklabels=['Include', 'Exclude'],
    )
    plt.ylabel('Ground Truth')
    plt.xlabel('Final Label (Post-HITL)')
    plt.tight_layout()
    plt.savefig(out_name)
    plt.close()
print("Saved Figure 2 confusion matrices.")

# -------------------------------------------------------------
# Figure 3: Offline Deferral Rate & Selective Accuracy vs. Random Referral
# -------------------------------------------------------------
df_l60 = pd.read_csv(get_path('Experiment_results_0.60 - Sheet1.csv'))
df_g60 = pd.read_csv(get_path('Experiment_results_0.60_gpt5.5mini - Sheet1.csv'))

df_l60['truth'] = df_l60['hw'].map(gt_map)
df_l60['pred'] = df_l60['predicted_decision'].str.strip().str.capitalize()
df_g60['truth'] = df_g60['hw'].map(gt_map)
df_g60['pred'] = df_g60['ai_proposed_decision'].str.strip().str.capitalize()

thresholds = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def get_curves(df):
    def_rates, sel_accs = [], []
    for tau in thresholds:
        deferred = df[df['predicted_confidence'].isna() | (df['predicted_confidence'] < tau)]
        auto = df[df['predicted_confidence'].notna() & (df['predicted_confidence'] >= tau)]
        def_rates.append(len(deferred) / len(df))
        sel_accs.append((auto['truth'] == auto['pred']).mean() if len(auto) > 0 else np.nan)
    return def_rates, sel_accs


l_def, l_sel = get_curves(df_l60)
g_def, g_sel = get_curves(df_g60)

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#444444', 'axes.linewidth': 0.8})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)

ax1.plot(thresholds, g_def, marker='s', linewidth=1.8, color='#0F4C81', label='GPT-5-mini')
ax1.plot(thresholds, l_def, marker='o', linewidth=1.8, color='#D9531E', label='Llama-3.1-8B-Instant')
ax1.set_title('(a) Offline Deferral Rate vs. Threshold', fontsize=10.5, fontweight='bold')
ax1.set_xlabel(r'Confidence Threshold ($\tau$)')
ax1.set_ylabel('Deferral Rate')
ax1.set_xticks(thresholds)
ax1.set_ylim(-0.03, 1.03)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', frameon=True)

ax2.plot(thresholds, g_sel, marker='s', linewidth=1.8, color='#0F4C81', label='GPT-5-mini (Confidence-gated)')
ax2.axhline(0.91, linestyle='--', linewidth=1.2, color='#0F4C81', alpha=0.65, label='GPT-5-mini (Random referral, 0.91)')
ax2.plot(thresholds, l_sel, marker='o', linewidth=1.8, color='#D9531E', label='Llama-3.1-8B (Confidence-gated)')
ax2.axhline(0.72, linestyle='--', linewidth=1.2, color='#D9531E', alpha=0.65, label='Llama-3.1-8B (Random referral, 0.72)')
ax2.set_title('(b) Selective Accuracy vs. Matched Random Referral', fontsize=10.5, fontweight='bold')
ax2.set_xlabel(r'Confidence Threshold ($\tau$)')
ax2.set_ylabel('Selective Accuracy (Auto-Accepted)')
ax2.set_xticks(thresholds)
ax2.set_ylim(0.65, 1.03)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='center left', bbox_to_anchor=(0.02, 0.44), fontsize=8.0, frameon=True, framealpha=0.95)

plt.tight_layout()
plt.savefig('figure3_threshold_tradeoff.pdf')
plt.close()
print("Saved Figure 3.")

# -------------------------------------------------------------
# Figure 4: Empirically Tested Configurations with 95% Bootstrap CIs
# -------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, n_resamples=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = [np.mean(y_true[idx] == y_pred[idx]) for idx in (rng.choice(n, size=n, replace=True) for _ in range(n_resamples))]
    return float(np.mean(y_true == y_pred)), float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


y_true_arr = df_l60['hw'].map(gt_map).values
l_raw = df_l60['predicted_decision'].str.strip().str.capitalize().values
l_hitl = df_l90['predicted_decision'].str.strip().str.capitalize().values
g_raw = df_g60['ai_proposed_decision'].str.strip().str.capitalize().values
g_hitl = df_g90['predicted_decision'].str.strip().str.capitalize().values

l_s = bootstrap_ci(y_true_arr, l_raw)
l_h = bootstrap_ci(y_true_arr, l_hitl)
g_s = bootstrap_ci(y_true_arr, g_raw)
g_h = bootstrap_ci(y_true_arr, g_hitl)

configs = [
    'Standalone LLM\n(Canonical Run)',
    r'Live HITL Workflow ($\tau=0.90$)' + '\n(Feasibility Demonstration)',
]
x = np.arange(len(configs))
width = 0.34

l_vals = [l_s[0], l_h[0]]
l_err = [[l_s[0] - l_s[1], l_h[0] - l_h[1]], [l_s[2] - l_s[0], l_h[2] - l_h[0]]]
g_vals = [g_s[0], g_h[0]]
g_err = [[g_s[0] - g_s[1], g_h[0] - g_h[1]], [g_s[2] - g_s[0], g_h[2] - g_h[0]]]

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
rects1 = ax.bar(x - width / 2, l_vals, width, yerr=l_err, capsize=4, label='Llama-3.1-8B-Instant', color='#D9531E', error_kw={'ecolor': '#333333', 'lw': 1.1})
rects2 = ax.bar(x + width / 2, g_vals, width, yerr=g_err, capsize=4, label='GPT-5-mini', color='#0F4C81', error_kw={'ecolor': '#333333', 'lw': 1.1})

for rects, err_hi in [(rects1, l_err[1]), (rects2, g_err[1])]:
    for rect, ehi in zip(rects, err_hi):
        h = rect.get_height()
        ax.annotate(
            f'{h:.2f}',
            xy=(rect.get_x() + rect.get_width() / 2, h + ehi),
            xytext=(0, 4),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )

ax.set_title('Empirically Tested Configurations (95% Bootstrap CIs)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('Screening Accuracy')
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=9.2)
ax.set_ylim(0.55, 1.06)
ax.grid(True, axis='y', linestyle=':', alpha=0.6)
ax.legend(loc='lower right', frameon=True)

plt.tight_layout()
plt.savefig('figure4_tested_configurations.pdf')
plt.close()
print("Saved Figure 4 (figure4_tested_configurations.pdf).")