import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import shap
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)
from xgboost import XGBClassifier


# 1. LOAD DATA
DB_PATH = "database.sqlite"
conn = sqlite3.connect(DB_PATH)

match_df = pd.read_sql("""
    SELECT id, season, date, stage,
           home_team_api_id, away_team_api_id,
           home_team_goal, away_team_goal,
           B365H, B365D, B365A
    FROM Match
""", conn)

team_attr = pd.read_sql("""
    SELECT team_api_id, date,
           buildUpPlaySpeed, buildUpPlayPassing,
           chanceCreationPassing, chanceCreationCrossing,
           chanceCreationShooting, defencePressure,
           defenceAggression, defenceTeamWidth
    FROM Team_Attributes
""", conn)
conn.close()

print(f"Matches loaded: {len(match_df)}")
print(f"Team attribute records: {len(team_attr)}")


# 2. TARGET VARIABLE

def get_outcome(row):
    if row['home_team_goal'] > row['away_team_goal']:   return 'H'
    elif row['home_team_goal'] < row['away_team_goal']: return 'A'
    else:                                                return 'D'

match_df['outcome'] = match_df.apply(get_outcome, axis=1)
match_df['date']    = pd.to_datetime(match_df['date'])
match_df = match_df.sort_values('date').reset_index(drop=True)

print("\nOutcome distribution:")
print(match_df['outcome'].value_counts())


# 3. RECENT FORM FEATURE (last 5 games)

def get_team_form(df, team_id_col, n=5):
    results = {}
    for _, row in df.iterrows():
        mid  = row['id']
        tid  = row[team_id_col]
        past = df[df['date'] < row['date']]
        team_matches = past[
            (past['home_team_api_id'] == tid) |
            (past['away_team_api_id'] == tid)
        ].tail(n)

        pts = 0
        for _, m in team_matches.iterrows():
            if m['home_team_api_id'] == tid:
                if m['outcome'] == 'H': pts += 3
                elif m['outcome'] == 'D': pts += 1
            else:
                if m['outcome'] == 'A': pts += 3
                elif m['outcome'] == 'D': pts += 1
        results[mid] = pts
    return results


home_form = get_team_form(match_df, 'home_team_api_id', n=5)
away_form = get_team_form(match_df, 'away_team_api_id', n=5)

match_df['home_form'] = match_df['id'].map(home_form)
match_df['away_form'] = match_df['id'].map(away_form)
match_df['form_diff'] = match_df['home_form'] - match_df['away_form']


# 4. TEAM ATTRIBUTE FEATURES

team_attr['date'] = pd.to_datetime(team_attr['date'])
team_attr = team_attr.sort_values('date')

ATTR_COLS = [
    'buildUpPlaySpeed','buildUpPlayPassing','chanceCreationPassing',
    'chanceCreationCrossing','chanceCreationShooting','defencePressure',
    'defenceAggression','defenceTeamWidth'
]

def get_team_attrs(match_date, team_id, attr_df):
    past = attr_df[(attr_df['team_api_id'] == team_id) & (attr_df['date'] < match_date)]
    return past.iloc[-1] if not past.empty else None

print("Merging team attributes...")
home_attrs, away_attrs = [], []
for _, row in match_df.iterrows():
    ha = get_team_attrs(row['date'], row['home_team_api_id'], team_attr)
    aa = get_team_attrs(row['date'], row['away_team_api_id'], team_attr)
    home_attrs.append({f'home_{c}': ha[c] if ha is not None else np.nan for c in ATTR_COLS})
    away_attrs.append({f'away_{c}': aa[c] if aa is not None else np.nan for c in ATTR_COLS})

match_df = pd.concat([match_df.reset_index(drop=True),
                      pd.DataFrame(home_attrs),
                      pd.DataFrame(away_attrs)], axis=1)

for c in ATTR_COLS:
    match_df[f'diff_{c}'] = match_df[f'home_{c}'] - match_df[f'away_{c}']


# 5. BETTING ODDS → IMPLIED PROBABILITIES

match_df['bet_home_prob'] = 1 / match_df['B365H']
match_df['bet_draw_prob'] = 1 / match_df['B365D']
match_df['bet_away_prob'] = 1 / match_df['B365A']

total = match_df['bet_home_prob'] + match_df['bet_draw_prob'] + match_df['bet_away_prob']
match_df['bet_home_prob'] /= total
match_df['bet_draw_prob'] /= total
match_df['bet_away_prob'] /= total


# 6. PREPARE FEATURES & TEMPORAL SPLIT

FEATURE_COLS = [
    'home_form','away_form','form_diff',
    'home_buildUpPlaySpeed','home_buildUpPlayPassing','home_chanceCreationPassing',
    'home_chanceCreationCrossing','home_chanceCreationShooting','home_defencePressure',
    'home_defenceAggression','home_defenceTeamWidth',
    'away_buildUpPlaySpeed','away_buildUpPlayPassing','away_chanceCreationPassing',
    'away_chanceCreationCrossing','away_chanceCreationShooting','away_defencePressure',
    'away_defenceAggression','away_defenceTeamWidth',
    'diff_buildUpPlaySpeed','diff_buildUpPlayPassing','diff_chanceCreationPassing',
    'diff_chanceCreationShooting','diff_defencePressure','diff_defenceAggression',
    'bet_home_prob','bet_draw_prob','bet_away_prob'
]

df = match_df[FEATURE_COLS + ['outcome','season']].dropna()
print(f"\nUsable rows after dropping NaN: {len(df)}")

le = LabelEncoder()
df = df.copy()
df['label'] = le.fit_transform(df['outcome'])
print("Classes:", le.classes_)  # A=0, D=1, H=2

TRAIN_SEASONS = ['2008/2009','2009/2010','2010/2011','2011/2012','2012/2013','2013/2014']
TEST_SEASONS  = ['2014/2015','2015/2016']

train = df[match_df.loc[df.index,'season'].isin(TRAIN_SEASONS)]
test  = df[match_df.loc[df.index,'season'].isin(TEST_SEASONS)]

X_train, y_train = train[FEATURE_COLS], train['label']
X_test,  y_test  = test[FEATURE_COLS],  test['label']

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# 7. TRAIN MODELS

results = {}

baseline_pred = np.full(len(y_test), le.transform(['H'])[0])
results['Baseline (Always Home)'] = {
    'acc': accuracy_score(y_test, baseline_pred),
    'f1':  f1_score(y_test, baseline_pred, average='macro', zero_division=0)
}

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
results['Logistic Regression'] = {
    'acc': accuracy_score(y_test, lr_pred),
    'f1':  f1_score(y_test, lr_pred, average='macro')
}

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results['Random Forest'] = {
    'acc': accuracy_score(y_test, rf_pred),
    'f1':  f1_score(y_test, rf_pred, average='macro')
}

# XGBoost
xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                     random_state=42, eval_metric='mlogloss', verbosity=0)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
results['XGBoost'] = {
    'acc': accuracy_score(y_test, xgb_pred),
    'f1':  f1_score(y_test, xgb_pred, average='macro')
}

# 8. PRINT RESULTS

print("MODEL RESULTS")

for model, metrics in results.items():
    print(f"{model:30s}  Acc: {metrics['acc']:.4f}  Macro-F1: {metrics['f1']:.4f}")

print("\nBest Model (Random Forest) — Detailed Report:")
print(classification_report(y_test, rf_pred, target_names=le.classes_))


# 9. VISUALIZATIONS

FEAT_LABELS = {
    'home_form':'Home Form (pts)','away_form':'Away Form (pts)','form_diff':'Form Difference',
    'home_buildUpPlaySpeed':'Home Build-Up Speed','home_buildUpPlayPassing':'Home Build-Up Passing',
    'home_chanceCreationPassing':'Home Chance Pass','home_chanceCreationCrossing':'Home Crossing',
    'home_chanceCreationShooting':'Home Shooting','home_defencePressure':'Home Def. Pressure',
    'home_defenceAggression':'Home Aggression','home_defenceTeamWidth':'Home Team Width',
    'away_buildUpPlaySpeed':'Away Build-Up Speed','away_buildUpPlayPassing':'Away Build-Up Passing',
    'away_chanceCreationPassing':'Away Chance Pass','away_chanceCreationCrossing':'Away Crossing',
    'away_chanceCreationShooting':'Away Shooting','away_defencePressure':'Away Def. Pressure',
    'away_defenceAggression':'Away Aggression','away_defenceTeamWidth':'Away Team Width',
    'diff_buildUpPlaySpeed':'Δ Build-Up Speed','diff_buildUpPlayPassing':'Δ Build-Up Passing',
    'diff_chanceCreationPassing':'Δ Chance Pass','diff_chanceCreationShooting':'Δ Shooting',
    'diff_defencePressure':'Δ Def. Pressure','diff_defenceAggression':'Δ Aggression',
    'bet_home_prob':'Bet: Home Win Prob','bet_draw_prob':'Bet: Draw Prob','bet_away_prob':'Bet: Away Win Prob'
}

COLORS = ['#2196F3','#4CAF50','#FF9800','#9C27B0']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})

# Fig 1 – Model Comparison
fig1, axes = plt.subplots(1, 2, figsize=(12, 5))
fig1.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold')
models = list(results.keys())
x = np.arange(len(models))

for ax, key, title in [(axes[0],'acc','Accuracy'), (axes[1],'f1','Macro F1')]:
    vals = [results[m][key] for m in models]
    bars = ax.bar(x, vals, width=0.55, color=COLORS, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' (','\n(') for m in models], fontsize=9)
    ax.set_ylim(0, max(vals)*1.25)
    ax.set_title(title, fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.axhline(vals[0], color='red', linestyle='--', linewidth=1, alpha=0.5, label='Baseline')
    ax.legend(fontsize=8)

plt.tight_layout()
fig1.savefig('fig1_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 2 – Confusion Matrices
fig2, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig2.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
for ax, pred, title in [(axes[0], rf_pred,'Random Forest'), (axes[1], xgb_pred,'XGBoost')]:
    cm   = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(title, fontweight='bold')
plt.tight_layout()
fig2.savefig('fig2_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 3 – Feature Importance
feat_imp = pd.Series(rf.feature_importances_,
                     index=[FEAT_LABELS.get(f, f) for f in FEATURE_COLS]).sort_values(ascending=True)
top15    = feat_imp.tail(15)
colors   = ['#1565C0' if 'Bet' in i else '#2196F3' for i in top15.index]

fig3, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(top15.index, top15.values, color=colors, edgecolor='white')
ax.set_title('Top 15 Feature Importances (Random Forest)', fontweight='bold', fontsize=13)
ax.set_xlabel('Feature Importance', fontweight='bold')
ax.spines[['top','right']].set_visible(False)
for bar, v in zip(bars, top15.values):
    ax.text(v+0.001, bar.get_y()+bar.get_height()/2, f'{v:.3f}', va='center', fontsize=8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#1565C0', label='Betting Odds'),
                   Patch(color='#2196F3', label='Team/Form Stats')], loc='lower right')
plt.tight_layout()
fig3.savefig('fig3_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 4 – SHAP
X_sample   = X_test.sample(500, random_state=42)
explainer  = shap.TreeExplainer(xgb)
shap_vals  = explainer.shap_values(X_sample)
shap_h     = shap_vals[2] if isinstance(shap_vals, list) else shap_vals
X_renamed  = X_sample.rename(columns=FEAT_LABELS)

fig4, ax = plt.subplots(figsize=(9, 6))
shap.summary_plot(shap_h, X_renamed, plot_type='dot', show=False, max_display=15, plot_size=None)
plt.title('SHAP Feature Impact on "Home Win" (XGBoost)', fontweight='bold')
plt.tight_layout()
fig4.savefig('fig4_shap.png', dpi=150, bbox_inches='tight')
plt.close()

# Fig 5 – EDA
fig5, axes = plt.subplots(1, 2, figsize=(12, 5))
fig5.suptitle('Exploratory Data Analysis', fontweight='bold', fontsize=14)

vc = match_df['outcome'].value_counts()
axes[0].bar(['Home Win','Draw','Away Win'], [vc['H'], vc['D'], vc['A']],
            color=['#2196F3','#9E9E9E','#F44336'], edgecolor='white')
axes[0].set_title('Match Outcome Distribution', fontweight='bold')
axes[0].set_ylabel('Count', fontweight='bold')
axes[0].spines[['top','right']].set_visible(False)
for i, v in enumerate([vc['H'], vc['D'], vc['A']]):
    axes[0].text(i, v+80, f'{v}\n({v/len(match_df)*100:.1f}%)', ha='center', fontsize=10)

plot_df = match_df.dropna(subset=['home_form','outcome']).copy()
plot_df['Outcome'] = plot_df['outcome'].map({'H':'Home Win','D':'Draw','A':'Away Win'})
sns.boxplot(data=plot_df, x='Outcome', y='form_diff', ax=axes[1],
            palette={'Home Win':'#2196F3','Draw':'#9E9E9E','Away Win':'#F44336'},
            order=['Home Win','Draw','Away Win'])
axes[1].set_title('Form Difference by Outcome\n(Home Form − Away Form)', fontweight='bold')
axes[1].set_ylabel('Form Difference (pts)', fontweight='bold')
axes[1].axhline(0, color='black', linestyle='--', alpha=0.4)
axes[1].spines[['top','right']].set_visible(False)
plt.tight_layout()
fig5.savefig('fig5_eda.png', dpi=150, bbox_inches='tight')
plt.close()

