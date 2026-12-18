import time, json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, ParameterGrid
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier
from rain_prep import GroupMedianImputer, WeatherFeatures, add_weather_features, WEATHER_FEATURES

t00 = time.time()
df = pd.read_csv('weatherAUS.csv')
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
for c in df.columns:
    if df[c].dtype == object and c != 'Date':
        df[c] = df[c].astype('category')
m = df['Date'].dt.month
df['Season'] = pd.Series(np.select([m.isin([12,1,2]), m.isin([3,4,5]), m.isin([6,7,8]), m.isin([9,10,11])],
                         ['Summer','Autumn','Winter','Spring'], default='Unknown'), index=df.index).astype('category')
df = df.drop(columns=['Evaporation']).dropna(subset=['RainTomorrow']).copy()
TOL = 1.0
ada3 = df[['MinTemp','MaxTemp','Temp3pm']].notna().all(axis=1)
bad3 = ada3 & ~df['Temp3pm'].between(df['MinTemp']-TOL, df['MaxTemp']+TOL).fillna(False)
ada9 = df[['MinTemp','MaxTemp','Temp9am']].notna().all(axis=1)
bad9 = ada9 & ~df['Temp9am'].between(df['MinTemp']-TOL, df['MaxTemp']+TOL).fillna(False)
terg = df[['WindGustSpeed','WindSpeed9am','WindSpeed3pm']].notna().all(axis=1)
badg = terg & ~(df['WindGustSpeed'] >= df[['WindSpeed9am','WindSpeed3pm']].max(axis=1)).fillna(False)
terw = df['WindSpeed9am'].notna()
badw = terw & ~(df['WindSpeed9am'] <= 100).fillna(False)
df.loc[bad3,'Temp3pm'] = np.nan; df.loc[bad9,'Temp9am'] = np.nan
df.loc[badg,'WindGustSpeed'] = np.nan; df.loc[badw,'WindSpeed9am'] = np.nan
NUM_COLS = df.select_dtypes(include=[np.number]).columns.tolist()
CAT_CAND = ['Location','WindGustDir','WindDir9am','WindDir3pm','RainToday','Season','Month']
df_prep = df.copy()
df_prep['Month'] = df_prep['Date'].dt.month
df_prep['y'] = (df_prep['RainTomorrow']=='Yes').astype(int)
df_prep = df_prep.sort_values('Date').reset_index(drop=True)
idx = int(len(df_prep)*0.8)
train, test = df_prep.iloc[:idx], df_prep.iloc[idx:]
RAW = NUM_COLS + CAT_CAND
y_train = train['y'].to_numpy(); y_test = test['y'].to_numpy()
print(f'train {len(train):,} | test {len(test):,} | RAW {len(RAW)} kolom', flush=True)

gi = GroupMedianImputer(group_cols=['Location','Season'])
Xtr_imp = gi.fit_transform(train[RAW]); Xte_imp = gi.transform(test[RAW])
Xtr_fe = add_weather_features(Xtr_imp); Xte_fe = add_weather_features(Xte_imp)
NUM_CAND = NUM_COLS + WEATHER_FEATURES
r_pb = Xtr_fe[NUM_CAND].corrwith(pd.Series(y_train, index=Xtr_fe.index))
def cramers_v(a,b):
    t = pd.crosstab(a,b); chi2 = chi2_contingency(t)[0]; n = t.to_numpy().sum()
    return float(np.sqrt(chi2/(n*(min(t.shape)-1))))
cv_cat = pd.Series({c: cramers_v(Xtr_fe[c].astype(str), y_train) for c in CAT_CAND})
num_t1 = [c for c in NUM_CAND if abs(r_pb[c]) >= 0.10]
cat_t1 = [c for c in CAT_CAND if cv_cat[c] >= 0.10]
corr_abs = Xtr_fe[num_t1].corr().abs(); dropped = set()
for i,a in enumerate(num_t1):
    for b in num_t1[i+1:]:
        if corr_abs.loc[a,b] > 0.85:
            dropped.add(a if abs(r_pb[a]) < abs(r_pb[b]) else b)
num_t1 = [c for c in num_t1 if c not in dropped]
ohe_sel = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
Xc = ohe_sel.fit_transform(Xtr_fe[cat_t1].astype(str))
Xrf = np.hstack([Xtr_fe[num_t1].to_numpy(), Xc])
rf_sel = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(Xrf, y_train)
imp_k = pd.Series(rf_sel.feature_importances_, index=num_t1+list(ohe_sel.get_feature_names_out(cat_t1)))
imp_f = {c: imp_k[c] for c in num_t1}
for c in cat_t1:
    imp_f[c] = imp_k[[k for k in imp_k.index if k.startswith(c+'_')]].sum()
imp_f = pd.Series(imp_f).sort_values(ascending=False)
thr = 0.5*imp_f.mean(); lolos = set(imp_f[imp_f>=thr].index)
NUM_SEL = [c for c in num_t1 if c in lolos]; CAT_SEL = [c for c in cat_t1 if c in lolos]
print(f'FS: {len(NUM_SEL)} num + {len(CAT_SEL)} cat = {len(NUM_SEL)+len(CAT_SEL)} fitur | cat_t1={cat_t1}', flush=True)

def k95(Z):
    p = PCA().fit(Z)
    return int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), 0.95)+1), p
Z11 = StandardScaler().fit_transform(Xtr_fe[NUM_SEL])
k11, pca11 = k95(Z11)
Z20 = StandardScaler().fit_transform(Xtr_fe[NUM_CAND])
k20, pca20 = k95(Z20)
print(f'PCA 95% varians: k11={k11} (dari {len(NUM_SEL)}) | k20={k20} (dari {len(NUM_CAND)})', flush=True)

def make_pipe(num_list, cat_list, k=None):
    steps = [('impute', GroupMedianImputer(group_cols=['Location','Season'])),
             ('fe', WeatherFeatures()),
             ('prep', ColumnTransformer([('num', StandardScaler(), num_list), ('cat','passthrough',cat_list)]))]
    if k:
        steps.append(('pca', ColumnTransformer([('pca', PCA(n_components=k), list(range(len(num_list))))], remainder='passthrough')))
        ic = list(range(k, k+len(cat_list)))
    else:
        ic = list(range(len(num_list), len(num_list)+len(cat_list)))
    steps += [('smote', SMOTENC(categorical_features=ic, random_state=42)),
              ('ohe', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ic)], remainder='passthrough'))]
    return steps

models = {
 'LogisticRegression': LogisticRegression(max_iter=2000, random_state=42),
 'KNN': KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
 'DecisionTree': DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=42),
 'RandomForest': RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
 'XGBoost': XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1, eval_metric='logloss'),
}
def ev(y, prob, t=0.5):
    pred = (prob>=t).astype(int)
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,prob), pr_auc=average_precision_score(y,prob))
variants = {'A_current_FS13': (NUM_SEL, CAT_SEL, None),
            'B_FS13_plus_PCA': (NUM_SEL, CAT_SEL, k11),
            'C_PCA_replaces_numFS': (NUM_CAND, cat_t1, k20)}
rows = []; pipes = {}
for vn,(nl,cl,k) in variants.items():
    for mn, mdl in models.items():
        t0 = time.time()
        pipe = Pipeline(make_pipe(nl,cl,k)+[('model', clone(mdl))]).fit(train[RAW], y_train)
        prob = pipe.predict_proba(test[RAW])[:,1]
        rows.append(dict(variant=vn, model=mn, **ev(y_test,prob), seconds=round(time.time()-t0,1)))
        pipes[(vn,mn)] = pipe
        print(f'{vn:24s} {mn:20s} acc={rows[-1]["accuracy"]:.4f} f1={rows[-1]["f1"]:.4f} pr={rows[-1]["pr_auc"]:.4f} ({rows[-1]["seconds"]}s)', flush=True)
res = pd.DataFrame(rows)
res.to_csv('pca_experiment_results.csv', index=False)
print('\n=== RINGKASAN BENCHMARK (test @0.5) ===', flush=True)
print(res.pivot_table(index='model', columns='variant', values='accuracy').round(4).to_string(), flush=True)

best_pca = res[res.variant!='A_current_FS13'].sort_values('accuracy', ascending=False).iloc[0]
vn, mn = best_pca['variant'], best_pca['model']
print(f'\nTuning pemenang PCA: {vn} / {mn}', flush=True)
spaces = {
 'LogisticRegression': {'model__C':[0.01,0.1,1.0,10.0,100.0]},
 'KNN': {'model__n_neighbors':[5,15,25,35,51],'model__weights':['uniform','distance']},
 'DecisionTree': {'model__max_depth':[6,8,10,14,None],'model__min_samples_leaf':[5,20,50,100],'model__criterion':['gini','entropy']},
 'RandomForest': {'model__n_estimators':[200,300],'model__max_depth':[12,18,None],'model__min_samples_leaf':[2,5,10],'model__max_features':['sqrt',0.5]},
 'XGBoost': {'model__n_estimators':[300,500,800],'model__max_depth':[4,6,8],'model__learning_rate':[0.03,0.05,0.1],'model__min_child_weight':[1,5],'model__subsample':[0.8,1.0],'model__colsample_bytree':[0.7,0.9],'model__gamma':[0.0,0.3]},
}
nl,cl,k = variants[vn]
Xt = train[RAW].iloc[-40000:]; yt = y_train[-40000:]
search = RandomizedSearchCV(Pipeline(make_pipe(nl,cl,k)+[('model', clone(models[mn]))]), spaces[mn],
                            n_iter=min(12,len(ParameterGrid(spaces[mn]))), scoring='accuracy',
                            cv=TimeSeriesSplit(n_splits=3), random_state=42, n_jobs=1, refit=False)
search.fit(Xt, yt)
print('best params:', search.best_params_, '| CV acc:', round(search.best_score_,4), flush=True)
tuned = Pipeline(make_pipe(nl,cl,k)+[('model', clone(models[mn]))]).set_params(**search.best_params_).fit(train[RAW], y_train)
prob = tuned.predict_proba(test[RAW])[:,1]
final = ev(y_test, prob)
oof = np.full(len(y_train), np.nan)
for tr_i, va_i in TimeSeriesSplit(n_splits=3).split(train[RAW]):
    mm = clone(tuned).fit(train[RAW].iloc[tr_i], y_train[tr_i])
    oof[va_i] = mm.predict_proba(train[RAW].iloc[va_i])[:,1]
mask = ~np.isnan(oof)
ths = np.round(np.arange(0.20,0.81,0.01),2)
f1s = [f1_score(y_train[mask], (oof[mask]>=t).astype(int), zero_division=0) for t in ths]
t_f1 = float(ths[int(np.argmax(f1s))])
print('\n=== FINAL PCA VARIANT (tuned, test @0.5) ===', flush=True)
print(json.dumps(final, indent=1), flush=True)
print(f'threshold F1-OOF (batas waspada) = {t_f1}', flush=True)
print(f'pembanding pipeline A final sekarang: acc 0.8464, precision 0.7077, recall 0.5312, f1 0.6069, pr 0.7066', flush=True)
pd.DataFrame([dict(variant=vn+'_tuned', model=mn, **final, threshold_f1_oof=t_f1)]).to_csv('pca_experiment_final.csv', index=False)
print('\nTop loadings PC1-PC3 (varian C):', flush=True)
for j in range(min(3,k20)):
    ld = pd.Series(pca20.components_[j], index=NUM_CAND).abs().sort_values(ascending=False).head(4)
    print(f'PC{j+1}:', {i: round(float(v),2) for i,v in ld.items()}, flush=True)
print(f'\nTOTAL Waktu eksperimen: {(time.time()-t00)/60:.1f} menit', flush=True)
