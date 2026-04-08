import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
N = 800

def generate_asd_dataset(n=N):
    asd_labels = np.random.choice([0, 1], size=n, p=[0.65, 0.35])
    data = {}

    for i in range(1, 11):
        col = f'A{i}_Score'
        asd_p    = np.random.uniform(0.55, 0.85)
        no_asd_p = np.random.uniform(0.15, 0.40)
        probs = np.where(asd_labels == 1, asd_p, no_asd_p)
        data[col] = np.random.binomial(1, probs)

    score_matrix = np.column_stack([data[f'A{i}_Score'] for i in range(1, 11)])
    data['result'] = score_matrix.sum(axis=1)
    data['age'] = np.clip(
        np.where(asd_labels == 1,
                 np.random.normal(28, 12, n),
                 np.random.normal(32, 14, n)), 1, 80).astype(int)
    data['gender'] = np.where(
        asd_labels == 1,
        np.random.choice(['m', 'f'], n, p=[0.75, 0.25]),
        np.random.choice(['m', 'f'], n, p=[0.50, 0.50]))
    ethnicities = ['White-European','Asian','Black','Hispanic',
                   'Middle Eastern','South Asian','Latino','Others']
    data['ethnicity']       = np.random.choice(ethnicities, n)
    jaundice_p = np.where(asd_labels == 1, 0.35, 0.15)
    data['jundice']         = np.where(np.random.binomial(1, jaundice_p) == 1, 'yes', 'no')
    pdd_p = np.where(asd_labels == 1, 0.45, 0.12)
    data['austim']          = np.where(np.random.binomial(1, pdd_p) == 1, 'yes', 'no')
    countries = ['United States','United Kingdom','India','Australia',
                 'Canada','UAE','Jordan','New Zealand','Others']
    data['contry_of_res']   = np.random.choice(countries, n)
    data['used_app_before'] = np.where(np.random.binomial(1, 0.25, n) == 1, 'yes', 'no')
    relations = ['Self','Parent','Caregiver','Medical staff','Relative','Others']
    data['relation']        = np.random.choice(relations, n)
    data['Class/ASD']       = asd_labels
    return pd.DataFrame(data)


def preprocess(df):
    df = df.copy()
    for col in ['jundice', 'austim', 'used_app_before']:
        df[col] = df[col].map({'yes': 1, 'no': 0})
    df['gender'] = df['gender'].map({'m': 1, 'f': 0})
    df = pd.get_dummies(df, columns=['ethnicity', 'contry_of_res', 'relation'],
                        drop_first=True)
    X = df.drop('Class/ASD', axis=1)
    y = df['Class/ASD']
    return X, y


MODELS = {
    'Random Forest':     RandomForestClassifier(n_estimators=200, max_depth=12,
                             class_weight='balanced', random_state=42, n_jobs=-1),
    'SVM':               SVC(kernel='rbf', C=10, gamma='scale',
                             class_weight='balanced', probability=True, random_state=42),
    'Decision Tree':     DecisionTreeClassifier(max_depth=8,
                             class_weight='balanced', random_state=42),
    'Neural Network':    MLPClassifier(hidden_layer_sizes=(128, 64, 32),
                             activation='relu', solver='adam', max_iter=500,
                             random_state=42, early_stopping=True),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, max_depth=5,
                             learning_rate=0.05, subsample=0.8, random_state=42),
}

SCALED_MODELS = {'SVM', 'Neural Network'}


def main():
    os.makedirs('model/artifacts', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    print('=' * 55)
    print('  ASD Classification Pipeline')
    print('=' * 55)

    print('\n[1/4] Generating dataset...')
    df = generate_asd_dataset(N)
    df.to_csv('data/asd_dataset.csv', index=False)
    print(f'      Shape: {df.shape}  |  ASD rate: {df["Class/ASD"].mean():.1%}')

    print('\n[2/4] Preprocessing...')
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    scaler.fit(X_train)
    print(f'      Features: {X.shape[1]}  |  Train: {len(X_train)}  |  Test: {len(X_test)}')

    with open('model/artifacts/feature_columns.json', 'w') as f:
        json.dump(list(X.columns), f)

    print('\n[3/4] Training & evaluating models...')
    results     = {}
    best_acc    = 0
    best_name   = None
    best_model  = None

    for name, model in MODELS.items():
        Xtr = scaler.transform(X_train) if name in SCALED_MODELS else X_train
        Xte = scaler.transform(X_test)  if name in SCALED_MODELS else X_test
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        acc   = accuracy_score(y_test, preds)
        roc   = roc_auc_score(y_test, model.predict_proba(Xte)[:, 1])
        cv    = cross_val_score(model, Xtr, y_train, cv=5, scoring='accuracy').mean()
        print(f'\n  {name}')
        print(f'    Accuracy: {acc:.4f}  |  ROC-AUC: {roc:.4f}  |  CV: {cv:.4f}')
        print(classification_report(y_test, preds, target_names=['No ASD', 'ASD']))
        results[name] = {'accuracy': round(float(acc), 4),
                         'roc_auc':  round(float(roc), 4),
                         'cv':       round(float(cv), 4)}
        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, model

    print('\n' + '=' * 55)
    print(f'  Best Model : {best_name}')
    print(f'  Accuracy   : {best_acc:.4f}')
    print('=' * 55)

    print('\n[4/4] Saving artifacts...')
    joblib.dump(best_model, 'model/artifacts/asd_model.pkl')
    joblib.dump(scaler,     'model/artifacts/scaler.pkl')
    metadata = {
        'best_model': best_name,
        'accuracy':   results[best_name]['accuracy'],
        'roc_auc':    results[best_name]['roc_auc'],
        'cv':         results[best_name]['cv'],
        'all_results': results,
        'n_features':  len(list(X.columns)),
    }
    with open('model/artifacts/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print('  Done! Artifacts saved to model/artifacts/')
    print('\n✅  Training complete!')


if __name__ == '__main__':
    main()