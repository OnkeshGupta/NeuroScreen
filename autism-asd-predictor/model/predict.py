import json, os
import numpy as np
import pandas as pd
import joblib

_BASE      = os.path.dirname(__file__)
_ARTIFACTS = os.path.join(_BASE, 'artifacts')

_model  = joblib.load(os.path.join(_ARTIFACTS, 'asd_model.pkl'))
_scaler = joblib.load(os.path.join(_ARTIFACTS, 'scaler.pkl'))

with open(os.path.join(_ARTIFACTS, 'feature_columns.json')) as f:
    _FEATURE_COLS = json.load(f)

with open(os.path.join(_ARTIFACTS, 'metadata.json')) as f:
    METADATA = json.load(f)

AQ_QUESTIONS = {
    'A1_Score':  'I often notice small sounds when others do not.',
    'A2_Score':  'I usually concentrate more on the whole picture, rather than the small details.',
    'A3_Score':  'I find it easy to do more than one thing at once.',
    'A4_Score':  'If there is an interruption, I can switch back very quickly.',
    'A5_Score':  "I find it easy to 'read between the lines' when someone is talking.",
    'A6_Score':  'I know how to tell if someone listening to me is getting bored.',
    'A7_Score':  "When reading a story, I find it difficult to work out the characters' intentions.",
    'A8_Score':  'I like to collect information about categories of things.',
    'A9_Score':  "I find it easy to work out what someone is thinking just by looking at their face.",
    'A10_Score': "I find it difficult to work out people's intentions.",
}

ETHNICITIES = ['White-European','Asian','Black','Hispanic',
               'Middle Eastern','South Asian','Latino','Others']
COUNTRIES   = ['United States','United Kingdom','India','Australia',
               'Canada','UAE','Jordan','New Zealand','Others']
RELATIONS   = ['Self','Parent','Caregiver','Medical staff','Relative','Others']


def _build_feature_vector(raw: dict) -> pd.DataFrame:
    aq_sum = sum(raw[f'A{i}_Score'] for i in range(1, 11))
    base = {
        **{f'A{i}_Score': raw[f'A{i}_Score'] for i in range(1, 11)},
        'result':          aq_sum,
        'age':             raw['age'],
        'gender':          1 if raw['gender'] == 'm' else 0,
        'jundice':         1 if raw['jundice'] == 'yes' else 0,
        'austim':          1 if raw['austim'] == 'yes' else 0,
        'used_app_before': 1 if raw['used_app_before'] == 'yes' else 0,
    }
    df = pd.DataFrame([base])
    for eth in ETHNICITIES[1:]:
        df[f'ethnicity_{eth}'] = 1 if raw['ethnicity'] == eth else 0
    for ctr in COUNTRIES[1:]:
        df[f'contry_of_res_{ctr}'] = 1 if raw['contry_of_res'] == ctr else 0
    for rel in RELATIONS[1:]:
        df[f'relation_{rel}'] = 1 if raw['relation'] == rel else 0
    for col in _FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    return df[_FEATURE_COLS]


def predict(raw: dict) -> dict:
    X        = _build_feature_vector(raw)
    X_scaled = _scaler.transform(X)
    pred     = int(_model.predict(X_scaled)[0])
    proba    = float(_model.predict_proba(X_scaled)[0][1])
    aq       = sum(raw[f'A{i}_Score'] for i in range(1, 11))

    if proba < 0.35:   confidence, risk = 'High',     'Low Risk'
    elif proba < 0.65: confidence, risk = 'Moderate', 'Moderate Risk'
    else:              confidence, risk = 'High',     'High Risk'

    return {
        'prediction':  pred,
        'probability': round(proba * 100, 1),
        'aq_score':    aq,
        'label':       'ASD Traits Likely' if pred == 1 else 'No ASD Traits Detected',
        'confidence':  confidence,
        'risk_level':  risk,
    }