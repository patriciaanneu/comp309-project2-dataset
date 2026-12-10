# -*- coding: utf-8 -*-
"""
COMP309 Project 2 - Task 3: Model Deployment and Flask API
Name: Nick

Start the service:
    python app_hatecrime_Nick.py
    python app_hatecrime_Nick.py 12345

Two ways in:
    Browser  ->  http://localhost:12345/
    Postman  ->  POST http://localhost:12345/predict  with JSON, for example

    [{"DIVISION": "D52",
      "LOCATION_TYPE": "Streets, Roads, Highways (Bicycle Path, Private Road)",
      "MENTAL_OR_PHYSICAL_DISABILITY": "No",
      "RACE_BIAS": "Black", "ETHNICITY_BIAS": "None", "LANGUAGE_BIAS": "Unknown",
      "RELIGION_BIAS": "None", "SEXUAL_ORIENTATION_BIAS": "None",
      "GENDER_BIAS": "None", "MULTIPLE_BIAS": "No",
      "PRIMARY_OFFENCE": "Mischief Under $5000",
      "NEIGHBOURHOOD_158": "Downsview (155)",
      "NEIGHBOURHOOD_140": "New Toronto (18)",
      "OCCURRENCE_TIME": 840, "REPORTED_TIME": 900,
      "OCCURRENCE_MONTH": 5, "OCCURRENCE_DAY": 3,
      "REPORTED_MONTH": 5, "REPORTED_DAY": 3}]

Returns {"prediction": "[0]"} where 0 = no arrest, 1 = arrest made.
"""

import os
import sys
import pickle
import traceback

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from scipy.sparse import hstack

path = "C:/A_COMP309/project"

app = Flask(__name__)

NUMERIC_HELP = {
    'OCCURRENCE_TIME': 'Minutes since midnight (0 - 1439). 14:00 is 840.',
    'REPORTED_TIME': 'Minutes since midnight (0 - 1439).',
    'OCCURRENCE_MONTH': 'Month number (1 - 12).',
    'OCCURRENCE_DAY': 'Day of week, Monday = 0 ... Sunday = 6.',
    'REPORTED_MONTH': 'Month number (1 - 12).',
    'REPORTED_DAY': 'Day of week, Monday = 0 ... Sunday = 6.',
}

NUMERIC_DEFAULT = {
    'OCCURRENCE_TIME': 840,
    'REPORTED_TIME': 900,
    'OCCURRENCE_MONTH': 5,
    'OCCURRENCE_DAY': 3,
    'REPORTED_MONTH': 5,
    'REPORTED_DAY': 3,
}


def build_features(records):
    """Turn a list of raw records into the matrix the model expects.

    The order here has to match the training script exactly:
    encode the categorical columns, scale the numerical ones, stack them
    in that order, then apply the RFE selection.
    """
    frame = pd.DataFrame(records)

    for col in categorical_columns:
        if col not in frame.columns:
            frame[col] = encoder.categories_[categorical_columns.index(col)][0]
    for col in numerical_columns:
        if col not in frame.columns:
            frame[col] = NUMERIC_DEFAULT.get(col, 0)

    frame[numerical_columns] = frame[numerical_columns].apply(
        pd.to_numeric, errors='coerce').fillna(0)

    encoded = encoder.transform(frame[categorical_columns])
    scaled = scaler.transform(frame[numerical_columns])
    combined = hstack([encoded, scaled])
    return rfe.transform(combined)


def predict_records(records):
    prepared = build_features(records)
    preds = logistic_model.predict(prepared)
    probs = logistic_model.predict_proba(prepared)[:, 1]
    return [int(p) for p in preds], [float(round(p, 4)) for p in probs]


@app.route("/")
def home():
    fields = []
    for i, col in enumerate(categorical_columns):
        fields.append({
            'name': col,
            'kind': 'select',
            'options': [str(v) for v in encoder.categories_[i]],
            'help': ''
        })
    for col in numerical_columns:
        fields.append({
            'name': col,
            'kind': 'number',
            'default': NUMERIC_DEFAULT.get(col, 0),
            'help': NUMERIC_HELP.get(col, '')
        })
    return render_template("index.html", fields=fields)


@app.route("/result", methods=["POST"])
def result():
    try:
        record = {k: v for k, v in request.form.items()}
        print(record)

        preds, probs = predict_records([record])
        label = "Arrest likely" if preds[0] == 1 else "Arrest unlikely"

        return render_template("result.html",
                               prediction=preds[0],
                               label=label,
                               probability=round(probs[0] * 100, 1),
                               record=record)
    except Exception:
        return render_template("result.html",
                               prediction=None,
                               label="Something went wrong",
                               probability=None,
                               record={},
                               error=traceback.format_exc())


@app.route("/predict", methods=['GET', 'POST'])
def predict():
    if logistic_model:
        try:
            json_ = request.json
            print(json_)

            if isinstance(json_, dict):
                json_ = [json_]

            preds, probs = predict_records(json_)
            print({'prediction': str(preds)})

            return jsonify({'prediction': str(preds),
                            'probability_of_arrest': probs})
        except Exception:
            return jsonify({'trace': traceback.format_exc()})
    else:
        print('Train the model first')
        return 'No model here to use'


if __name__ == '__main__':
    try:
        port = int(sys.argv[1])
    except Exception:
        port = 12345

    encoder = pickle.load(open(os.path.join(path, 'encoder.pkl'), 'rb'))
    print('Encoder loaded')

    scaler = pickle.load(open(os.path.join(path, 'scaler.pkl'), 'rb'))
    print('Scaler loaded')

    rfe = pickle.load(open(os.path.join(path, 'rfe.pkl'), 'rb'))
    print('RFE loaded')

    logistic_model = pickle.load(open(os.path.join(path, 'model.pkl'), 'rb'))
    print('Model loaded')

    cols = pickle.load(open(os.path.join(path, 'columns.pkl'), 'rb'))
    categorical_columns = cols['categorical']
    numerical_columns = cols['numerical']
    print('Columns loaded')

    app.run(port=port, debug=True)
