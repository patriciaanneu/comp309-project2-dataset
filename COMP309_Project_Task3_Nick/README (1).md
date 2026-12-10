# Task 3 — Model Deployment and Flask API

COMP309 Project 2 · Hate crime arrest prediction · Nick

A Flask service that loads the trained logistic regression model and serves
predictions two ways: a JSON endpoint for Postman, and an HTML form in the browser.

---

## Setup

1. Copy this folder to `C:\A_COMP309\project\` (keep the `templates` folder inside it).
   To use a different location, change the `path` line near the top of
   `app_hatecrime_Nick.py`.

2. Install the requirements:

   ```
   pip install flask scikit-learn pandas numpy scipy
   ```

## Run

```
cd C:\A_COMP309\project
python app_hatecrime_Nick.py 12345
```

You should see all five files load, then the service start on port 12345.

- **Browser:** http://localhost:12345/
- **Postman:** `POST http://localhost:12345/predict`

## Using the API

Send a JSON list of records. Example JSON is in the docstring at the top of
`app_hatecrime_Nick.py`.

```json
[{"PRIMARY_OFFENCE": "Assault", "DIVISION": "D11", "...": "..."}]
```

Response:

```json
{"prediction": "[1, 0]", "probability_of_arrest": [0.8899, 0.4654]}
```

`0` = no arrest predicted, `1` = arrest predicted.

## Files

| File | What it is |
|---|---|
| `app_hatecrime_Nick.py` | the Flask service |
| `model_hatecrime_Nick.py` | training script with serialization added — rerun it to regenerate the pickles |
| `encoder.pkl` | fitted OneHotEncoder (13 categorical columns) |
| `scaler.pkl` | fitted StandardScaler (6 numerical columns) |
| `rfe.pkl` | fitted RFE selector (12 features kept) |
| `model.pkl` | trained LogisticRegression (`class_weight='balanced'`) |
| `columns.pkl` | the categorical and numerical column names |
| `templates/index.html` | input form |
| `templates/result.html` | prediction and model limitations |

## Input fields

The form asks for all 19 fields because the encoder and scaler were fitted on
them. RFE keeps only 12 of the encoded features for the model itself, but the
transformations still need the full input.

- **13 categorical:** DIVISION, LOCATION_TYPE, MENTAL_OR_PHYSICAL_DISABILITY,
  RACE_BIAS, ETHNICITY_BIAS, LANGUAGE_BIAS, RELIGION_BIAS,
  SEXUAL_ORIENTATION_BIAS, GENDER_BIAS, MULTIPLE_BIAS, PRIMARY_OFFENCE,
  NEIGHBOURHOOD_158, NEIGHBOURHOOD_140
- **6 numerical:** OCCURRENCE_TIME, REPORTED_TIME, OCCURRENCE_MONTH,
  OCCURRENCE_DAY, REPORTED_MONTH, REPORTED_DAY

Times are minutes since midnight (0–1439), months are 1–12, days are 0–6 with
Monday as 0. The dropdown options are read from the fitted encoder, so they
cannot drift out of step with the model.

## How the prediction works

The API applies exactly the same transformations as training, in the same order:

```
encoder.transform  ->  scaler.transform  ->  hstack  ->  rfe.transform  ->  predict
```

Every step uses `transform()`, never `fit_transform()`. This matters: fitting a
new scaler on incoming data scales each request against itself, which for a
single row produces all zeros and makes every prediction come back the same.
That is why the fitted scaler is saved during training and loaded here.

## Regenerating the model files

Only needed if the model changes:

```
python model_hatecrime_Nick.py
```

This is `DataModelling.py` with the five `pickle.dump` calls added at the end.
It writes all five `.pkl` files.

## Model limitations

Trained on 2,041 recorded occurrences, of which about 22% resulted in an arrest.
Because the classes are imbalanced, the model uses `class_weight='balanced'`,
which favours catching likely arrests at the cost of more false alarms. Accuracy
alone is misleading here — always predicting "no arrest" would score about 78%.

The model describes historical recording patterns in Toronto Police open data.
It is not a judgement about any individual or group, and must not be used to
make decisions about real people.
