# 🌿 Air Quality Classifier

![Web](https://img.shields.io/badge/Web-Flask-08675F) ![Features](https://img.shields.io/badge/Features-pandas-185C9E) ![ML](https://img.shields.io/badge/ML-scikit--learn-6343A4)

[Example](#try-the-example) · [Architecture](#training-and-prediction) · [Setup](#run-locally) · [Trade-offs](#trade-offs)

## Project overview

Enter a station, time, coordinates, and nitrogen dioxide reading to classify one observation. The Flask form displays **Good** for class 1 and **Bad** for the other class. The app uses a submitted observation and locally saved model files.

## Results and demonstration

### Try the example

Submit one observation using categories found in the training data. Expect a **Good** or **Bad** label after the saved transformer and model run.

## System architecture

#### Training and prediction

```mermaid
flowchart TD
    A["Station observations · CSV"] --> B["80% training · 20% test"]
    B --> C["Fit numeric and categorical transforms"]
    C --> D["Compare six classifiers"]
    D --> E["Saved model and preprocessor"]
    F["Flask form · eight fields"] --> G["Transform one observation"]
    E --> G
    G --> H["Display Good or Bad"]
```

| Input | Processing |
| --- | --- |
| Station, NO₂ quality | Fill missing categories with the most frequent value, then one-hot encode and scale |
| Longitude, latitude, NO₂ hour, NO₂ value, month, day | Fill missing values with the median and scale |
| AirQuality | Binary training target |

## Technology stack

### Tech stack flow

![CSV · pandas to scikit-learn to Model artifacts to Flask](docs/tech-stack-flow.svg)

## Engineering design decisions

### Inspect the implementation

- [Ingestion](src/components/data_ingestion.py) creates the train and test split using seed 43.
- [Preprocessing](src/components/data_transformation.py) saves the fitted transformer as `artifact/preprocessor.pkl`.
- [Training](src/components/model_trainer.py) compares decision trees, random forests, gradient boosting, AdaBoost, CatBoost, and XGBoost. A qualifying model is saved to `artifact/model.pkl`.
- [Prediction](src/pipeline/predict_pipeline.py) applies the saved transformer before inference. [Flask](app.py) handles both GET and POST at `/predictdata`.

## Data quality and reliability

Use the fitted preprocessor with the saved classifier at inference time. Reserve a separate time period and report class-level precision and recall before comparing candidate models.

### Interpreting the result

The current [evaluation code](src/utils.py) uses R² on class labels to rank candidates on the test split. That score cannot be read as classification accuracy. For a reliable comparison, select models on validation folds and reserve a separate time period for reporting precision, recall, and a confusion matrix. Check how **NO₂ quality** relates to the target before using this model for forecasting.

## Getting started

### Run locally

From the repository root, use a fresh virtual environment. The training command reads [the station dataset](notebooks/data/new_air_data.csv) and writes files under `artifact/`. The parameter search can take time.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.components.data_ingestion
python -m flask --app app run --port 8080
```

Open [the prediction form](http://127.0.0.1:8080/predictdata). Select a station and quality category seen during training. Submit an observation and check that the result appears below the form.

**Example observation** from the first row of the dataset

| Station | Month | Day | Hour | NO₂ quality | NO₂ value | Longitude | Latitude |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Barcelona - Sants | 1 | 11 | 0 | Good | 84 | 2.1331 | 41.3788 |

## Limitations and future enhancements

### Trade-offs

The app scores supplied observations. Model evaluation needs classification metrics and a separate holdout period before treating the labels as reliable forecasts.
