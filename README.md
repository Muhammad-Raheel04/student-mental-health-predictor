# Student Mental Health Predictor

A small end-to-end machine learning project that estimates a student's mental health score from study, sleep, social media, physical activity, and stress-related inputs.

The project includes:

- a FastAPI backend for predictions;
- a browser-based assessment interface in `frontend/`;
- a scikit-learn model training and evaluation script in `ML_Project.py`;
- a pre-trained model at `Mental_Health_Model.pkl`;
- the source dataset in `data/`.

> **Disclaimer:** This project is for educational purposes only. It is not a medical or psychological diagnostic tool and should not be used to replace professional care.

## Project structure

```text
.
|-- ML_Project.py                         # Trains and evaluates the ML model
|-- Mental_Health_Model.pkl               # Serialized trained model
|-- main.py                               # FastAPI prediction service
|-- requirments.txt                       # Python model/data dependencies
|-- data/
|   `-- Student Social Media And Mental Health Impact.csv
`-- frontend/
    |-- index.html                        # Assessment form
    |-- script.js                         # API calls and result display
    `-- style.css                         # Interface styling
```

## Requirements

- Python 3.11 or newer
- A modern web browser

The existing `requirments.txt` contains the data science dependencies, but it does not include the FastAPI server packages. Install those explicitly:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirments.txt
python -m pip install fastapi uvicorn
```

If PowerShell blocks activation, run the following once and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Running the application

### 1. Start the API

From the project root, run:

```powershell
uvicorn main:app --host 127.0.0.1 --port 2200 --reload
```

The API will be available at `http://127.0.0.1:2200`. FastAPI's interactive documentation is available at `http://127.0.0.1:2200/docs`.

### 2. Open the frontend

Open `frontend/index.html` directly in a browser, or serve the directory locally:

```powershell
python -m http.server 5500 --directory frontend
```

Then visit `http://localhost:5500`.

The frontend sends prediction requests to `http://127.0.0.1:2200/predict`, so the API must be running for the assessment to return a result.

## API

### `GET /`

Returns a welcome message.

### `POST /predict`

Accepts a JSON object with the student's assessment information and returns a predicted mental health score.

Example:

```json
{
  "age": 21,
  "gender": "Female",
  "country": "India",
  "academic_level": "Undergraduate",
  "most_used_platform": "Instagram",
  "purpose_of_use": "Entertainment",
  "avg_daily_usage_hours": 5,
  "daily_unlocks": 80,
  "study_hours": 4,
  "physical_activity_hours": 1,
  "sleep_hours_per_night": 7,
  "stress_level": "Medium"
}
```

Example response:

```json
{
  "predicted_mental_health_score": 7.25
}
```

The request fields and allowed values are documented and validated in `main.py`.

## Training the model

To rerun preprocessing, model comparison, hyperparameter tuning, and save the resulting model:

```powershell
python ML_Project.py
```

The script reads the CSV from `data/`, trains linear regression and random forest pipelines, tunes the random forest with `RandomizedSearchCV`, prints evaluation metrics, and writes `Mental_Health_Model.pkl`.

Run the training script from the project root so the relative dataset path resolves correctly.

## License

No license file is currently included. Add a license if you intend to make the project reusable or redistribute it.
