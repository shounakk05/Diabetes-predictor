# 🩺 Diabetes Predictor API

A professional MLOps-ready backend service that predicts the likelihood of diabetes based on medical diagnostics. Built with **FastAPI** and **Scikit-Learn**, this project demonstrates a transition from experimental notebooks to a modular, scalable production-grade API.

## 🚀 Features
- **Machine Learning**: Uses a Support Vector Machine (SVM) classifier for predictions.
- **FastAPI Backend**: High-performance API with automatic interactive documentation (Swagger UI).
- **Data Validation**: Uses Pydantic to ensure incoming health data is clean and valid.
- **Modular Architecture**: Separate logic for training, schemas, and API serving.

## 📁 Project Structure
```text
diabetes-predictor/
├── data/               # Raw medical dataset (CSV)
├── models/             # Trained ML artifacts (.joblib)
├── src/                # Source code
│   ├── main.py         # FastAPI entry point
│   ├── train.py        # Model training pipeline
│   └── schemas.py      # Data validation models
├── requirements.txt    # Project dependencies
└── .gitignore          # Files excluded from Git

```

## 🛠️ Installation & Setup

1. **Clone the repository**:
```bash
git clone [https://github.com/shounakk05/Diabetes-predictor.git](https://github.com/your-username/Diabetes-predictor.git)
cd diabetes-predictor

```


2. **Create and activate a virtual environment**:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows Git Bash

```


3. **Install dependencies**:
```bash
pip install -r requirements.txt

```



## 📈 Usage

### 1. Train the Model

Before running the API, you must generate the trained model artifacts. Ensure `diabetes.csv` is in the `data/` folder, then run:

```bash
python src/train.py

```

This will populate the `models/` folder with `diabetes_model.joblib` and `scaler.joblib`.

### 2. Run the API

Start the FastAPI server using the development mode:

```bash
fastapi dev src/main.py

```

The server will start at `http://127.0.0.1:8000`.

## 📡 API Endpoints

### **POST /predict**

Submit health metrics to receive a prediction.

* **Interactive Documentation**: Accessible at `http://127.0.0.1:8000/docs`.
* **Sample Input (JSON)**:

```json
{
  "pregnancies": 6,
  "glucose": 148,
  "blood_pressure": 72,
  "skin_thickness": 35,
  "insulin": 0,
  "bmi": 33.6,
  "dpf": 0.627,
  "age": 50
}

```

## 🧪 Technical Details

* **Model**: Support Vector Machine (SVM) with a linear kernel.
* **Preprocessing**: Feature scaling using `StandardScaler` to handle varying feature ranges.
* **Framework**: FastAPI for asynchronous request handling and OpenAPI generation.

## 📜 Acknowledgments

* Inspired by the machine learning tutorials from **Siddhardhan**.
* Dataset sourced from the Pima Indians Diabetes Database.

```



