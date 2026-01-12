import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score

# Configuration for paths
DATA_PATH = os.path.join('data', 'diabetes.csv')
MODEL_SAVE_PATH = os.path.join('models', 'diabetes_model.joblib')
SCALER_SAVE_PATH = os.path.join('models', 'scaler.joblib')

def load_data(path):
    print(f"--- Loading data from {path} ---")
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    print("--- Preprocessing and scaling data ---")
    # Separating features and labels
    X = df.drop(columns='Outcome', axis=1)
    y = df['Outcome']
    
    # Standardizing the data
    scaler = StandardScaler()
    scaler.fit(X)
    X_scaled = scaler.transform(X)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=2
    )
    
    return X_train, X_test, y_train, y_test, scaler

def train_model(X_train, y_train):
    print("--- Training SVM Classifier ---")
    classifier = svm.SVC(kernel='linear')
    classifier.fit(X_train, y_train)
    return classifier

def evaluate_model(model, X_train, y_train, X_test, y_test):
    # Training accuracy
    train_pred = model.predict(X_train)
    train_acc = accuracy_score(train_pred, y_train)
    
    # Test accuracy
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(test_pred, y_test)
    
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:     {test_acc:.4f}")

def save_artifacts(model, scaler):
    print(f"--- Saving model and scaler to 'models/' ---")
    joblib.dump(model, MODEL_SAVE_PATH)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    print("Done!")

if __name__ == "__main__":
    # Ensure data exists before running
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please place your CSV in the data folder.")
    else:
        # Run the pipeline
        data = load_data(DATA_PATH)
        X_train, X_test, y_train, y_test, scaler = preprocess_data(data)
        model = train_model(X_train, y_train)
        evaluate_model(model, X_train, y_train, X_test, y_test)
        save_artifacts(model, scaler)