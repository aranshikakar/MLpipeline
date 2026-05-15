import os
import sys

# Add current directory to path so imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import train_test_split
from config import TEST_SIZE, RANDOM_STATE
from src.data_loader import load_data
from src.preprocess import preprocess_dataframe
from src.features import extract_features
from src.model import train_model
from src.evaluate import evaluate_model

def main():
    print("=== Starting Sentiment Analysis Pipeline ===")
    
    # 1. Load Data
    df = load_data()
    if df is None:
        print("Pipeline aborted due to data loading error.")
        return

    # 2. Preprocess Data
    df = preprocess_dataframe(df)
    
    # 3. Train-Test Split
    print(f"Splitting data into train and test sets (Test size: {TEST_SIZE})...")
    X = df['clean_text']
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    
    # 4. Extract Features
    X_train_vec, X_test_vec, vectorizer = extract_features(X_train, X_test)
    
    # 5. Train Model
    model = train_model(X_train_vec, y_train)
    
    # 6. Evaluate Model
    evaluate_model(model, X_test_vec, y_test)
    
    print("=== Pipeline Completed Successfully ===")

if __name__ == "__main__":
    main()
