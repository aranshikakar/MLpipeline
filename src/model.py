from sklearn.linear_model import LogisticRegression
import pickle
import os
from config import RANDOM_STATE, MODEL_SAVE_DIR

def train_model(X_train, y_train):
    """
    Trains a Logistic Regression model.
    """
    print("Training Logistic Regression model...")
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X_train, y_train)
    
    # Save the model
    model_path = os.path.join(MODEL_SAVE_DIR, "sentiment_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")
    
    return model
