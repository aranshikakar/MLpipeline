from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import os
from config import MAX_FEATURES, MODEL_SAVE_DIR

def extract_features(X_train, X_test):
    """
    Fits a TF-IDF Vectorizer on the training data and transforms both train and test data.
    """
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Save the vectorizer
    vec_path = os.path.join(MODEL_SAVE_DIR, "tfidf_vectorizer.pkl")
    with open(vec_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer saved to {vec_path}")
    
    return X_train_vec, X_test_vec, vectorizer
