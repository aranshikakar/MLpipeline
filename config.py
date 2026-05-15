import os

# Project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_PATH = r"c:\Users\pidi4\Downloads\ca2dataset\training.1600000.processed.noemoticon.csv"
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")

# Sample size for training (since 1.6M is large, we sample by default to make it run reasonably fast locally)
# Set to None to use the full dataset
SAMPLE_SIZE_PER_CLASS = 50000 

# Model hyperparameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000  # for TF-IDF

# Ensure model directory exists
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
