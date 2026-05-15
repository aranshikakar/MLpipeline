import pandas as pd
from config import DATA_PATH, SAMPLE_SIZE_PER_CLASS, RANDOM_STATE

def load_data():
    columns = ['target', 'ids', 'date', 'flag', 'user', 'text']
    print(f"Loading data from {DATA_PATH}...")
    
    # Try reading the CSV with common encodings if default fails
    try:
        df = pd.read_csv(DATA_PATH, names=columns, encoding='latin-1')
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

    # Mapping target 4 to 1 (positive sentiment)
    df['target'] = df['target'].replace(4, 1)

    if SAMPLE_SIZE_PER_CLASS:
        print(f"Sampling {SAMPLE_SIZE_PER_CLASS} instances per class...")
        df_pos = df[df['target'] == 1].sample(n=SAMPLE_SIZE_PER_CLASS, random_state=RANDOM_STATE)
        df_neg = df[df['target'] == 0].sample(n=SAMPLE_SIZE_PER_CLASS, random_state=RANDOM_STATE)
        df = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Dataset loaded. Shape: {df.shape}")
    print(f"Class distribution:\n{df['target'].value_counts()}")
    return df
