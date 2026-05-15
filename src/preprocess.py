import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

def clean_text(text):
    """
    Cleans tweet text by:
    1. Lowercasing
    2. Removing URLs
    3. Removing user mentions (@user)
    4. Removing special characters/punctuation
    5. Removing stopwords
    6. Lemmatization
    """
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    # Lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove user mentions
    text = re.sub(r'@\w+', '', text)
    
    # Remove punctuation and numbers
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    # Tokenization (simple split) and Lemmatization & Stopword removal
    tokens = text.split()
    clean_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    
    return ' '.join(clean_tokens)

def preprocess_dataframe(df):
    """
    Applies the clean_text function to the dataframe's text column.
    """
    print("Preprocessing text data. This might take a moment...")
    df['clean_text'] = df['text'].apply(clean_text)
    print("Text preprocessing completed.")
    return df
