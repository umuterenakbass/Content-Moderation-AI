# AI Content Moderation - Configuration

# Data paths
DATA_DIR = 'data'
MODEL_DIR = 'models'
OUTPUT_DIR = 'output'

# Model settings
DEFAULT_MODEL_TYPE = 'logistic'
MAX_FEATURES = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 128

# Training settings
TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 128
EPOCHS = 10

# Classification settings
TOXICITY_THRESHOLD = 0.5

# Label columns
LABEL_COLUMNS = [
    'toxic',
    'severe_toxic',
    'obscene',
    'threat',
    'insult',
    'identity_hate'
]

# Text preprocessing
REMOVE_URLS = True
REMOVE_MENTIONS = True
REMOVE_SPECIAL_CHARS = True
LOWERCASE = True

# TF-IDF settings
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 5
TFIDF_MAX_DF = 0.8
