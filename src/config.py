# src/config.py

"""
This file stores constants used across the project.

Why this is useful:
- It keeps important settings in one place.
- If you want to change a project setting later, you only change it here.
- Other files can import these values instead of redefining them.
"""

#These are the original NSL-KDD column names.
#The raw dataset files do not come with headers, so we assign them manually.
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

#These are the categorical/text columns that need encoding before model training.
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

#Name of the binary target column that we create during preprocessing.
TARGET_COLUMN = "binary_label"

#Fixed random seed for reproducibility.
#Using the same seed helps produce the same results each time you run the code.
RANDOM_STATE = 42

#Number of folds used in cross-validation.
CV_FOLDS = 5

#Metric used when tuning models.
#F1-score balances precision and recall, which is useful for intrusion detection.
SCORING = "f1"

#Folder used to store saved models and output files.
MODEL_DIR = "models"

#Whether to apply SMOTE to balance the training data.
USE_SMOTE = True

#Number of most important features to keep after feature selection.
SELECT_TOP_K_FEATURES = 30