import os
import re
import pandas as pd
import joblib

from flask import (
    Flask,
    render_template,
    request,
    flash,
    redirect,
    url_for,
    send_file,
)

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model as keras_load_model
from tensorflow.keras.layers import Dense, Embedding, LSTM


# =========================================================
# Configuration
# =========================================================

UPLOAD_FOLDER = "uploads"
CSV_PATH = os.path.join(UPLOAD_FOLDER, "spam.csv")

MODEL_PATH = "spam_model.h5"
TOKENIZER_PATH = "tokenizer.json"
META_PATH = "model_meta.pkl"

ALLOWED_EXTENSIONS = {"csv"}

NUM_WORDS = 10000
MAX_LEN = 150
EPOCHS = 10
BATCH_SIZE = 32


# =========================================================
# Flask Application
# =========================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-secret-key"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================================================
# Global Model Variables
# =========================================================
# IMPORTANT:
# Do NOT train/load the model during application startup.
# Render needs the web server to start quickly and bind to
# the assigned PORT.

model = None
tokenizer = None
text_column = None
label_column = None


# =========================================================
# File Validation
# =========================================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =========================================================
# Dataset Column Detection
# =========================================================

def detect_columns(df):

    text_col = None
    label_col = None

    for col in df.columns:

        name = str(col).strip().lower()

        if any(
            term in name
            for term in ["text", "message", "email", "body"]
        ):
            text_col = col

        if any(
            term in name
            for term in [
                "label",
                "spam",
                "class",
                "target",
                "category",
                "type",
            ]
        ):
            label_col = col

    # Fallback for text column
    if text_col is None:

        for col in df.columns:

            if df[col].dtype == object:
                text_col = col
                break

    # Fallback for label column
    if label_col is None:

        for col in df.columns:

            name = str(col).strip().lower()

            if any(
                term in name
                for term in [
                    "label",
                    "spam",
                    "class",
                    "target",
                    "category",
                    "type",
                ]
            ):
                label_col = col
                break

    if text_col is None or label_col is None:

        raise ValueError(
            "Could not detect text or label columns in the dataset."
        )

    return text_col, label_col


# =========================================================
# Text Cleaning
# =========================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    return re.sub(
        r"[^a-zA-Z0-9]",
        " ",
        text
    )


# =========================================================
# Label Conversion
# =========================================================

def label_to_binary(label):

    label = str(label).strip().lower()

    if any(
        term in label
        for term in ["spam", "junk"]
    ):
        return 1

    return 0


# =========================================================
# Tokenizer
# =========================================================

def save_tokenizer(tokenizer, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            tokenizer.to_json()
        )


def load_tokenizer(path):

    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return tokenizer_from_json(
            file.read()
        )


# =========================================================
# Build LSTM Model
# =========================================================

def build_model():

    model = Sequential(
        [
            Embedding(
                input_dim=NUM_WORDS,
                output_dim=64,
                input_length=MAX_LEN,
            ),

            LSTM(64),

            Dense(
                1,
                activation="sigmoid"
            ),
        ]
    )

    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model


# =========================================================
# Load and Prepare Dataset
# =========================================================

def load_and_prepare_data(csv_path):

    df = pd.read_csv(
        csv_path,
        encoding="latin-1"
    )

    text_col, label_col = detect_columns(df)

    # Handle missing values
    df[text_col] = df[text_col].fillna("")

    df[label_col] = (
        df[label_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Clean text
    df[text_col] = df[text_col].apply(
        clean_text
    )

    # Convert labels
    df["label_bin"] = df[label_col].apply(
        label_to_binary
    )

    # Keep only valid labels
    df = df[
        df["label_bin"].isin([0, 1])
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid spam/ham labels found in the dataset."
        )

    X = df[text_col]
    y = df["label_bin"]

    preview = df[
        [text_col, label_col]
    ].head(5)

    return (
        X,
        y,
        text_col,
        label_col,
        preview,
    )


# =========================================================
# Train and Save Model
# =========================================================

def train_and_save_model(csv_path=CSV_PATH):

    (
        X,
        y,
        text_col,
        label_col,
        preview,
    ) = load_and_prepare_data(csv_path)

    # Check if both classes exist
    if y.nunique() < 2:

        raise ValueError(
            "Dataset must contain both spam and ham examples."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    tokenizer = Tokenizer(
        num_words=NUM_WORDS,
        oov_token="<OOV>",
    )

    tokenizer.fit_on_texts(
        X_train
    )

    X_train_seq = tokenizer.texts_to_sequences(
        X_train
    )

    X_test_seq = tokenizer.texts_to_sequences(
        X_test
    )

    X_train_pad = pad_sequences(
        X_train_seq,
        maxlen=MAX_LEN,
    )

    X_test_pad = pad_sequences(
        X_test_seq,
        maxlen=MAX_LEN,
    )

    model = build_model()

    model.fit(
        X_train_pad,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    # Save trained model
    model.save(
        MODEL_PATH
    )

    # Save tokenizer
    save_tokenizer(
        tokenizer,
        TOKENIZER_PATH
    )

    # Save metadata
    joblib.dump(
        {
            "text_col": text_col,
            "label_col": label_col,
        },
        META_PATH,
    )

    return (
        model,
        tokenizer,
        text_col,
        label_col,
        preview,
    )


# =========================================================
# Load Existing Model
# =========================================================

def load_existing_model():

    required_files = [
        MODEL_PATH,
        TOKENIZER_PATH,
        META_PATH,
    ]

    if not all(
        os.path.exists(file)
        for file in required_files
    ):

        return (
            None,
            None,
            None,
            None,
        )

    model = keras_load_model(
        MODEL_PATH
    )

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    metadata = joblib.load(
        META_PATH
    )

    return (
        model,
        tokenizer,
        metadata["text_col"],
        metadata["label_col"],
    )


# =========================================================
# Lazy Model Loader
# =========================================================

def ensure_model_loaded():

    global model
    global tokenizer
    global text_column
    global label_column

    # Already loaded
    if model is not None and tokenizer is not None:
        return True

    required_files = [
        MODEL_PATH,
        TOKENIZER_PATH,
        META_PATH,
    ]

    # Check saved model files
    if not all(
        os.path.exists(file)
        for file in required_files
    ):

        return False

    try:

        (
            model,
            tokenizer,
            text_column,
            label_column,
        ) = load_existing_model()

        return (
            model is not None
            and tokenizer is not None
        )

    except Exception as exc:

        print(
            f"Model loading error: {exc}"
        )

        model = None
        tokenizer = None
        text_column = None
        label_column = None

        return False


# =========================================================
# Dataset Preview
# =========================================================

def create_preview(csv_path):

    try:

        if not os.path.exists(csv_path):

            return (
                None,
                None,
                None,
            )

        df = pd.read_csv(
            csv_path,
            encoding="latin-1"
        )

        text_col, label_col = detect_columns(df)

        preview_df = df[
            [text_col, label_col]
        ].head(5)

        preview_html = preview_df.to_html(
            classes="preview-table",
            index=False,
        )

        return (
            preview_html,
            text_col,
            label_col,
        )

    except Exception as exc:

        print(
            f"Preview error: {exc}"
        )

        return (
            None,
            None,
            None,
        )


# =========================================================
# Home Page
# =========================================================

@app.route(
    "/",
    methods=["GET"]
)
def index():

    (
        preview_html,
        text_col,
        label_col,
    ) = create_preview(
        CSV_PATH
    )

    detected_info = (
        f"Detected columns → "
        f"Text: {text_col or 'Unknown'} | "
        f"Label: {label_col or 'Unknown'}"
    )

    return render_template(
        "index.html",
        prediction=False,
        detected_info=detected_info,
        preview=preview_html,
    )


# =========================================================
# Email Prediction
# =========================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    # Load model only when prediction is requested
    if not ensure_model_loaded():

        flash(
            "❌ Trained model is not available. "
            "Please upload a CSV dataset first to train the model."
        )

        return redirect(
            url_for("index")
        )

    email_text = request.form.get(
        "email_text",
        ""
    ).strip()

    if not email_text:

        flash(
            "⚠️ Please enter an email text to classify."
        )

        return redirect(
            url_for("index")
        )

    try:

        # Clean input text
        cleaned_text = clean_text(
            email_text
        )

        # Convert text to sequence
        sequence = tokenizer.texts_to_sequences(
            [cleaned_text]
        )

        # Pad sequence
        padded = pad_sequences(
            sequence,
            maxlen=MAX_LEN
        )

        # Get spam probability
        spam_probability = float(
            model.predict(
                padded,
                verbose=0
            )[0][0]
        )

        # Determine prediction
        if spam_probability >= 0.5:

            prediction = "Spam"

            confidence = (
                spam_probability * 100
            )

            pred_message = (
                "This email appears to contain "
                "spam-like or potentially unwanted content."
            )

        else:

            prediction = "Ham"

            confidence = (
                (1 - spam_probability) * 100
            )

            pred_message = (
                "No strong spam indicators "
                "were detected in this email."
            )

        return render_template(
            "index.html",

            prediction=True,

            pred_label=prediction,

            pred_message=pred_message,

            pred_score=round(
                confidence,
                2
            ),

            email_text=email_text,

            detected_info="",

            preview=None,
        )

    except Exception as exc:

        flash(
            f"❌ Prediction error: {exc}"
        )

        return redirect(
            url_for("index")
        )


# =========================================================
# Dataset Upload and Model Retraining
# =========================================================

@app.route(
    "/upload",
    methods=["POST"]
)
def upload_dataset():

    if "dataset" not in request.files:

        flash(
            "⚠️ No file selected."
        )

        return redirect(
            url_for("index")
        )

    file = request.files["dataset"]

    if file.filename == "":

        flash(
            "⚠️ Please select a CSV file to upload."
        )

        return redirect(
            url_for("index")
        )

    if not allowed_file(
        file.filename
    ):

        flash(
            "❌ Only CSV files are allowed."
        )

        return redirect(
            url_for("index")
        )

    # Prevent unsafe file paths
    filename = os.path.basename(
        file.filename
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    try:

        file.save(filepath)

        global model
        global tokenizer
        global text_column
        global label_column

        (
            model,
            tokenizer,
            text_column,
            label_column,
            _,
        ) = train_and_save_model(
            filepath
        )

        flash(
            "✅ Dataset uploaded and "
            "model retrained successfully."
        )

    except Exception as exc:

        flash(
            f"❌ Error retraining model: {exc}"
        )

    return redirect(
        url_for("index")
    )


# =========================================================
# Download Trained Model
# =========================================================

@app.route(
    "/download_model"
)
def download_model():

    if os.path.exists(
        MODEL_PATH
    ):

        return send_file(
            MODEL_PATH,
            as_attachment=True
        )

    flash(
        "⚠️ Model file not found."
    )

    return redirect(
        url_for("index")
    )


# =========================================================
# Health Check
# =========================================================

@app.route(
    "/health",
    methods=["GET"]
)
def health():

    return {
        "status": "ok",
        "service": "AI-SpamShield"
    }, 200


# =========================================================
# Run Flask Application
# =========================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5002
        )
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
    )