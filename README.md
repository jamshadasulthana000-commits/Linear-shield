# Linear Shield 🛡️
### Production-Grade AI-Powered Email Risk Intelligence Platform

Linear Shield is an enterprise-grade cybersecurity SaaS concept designed to detect, analyze, and mitigate email-based threats. Featuring a premium dark-themed user interface heavily inspired by **Linear.app**, it combines statistical Machine Learning with advanced Natural Language Processing (NLP) explainability to deliver real-time risk intelligence.

---

## 🚀 Key Features

1. **Email Risk Scanner**: Real-time evaluation of emails. Supports manual text input and drag-and-drop `.txt` file uploads. Includes high-fidelity preset templates (phishing alerts, suspicious invoices, meeting invites).
2. **Threat Detection & Highlighting**: Dynamic analysis and visual highlighting of high, medium, and low-risk keywords and phrases.
3. **Interactive Analytics Dashboard**: Live metrics detailing model performance (Accuracy, Precision, Recall, F1 Score) accompanied by interactive Plotly visualizations (Confusion Matrix, Word Frequency Bar Chart, Spam vs Ham Pie Chart, Confidence Distribution).
4. **NLP Explainability Center**: A transparent, step-by-step breakdown of how the ML model processed the input email (Raw → Normalized → Tokenized → Stopwords Removed → Lemmatized → TF-IDF Weights → Prediction).
5. **Metadata Analyzer**: Extracts structural statistics from scanned emails (word counts, link counts, embedded email addresses, digit ratios).
6. **Audit Log System**: Records and stores history of all scans with the ability to export the log database as **CSV** or **JSON**.
7. **Model Control Center**: Allows administrators to adjust hyperparameters (TF-IDF features limit, Naive Bayes alpha smoothing) and retrain the model live, instantly updating the platform's predictive performance.

---

## 🛠️ Tech Stack

- **Frontend & App Framework**: Python, Streamlit, HTML5, Custom CSS3
- **Machine Learning**: Scikit-Learn (Multinomial Naive Bayes, TF-IDF Vectorizer)
- **Natural Language Processing**: NLTK (Tokenization, Stopwords, WordNet Lemmatization)
- **Data Engineering & Visualization**: Pandas, NumPy, Plotly

---

## 📂 Project Structure

```
email-spam-detector/
├── .streamlit/
│   └── config.toml          # Streamlit theme configuration
├── dataset/
│   └── emails.csv           # Training dataset (generated)
├── models/
│   ├── model.pkl            # Trained Multinomial Naive Bayes model
│   ├── vectorizer.pkl       # Fitted TF-IDF Vectorizer
│   └── metrics.json         # Evaluation metrics
├── app.py                   # Streamlit main application interface
├── train_model.py           # Model training and dataset generation script
├── styles.css               # Premium CSS overrides (glassmorphic, dark theme)
├── requirements.txt         # Package dependencies
└── README.md                # Project documentation
```

---

## ⚙️ Installation & Setup

1. **Clone the Repository** (or navigate to the project directory):
   ```bash
   cd email-spam-detector
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the ML Model** (Creates the synthetic dataset and exports the trained model weights):
   ```bash
   python train_model.py
   ```

4. **Launch the Application**:
   ```bash
   streamlit run app.py
   ```
5.**OPEN IN YOUR BROWSER**
  once the server starts,open:
   http://localhost:8501
The Email Spam Detection dashboard will be available locally in your browser for real-time spam analysis and prediction.
      
---

## 🧠 Machine Learning Pipeline

Linear Shield utilizes a classic, high-performance text classification pipeline:
1. **Lowercase Conversion**: Standardizes text to lowercase.
2. **HTML & URL Removal**: Strips out HTML elements and URLs using regular expressions to avoid noise.
3. **Punctuation & Number Removal**: Cleans digits and non-alphabetic characters.
4. **Tokenization**: Splits paragraphs into individual words.
5. **Stopword Filtering**: Removes common english grammatical terms (e.g., *the, and, of*) that don't carry risk context.
6. **Lemmatization**: Reduces words to their base dictionary forms (e.g., *suspends, suspending, suspended* → *suspend*).
7. **TF-IDF Vectorization**: Transforms the clean word tokens into a term frequency-inverse document frequency matrix.
8. **Multinomial Naive Bayes Classification**: Performs probabilistic classification to output a spam/ham probability and class prediction.
9. **How to Run the Project Locally**

1. Clone the Repository

git clone <repository-url>
cd emailspam

2. Install Dependencies

Install all required packages from the requirements file:

pip install -r requirements.txt

3. Train the Machine Learning Model

Run the training script to preprocess the dataset and generate the serialized model files (model.pkl and vectorizer.pkl):

python train_model.py

4. Launch the Application

Start the Streamlit web application:

streamlit run app.py

5. Open in Your Browser

Once the server starts, open:

http://localhost:8501

The Email Spam Detection dashboard will be available locally in your browser for real-time spam analysis and predictio
