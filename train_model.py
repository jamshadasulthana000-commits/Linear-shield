import os
import re
import json
import random
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Try to import and download NLTK data
NLTK_AVAILABLE = False
try:
    import nltk
    # Set custom download path in the workspace to avoid permission issues
    nltk_data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'nltk_data'))
    os.makedirs(nltk_data_path, exist_ok=True)
    nltk.data.path.append(nltk_data_path)
    
    # Download packages silently
    nltk.download('punkt', download_dir=nltk_data_path, quiet=True)
    nltk.download('stopwords', download_dir=nltk_data_path, quiet=True)
    nltk.download('wordnet', download_dir=nltk_data_path, quiet=True)
    nltk.download('omw-1.4', download_dir=nltk_data_path, quiet=True)
    
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    
    # Ensure they are loaded
    stop_words_set = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    NLTK_AVAILABLE = True
    print("[INFO] NLTK resources initialized successfully.")
except Exception as e:
    print(f"[WARNING] NLTK initialization failed: {e}. Using regex/hardcoded fallbacks.")
    NLTK_AVAILABLE = False

# Hardcoded fallback list of stopwords if NLTK is not available
FALLBACK_STOPWORDS = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
])

def clean_text(text, return_steps=False):
    """
    Cleans raw text applying: lowercasing, HTML/URL removal, punctuation/number removal,
    tokenization, stopword filtering, and lemmatization.
    Optionally returns intermediate steps for explainability.
    """
    steps = {}
    
    # 1. Raw Text
    steps['raw'] = text
    
    # 2. Lowercase, Remove HTML & URLs
    text_lower = text.lower()
    text_no_url = re.sub(r'https?://\S+|www\.\S+', '', text_lower)
    text_no_html = re.sub(r'<.*?>', '', text_no_url)
    steps['normalized'] = text_no_html
    
    # 3. Remove Punctuation & Numbers (keep words)
    text_no_punct_num = re.sub(r'[^a-zA-Z\s]', ' ', text_no_html)
    steps['cleaned'] = text_no_punct_num
    
    # 4. Tokenization
    if NLTK_AVAILABLE:
        try:
            tokens = word_tokenize(text_no_punct_num)
        except Exception:
            tokens = [w for w in text_no_punct_num.split() if w]
    else:
        tokens = [w for w in text_no_punct_num.split() if w]
    steps['tokenized'] = tokens
    
    # 5. Stopword Filtering
    stopwords_set = stop_words_set if NLTK_AVAILABLE else FALLBACK_STOPWORDS
    tokens_no_stop = [w for w in tokens if w not in stopwords_set]
    steps['stopword_removed'] = tokens_no_stop
    
    # 6. Lemmatization
    if NLTK_AVAILABLE:
        try:
            tokens_lemmatized = [lemmatizer.lemmatize(w) for w in tokens_no_stop]
        except Exception:
            tokens_lemmatized = tokens_no_stop # Fallback
    else:
        # Extremely basic fallback suffix stemming
        tokens_lemmatized = []
        for w in tokens_no_stop:
            if len(w) > 4 and w.endswith('ing'):
                tokens_lemmatized.append(w[:-3])
            elif len(w) > 4 and w.endswith('ed'):
                tokens_lemmatized.append(w[:-2])
            elif len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
                tokens_lemmatized.append(w[:-1])
            else:
                tokens_lemmatized.append(w)
    steps['lemmatized'] = tokens_lemmatized
    
    final_text = " ".join(tokens_lemmatized)
    
    if return_steps:
        return final_text, steps
    return final_text


def generate_synthetic_dataset():
    """Generates a dataset of 1000 realistic ham and spam emails."""
    print("[INFO] Generating synthetic dataset of 1000 emails...")
    
    # Names, companies, amounts, variables for randomization
    names = ["Alex", "Sarah", "Michael", "Emily", "David", "Jessica", "Robert", "Ashley", "William", "Amanda"]
    companies = ["Linear Corp", "Stripe", "Vercel", "Retool", "Supabase", "Figma", "OpenAI", "Anthropic", "Slack"]
    domains = ["linear.app", "stripe.com", "vercel.app", "retool.com", "supabase.io", "figma.com", "slack.com"]
    crypto_names = ["Bitcoin", "Ethereum", "Solana", "USDT", "Ripple", "Dogecoin"]
    banks = ["Chase Bank", "Bank of America", "Wells Fargo", "PayPal", "Revolut", "Wise"]
    subjects_ham = [
        "Weekly Team Sync Notes",
        "Project Status Update & Next Steps",
        "Code Review Request: Feed components refactor",
        "Quick question about the design specs",
        "Let's grab lunch/coffee tomorrow?",
        "Jira: Issue [DEV-{num}] assigned to you",
        "GitHub: Pull request #{num} approved",
        "Vercel: Deployment successful for project {company}",
        "Stripe: Your monthly invoice for {company}",
        "Personal recommendations: {book} book",
        "Re: Discussion on Q3 roadmap goals",
        "Interview scheduling: {name} from {company}",
        "AWS billing notification for account #{num}",
        "Important security update for your {company} account",
        "Subscription renewal confirmation"
    ]
    
    bodies_ham = [
        "Hi Team,\n\nHere are the notes from our sync today. We discussed the roadmap for next sprint and agreed to prioritize developer experience improvements. Let me know if you have any questions.\n\nBest,\n{name}",
        "Hey {name},\n\nCan you take a look at the pull request I opened? It addresses the layout bugs in the analytics panel. Let me know if the changes make sense.\n\nThanks,\n{sender}",
        "Hi,\n\nYour deployment for project {company} is now live! You can view it here: https://{company_slug}.vercel.app. Build logs are available in your dashboard.\n\nCheers,\nSupport Team",
        "Hey there,\n\nAre you free to meet tomorrow at {time} to go over the feedback on the design system docs? Let me know and I will send an invite.\n\nBest,\n{sender}",
        "Hello,\n\nThis is a friendly reminder that your subscription with {company} will renew on {date}. Your card ending in {num} will be charged ${amount}. No action is required.\n\nThank you,\nBilling Team",
        "Hi {name},\n\nThanks for applying for the Senior Software Engineer position at {company}. We loved your profile and would like to schedule a 30-minute introductory call. Please let us know your availability.\n\nRegards,\nRecruiting Team",
        "Hey,\n\nI just finished reading '{book}' and immediately thought of you. It has some excellent sections on software architecture and design patterns. Let me know what you think if you read it!\n\nBest,\n{sender}",
        "Dear customer,\n\nWe detected a login to your {company} account from a new IP address: {ip}. If this was you, no action is needed. If you do not recognize this, please update your credentials immediately.\n\nSecurity Team",
        "Hi {name},\n\nHere is the updated budget and projection draft for Q3. We need to submit this to leadership by Thursday morning. Please review the numbers when you get a chance.\n\nThanks,\n{sender}",
        "Hi {name},\n\nJust wanted to confirm our plans for coffee tomorrow at the usual place. Looking forward to catching up!\n\nCheers,\n{sender}"
    ]
    
    subjects_spam = [
        "URGENT: Your account is suspended - Verify now!",
        "Double your crypto portfolio overnight! {crypto} alert!",
        "Verify your {bank} credentials within 24 hours",
        "Congratulations! You won a ${amount} Amazon Gift Card!",
        "Invoice {num} past due - immediate payment required",
        "Make ${amount}/day working from home - No experience needed!",
        "Low-cost prescription medications - Viagra, Cialis, Xanax online",
        "Claim your inheritance from the estate of {name}",
        "Your PayPal account security warning - Suspicious activity detected",
        "Exclusive offer: Get 90% off all designer replica watches",
        "Re: Final warning regarding your pending tax refund",
        "Get rich quick with this hidden stock market loophole!",
        "Enlarge your member size naturally - proven medical formula",
        "Free cash rewards program - verify your email today",
        "Urgent business proposal: partnership request"
    ]
    
    bodies_spam = [
        "Dear Customer,\n\nWe detected unauthorized login attempts to your {bank} account. For your security, we have temporarily restricted access. To unlock your account, click the link below to verify your details immediately: http://verify-{bank_slug}-auth.com/login.\n\nFailure to do so will result in permanent suspension.",
        "CONGRATULATIONS!\n\nYour email address has been selected as the grand prize winner of a ${amount} cash reward or gift card! To claim your reward, click here to submit your bank credentials and home address: http://claim-your-prize-{num}.com/giftcard.\n\nAct fast before the reward expires!",
        "Hello Friend,\n\nDo you want to become rich? Invest in {crypto} now! Our AI bot guarantees a return of {num}% within 7 days. Hundreds of people are already making ${amount} daily. Send your digital coins to our wallet at {wallet} and start earning passive income today!",
        "Dear customer,\n\nPlease find attached Invoice #{num} for the services rendered last month. The balance of ${amount} is past due and must be settled immediately to avoid legal actions. Please download and review the invoice details: http://invoice-viewer-secure-{num}.zip.\n\nRegards,\nBilling Department",
        "ATTENTION:\n\nBuy high quality generic pharmaceuticals online at the lowest prices on the web! No prescription required! fast delivery to your door. We sell Viagra, Cialis, Levitra, Xanax and more. Click here to get 80% off your first order: http://cheap-meds-discount.com.",
        "Dear {name},\n\nI am the personal attorney of the late estate holder who left behind an inheritance of ${amount} million dollars. Since there are no heirs, I am contacting you to help transfer the funds to your bank account in exchange for a 30% commission. Please reply with your full details and bank routing number immediately.",
        "Dear PayPal user,\n\nWe detected suspicious activity on your credit card. To confirm your identity and secure your funds, please upload a photo of your government ID and verify your social security number here: http://paypal-resolution-center-login.com.\n\nThank you,\nPayPal Security Team",
        "Get a university degree in just 10 days! No classes, no exams, no study! Bachelor, Master, PhD degrees available in any major. Fully verified and legal. Boost your resume and get a high paying job now. Apply today: http://fast-degrees-online.com.",
        "Hi,\n\nMake money fast! Learn how to earn ${amount} every single day working from the comfort of your home. All you need is a computer and 1 hour of free time. This is 100% legal and risk-free. Register today and get a $100 signup bonus: http://get-rich-now-fast.net.",
        "Urgent Notice:\n\nYour package delivery has failed because of an incorrect shipping address. To update your address and reschedule delivery, you must pay a fee of ${amount} using your credit card here: http://usps-tracking-package-update.com.\n\nFailure to complete payment within 24 hours will result in returning the package to sender."
    ]
    
    # Pre-populate lists to create exactly 1000 items
    dataset = []
    
    # 500 Ham Emails
    for i in range(500):
        name = random.choice(names)
        sender = random.choice(names)
        while sender == name:
            sender = random.choice(names)
        company = random.choice(companies)
        company_slug = company.lower().replace(" ", "")
        book = random.choice(["Clean Code", "Designing Data-Intensive Applications", "The Pragmatic Programmer", "Refactoring"])
        num = random.randint(100, 9999)
        amount = random.randint(10, 500)
        time = f"{random.randint(9, 17)}:00"
        date = f"2026-07-{random.randint(1, 30):02d}"
        ip = f"{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
        
        subj = random.choice(subjects_ham).format(name=name, company=company, num=num, book=book)
        body = random.choice(bodies_ham).format(name=name, sender=sender, company=company, company_slug=company_slug, num=num, amount=amount, time=time, date=date, book=book, ip=ip)
        
        text = f"Subject: {subj}\n\n{body}"
        dataset.append({'text': text, 'label': 0})
        
    # 500 Spam Emails
    for i in range(500):
        name = random.choice(names)
        bank = random.choice(banks)
        bank_slug = bank.lower().replace(" ", "")
        crypto = random.choice(crypto_names)
        num = random.randint(100, 99999)
        amount = random.randint(500, 5000000)
        wallet = "0x" + "".join(random.choices("0123456789abcdef", k=40))
        
        subj = random.choice(subjects_spam).format(bank=bank, crypto=crypto, amount=f"{amount:,}", num=num, name=name)
        body = random.choice(bodies_spam).format(name=name, bank=bank, bank_slug=bank_slug, crypto=crypto, num=num, amount=f"{amount:,}", wallet=wallet)
        
        text = f"Subject: {subj}\n\n{body}"
        dataset.append({'text': text, 'label': 1})
        
    # Shuffle dataset
    random.shuffle(dataset)
    
    # Save to CSV
    os.makedirs('dataset', exist_ok=True)
    df = pd.DataFrame(dataset)
    df.to_csv('dataset/emails.csv', index=False)
    print(f"[INFO] Synthetic dataset successfully saved to 'dataset/emails.csv' ({len(df)} samples).")
    return df


def train_model(max_features=5000, alpha=0.1):
    """
    Trains the vectorizer and Naive Bayes model.
    Saves models and metrics.
    """
    print(f"[INFO] Initializing training pipeline (max_features={max_features}, alpha={alpha})...")
    
    # Ensure dataset exists
    if not os.path.exists('dataset/emails.csv'):
        df = generate_synthetic_dataset()
    else:
        df = pd.read_csv('dataset/emails.csv')
        print(f"[INFO] Loaded existing dataset with {len(df)} samples.")
        
    # Clean text column
    print("[INFO] Cleaning text dataset...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Naive Bayes model
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train_vec, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_vec)
    y_pred_proba = model.predict_proba(X_test_vec)[:, 1]
    
    # Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    cm = confusion_matrix(y_test, y_pred)
    
    # Create metrics output
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist(),  # List of lists [[tn, fp], [fn, tp]]
        'max_features': int(max_features),
        'alpha': float(alpha),
        'test_size': len(y_test),
        'train_size': len(y_train),
        'test_predictions': [
            {'true': int(t), 'pred': int(p), 'prob': float(pr)} 
            for t, p, pr in zip(y_test, y_pred, y_pred_proba)
        ]
    }
    
    # Save model and vectorizer
    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"[SUCCESS] Training complete. Metrics saved: Accuracy={accuracy:.4f}, F1={f1:.4f}.")
    return metrics

if __name__ == "__main__":
    # Generate and train model with default config
    train_model()
