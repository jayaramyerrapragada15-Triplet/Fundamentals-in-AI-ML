# 🚨 Spam Classifier — Live Prediction (Terminal)
**AI/ML Project | Jayaram Yerrapragada | 25BAI10286**

---

## What is this?

This is my semester project where I built a spam classifier that runs entirely in your terminal. You type a message, it tells you if it's spam or not — with confidence scores, model breakdowns, and spam keyword highlights. No GUI, no web app, just a clean terminal tool powered by 5 machine learning models working together.

The idea was simple: instead of training one model and hoping for the best, I used an **ensemble of 5 different classical ML algorithms** that vote together. Majority wins. This way even if one model gets it wrong, the others can correct it.

---

## Features

- 5 ML models trained and running in parallel (Naive Bayes, Logistic Regression, Decision Tree, Random Forest, SVM)
- Majority voting system — final verdict based on what most models agree on
- Confidence score shown for every prediction
- Top spam keywords extracted using TF-IDF
- Batch mode — classify multiple messages at once (manually or from a file)
- Feedback loop — if the prediction is wrong, you can correct it and it gets saved for future retraining
- Session history — view all messages classified in the current session
- Export results to CSV
- Models are saved to disk using `joblib` so retraining doesn't happen every time you run it
- Force retrain option if you want fresh models
- Nice colored terminal output using `colorama`

---

## Models Used

| Model | Why I used it |
|---|---|
| Naive Bayes | Great baseline for text classification, fast and simple |
| Logistic Regression | Good for binary classification with probability output |
| Decision Tree | Easy to interpret, useful for comparison |
| Random Forest | More powerful, reduces overfitting via ensemble |
| SVM (LinearSVC) | Strong margin-based classifier for text data |

All models use **TF-IDF** (Term Frequency-Inverse Document Frequency) to convert text into numbers before classification.

---

## Project Structure

```
spam-classifier/
│
├── live_prediction.py       # Main script — run this
├── feedback.csv             # Auto-created when you give feedback corrections
├── results.csv              # Auto-created when you export batch results
└── saved_models/
    ├── models.joblib        # Saved trained models
    └── vectorizer.joblib    # Saved TF-IDF vectorizer
```

---

## How to Run

### 1. Install dependencies

```bash
pip install scikit-learn numpy pandas joblib colorama
```

### 2. Run the script

```bash
python live_prediction.py
```

### 3. Or classify a single message directly from command line

```bash
python live_prediction.py --message "Congratulations! You've won a free iPhone!"
```

---

## Menu Options

When you run the script, you get a menu:

```
[1]  Classify a custom message
[2]  Run quick sample tests (6 examples)
[3]  Batch mode (classify multiple messages)
[4]  Exit
[5]  View session history
[R]  Force retrain models
```

---

## Dataset

I built the dataset manually with two main parts:

- **Curated examples** — real-style spam (phishing, prize scams, fake bank alerts, Indian-style scam messages) and ham (college group chat messages, friend texts, class notifications)
- **Synthetic augmentation** — programmatically generated 700 extra examples (350 spam + 350 ham) using templates with randomized values, so the model has more variety to learn from

Total dataset size is around **900+ labeled examples** before any feedback is added.

---

## How the Ensemble Works

```
Input message
     │
     ▼
TF-IDF Vectorizer (converts text → numbers)
     │
     ├──▶ Naive Bayes ──────────┐
     ├──▶ Logistic Regression ──┤
     ├──▶ Decision Tree ─────── ├──▶ Majority Vote ──▶ SPAM / HAM
     ├──▶ Random Forest ────────┤         +
     └──▶ SVM ─────────────────┘    Confidence Score
```

---

## Sample Output (what it looks like in terminal)

```
════════════════════════════════════════════════════════════════
📨  Message : "Win a FREE iPhone now! Click the link to claim your prize"
────────────────────────────────────────────────────────────────

  Model                        Prediction   Accuracy    F1-Score   Confidence   Bar
  ──────────────────────────────────────────────────────────────────────────────────
  Naive Bayes                  🚨 SPAM       95.1%       94.8%       98.0%    ██████████
  Logistic Regression          🚨 SPAM       96.2%       95.9%       97.5%    █████████░
  Decision Tree                🚨 SPAM       93.4%       93.0%       100.0%   ██████████
  Random Forest                🚨 SPAM       96.8%       96.5%       95.0%    █████████░
  SVM                          🚨 SPAM       96.5%       96.1%       99.2%    ██████████

📊  Voting Result : 5/5 models say SPAM
🔒  Confidence    : 100.0%

🚨  FINAL VERDICT :  S P A M  ⚠️
🔑  Top spam signals: free, win, click, iphone, prize
════════════════════════════════════════════════════════════════
```

---

## Code Documentation

The entire project lives in a single file — `live_prediction.py` — and is organized into clearly separated functional blocks, each with a docstring explaining what it does:

| Function | What it does |
|---|---|
| `train_all_models()` | Builds TF-IDF features, trains all 5 models, computes accuracy & F1 on test split |
| `get_models()` | Decides whether to load saved models or retrain from scratch |
| `predict_single()` | Runs all 5 models on one message, collects votes and confidence scores |
| `display_result()` | Prints the per-model breakdown table and final verdict to terminal |
| `get_top_spam_keywords()` | Extracts top TF-IDF keywords from a message to explain why it was flagged |
| `ask_feedback()` | Prompts user for correction and saves it to feedback.csv |
| `load_feedback()` / `save_feedback()` | Reads and writes corrected examples for future retraining |
| `build_extra_dataset()` | Generates 700 synthetic labeled examples using templates |
| `run_sample_tests()` | Runs 6 preset messages and reports how many were correctly classified |
| `import_messages_from_file()` | Loads messages from a .txt or .csv file for batch mode |
| `export_results_csv()` | Saves batch classification results to results.csv |
| `print_session_summary()` | Shows stats and top spam keywords when user exits |

Key documentation practices used throughout the code:
- Every function has a **docstring** describing its purpose, inputs, and return values
- Inline comments explain non-obvious logic (e.g. SVM sigmoid calibration, two-pass training strategy)
- Constants are defined at the top (`SPAM_LABEL`, `HAM_LABEL`, file paths) so nothing is hardcoded inside functions
- Session state variables (`session_history`, `session_spam_keywords`) are clearly declared and commented at the module level

---

## Requirements

```
Python 3.8+
scikit-learn
numpy
pandas
joblib
colorama
```

---

## Author

**Jayaram Yerrapragada**
Roll No: 25BAI10286
B.Tech Artificial Intelligence
