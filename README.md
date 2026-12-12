# Disaster Tweet Classification (NLP)

A text classifier that decides whether a tweet describes a **real disaster** (earthquake, wildfire, flood, crash...) or is just using disaster words in another sense ("the concert was fire"). Built with TF-IDF features and Logistic Regression in scikit-learn.

## Dataset

Kaggle competition **"Natural Language Processing with Disaster Tweets"**: https://www.kaggle.com/competitions/nlp-getting-started

| File | Rows | Columns |
| --- | --- | --- |
| `train.csv` | 7,613 | `id`, `keyword`, `location`, `text`, `target` |
| `test.csv` | 3,263 | `id`, `keyword`, `location`, `text` |

`target` is 1 for a real disaster tweet and 0 otherwise. The training set is slightly imbalanced: 4,342 non-disaster (57%) and 3,271 disaster (43%).

The two CSV files are **not** in this repo (Kaggle data is not redistributed here). Download them from the competition's *Data* tab and put `train.csv` and `test.csv` next to the notebook before running it.

## Model

Two models, both trained on the same cleaned text (lowercased, URLs, @mentions, `#` symbols, punctuation and digits removed):

1. **Baseline** - `TfidfVectorizer(max_features=5000)` + `LogisticRegression(max_iter=1000)`
2. **Final model** (`improved_model.pkl`) - `TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000, class_weight="balanced")`

The final model uses unigrams and bigrams and class balancing. There is no deep learning or transformer model here.

## Results

Evaluated on a 20% hold-out split of `train.csv` (`train_test_split(..., test_size=0.2, random_state=42)`, 1,523 tweets):

| Model | Accuracy | F1 (disaster class) | Recall (disaster class) |
| --- | --- | --- | --- |
| Baseline LR | 0.81 | 0.75 | 0.69 |
| Final (balanced LR) | 0.78 | 0.75 | 0.74 |

The final model gives up about 3 points of accuracy for a 5-point gain in recall on disaster tweets, which matters more when the cost of missing a real disaster is high.

Cross-check: 5-fold stratified cross-validation (shuffled, `random_state=42`) on the full training set gives a mean accuracy of **0.80**, so the ~0.78-0.81 range is stable rather than a lucky split.

Confusion matrix for the final model on the hold-out split (actual x predicted):

```
[[713 161]
 [168 481]]
```

## How to run

```bash
pip install -r requirements.txt

# 1. Get the data: download train.csv and test.csv from Kaggle into this folder.
# 2. Train and evaluate:
jupyter notebook disaster-tweet-classification.ipynb   # run all cells
# This rewrites improved_model.pkl and improved_vectorizer.pkl.
# 3. Try the app:
streamlit run app.py
```

`app.py` is a small Streamlit demo: paste a tweet, get the predicted class, the probability for each class, and the cleaned text the model actually saw.

## Files

```
disaster-tweet-classification.ipynb   # EDA, cleaning, TF-IDF, training, evaluation, saving the model
app.py                                # Streamlit demo for single-tweet predictions
improved_model.pkl                    # trained LogisticRegression (saved with scikit-learn 1.6.1)
improved_vectorizer.pkl               # matching TF-IDF vectorizer (10k features, 1-2 grams)
requirements.txt
.gitignore
```

## Notes and limitations

- `keyword` and `location` columns are loaded and explored in the EDA but are not used as model features; only `text` is used.
- Cleaning keeps ASCII letters only, so tweets written in other scripts lose their content. The dataset is overwhelmingly English.
- `improved_model.pkl` was pickled with scikit-learn 1.6.1. Unpickling with a much newer version may warn or fail; rerun the notebook to regenerate the files in that case.
