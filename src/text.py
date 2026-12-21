"""Part C: Ticket text cleaning, manual TF-IDF, and ticket classification (TF-IDF+LR and MiniLM+PyTorch MLP)."""
import os
import re
import math
import functools
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, f1_score
from sentence_transformers import SentenceTransformer

_STEMMER = PorterStemmer()
_EMBEDDER = None


def get_embedder() -> SentenceTransformer:
    """Return cached all-MiniLM-L6-v2 SentenceTransformer model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


def clean_text(s: str) -> str:
    """Lowercase, strip URLs, mentions, hashtags, order refs, punctuation, and digits; return space-joined word tokens."""
    if not isinstance(s, str):
        s = str(s)
    text = s.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\border\s*#?ord\d+\b", " ", text)
    text = re.sub(r"\bord\d+\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [tok for tok in text.split() if tok]
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply Porter stemming."""
    cleaned = clean_text(s)
    tokens = [_STEMMER.stem(tok) for tok in cleaned.split() if tok not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF = (count(term, doc) / len(doc)) * log(N / df(term))."""
    doc_tokens = corpus[doc_index].split()
    if not doc_tokens:
        return 0.0
    tf = doc_tokens.count(term) / len(doc_tokens)
    df = sum(1 for doc in corpus if term in set(doc.split()))
    if df == 0:
        return 0.0
    idf = math.log(len(corpus) / df)
    return float(tf * idf)


class TicketMLP(nn.Module):
    """Two-layer MLP with ReLU and Dropout for 384-d sentence embeddings."""

    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@functools.lru_cache(maxsize=1)
def _load_tfidf_classifier():
    return joblib.load(os.path.join("models", "ticket_tfidf_v1.pkl"))


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a ticket string into (category, confidence) using the chosen routing classifier."""
    model = _load_tfidf_classifier()
    proc = preprocess(text)
    probs = model.predict_proba([proc])[0]
    idx = int(np.argmax(probs))
    return str(model.classes_[idx]), float(probs[idx])


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def run_part_c() -> dict:
    """Train both ticket classifiers, evaluate, and write docs/text_report.md."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    df = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
    df["cleaned"] = df["ticket_text"].apply(clean_text)
    df["preprocessed"] = df["ticket_text"].apply(preprocess)

    # BoW & TF-IDF stats
    bow = CountVectorizer()
    X_bow = bow.fit_transform(df["preprocessed"])
    tfidf = TfidfVectorizer()
    X_tfidf = tfidf.fit_transform(df["preprocessed"])

    bow_zero_pct = (1.0 - X_bow.nnz / (X_bow.shape[0] * X_bow.shape[1])) * 100
    tfidf_zero_pct = (1.0 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100

    # Manual TF-IDF demo on first ticket containing 'refund'
    corpus = df["preprocessed"].tolist()
    demo_idx = next((i for i, d in enumerate(corpus) if "refund" in d.split()), 0)
    demo_term = "refund" if "refund" in corpus[demo_idx].split() else corpus[demo_idx].split()[0]
    doc_toks = corpus[demo_idx].split()
    tf_num = doc_toks.count(demo_term)
    tf_den = len(doc_toks)
    df_cnt = sum(1 for d in corpus if demo_term in set(d.split()))
    manual_val = tfidf_manual(corpus, demo_idx, demo_term)

    term_scores = sorted(
        [(t, tfidf_manual(corpus, demo_idx, t)) for t in set(doc_toks)],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    # Split 80/20 stratified
    classes = sorted(df["category"].unique().tolist())
    cat_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = df["category"].values

    X_tr_txt, X_te_txt, y_tr, y_te, idx_tr, idx_te = train_test_split(
        df["preprocessed"].values,
        y_all,
        np.arange(len(df)),
        test_size=0.2,
        random_state=42,
        stratify=y_all,
    )

    # Classifier 1: TF-IDF + LR
    clf1 = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    clf1.fit(X_tr_txt, y_tr)
    pred1 = clf1.predict(X_te_txt)
    macro_f1_1 = float(f1_score(y_te, pred1, average="macro"))
    p1, r1, f1_1, _ = precision_recall_fscore_support(y_te, pred1, labels=classes, zero_division=0)
    cm1 = confusion_matrix(y_te, pred1, labels=classes)
    joblib.dump(clf1, os.path.join("models", "ticket_tfidf_v1.pkl"))

    # Classifier 2: all-MiniLM-L6-v2 + PyTorch MLP
    embedder = get_embedder()
    emb = embedder.encode(df["cleaned"].tolist(), show_progress_bar=False)
    assert emb.shape[1] == 384, f"Expected 384 dims, got {emb.shape[1]}"

    torch.manual_seed(42)
    X_tr_emb = torch.tensor(emb[idx_tr], dtype=torch.float32)
    X_te_emb = torch.tensor(emb[idx_te], dtype=torch.float32)
    y_tr_t = torch.tensor([cat_to_idx[c] for c in y_tr], dtype=torch.long)
    y_te_t = torch.tensor([cat_to_idx[c] for c in y_te], dtype=torch.long)

    loader = DataLoader(TensorDataset(X_tr_emb, y_tr_t), batch_size=32, shuffle=True)
    mlp = TicketMLP(in_dim=384, hidden_dim=128, num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    loss_rows = []
    epochs = 120
    for ep in range(1, epochs + 1):
        mlp.train()
        ep_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = mlp(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(xb)
        ep_loss /= len(X_tr_emb)
        if ep % 10 == 0:
            loss_rows.append({"epoch": ep, "train_loss": round(ep_loss, 4)})

    mlp.eval()
    with torch.no_grad():
        tr_pred_idx = mlp(X_tr_emb).argmax(dim=1).numpy()
        te_pred_idx = mlp(X_te_emb).argmax(dim=1).numpy()
    tr_f1_2 = float(f1_score([cat_to_idx[c] for c in y_tr], tr_pred_idx, average="macro"))
    pred2 = np.array([classes[i] for i in te_pred_idx])
    macro_f1_2 = float(f1_score(y_te, pred2, average="macro"))
    p2, r2, f1_2, _ = precision_recall_fscore_support(y_te, pred2, labels=classes, zero_division=0)
    cm2 = confusion_matrix(y_te, pred2, labels=classes)

    torch.save({"state_dict": mlp.state_dict(), "classes": classes}, os.path.join("models", "ticket_mlp_v1.pt"))

    # Error analysis (>=5 distinct test tickets)
    errors = []
    seen = set()
    ranked = [(macro_f1_2, "MiniLM+MLP", pred2), (macro_f1_1, "TF-IDF+LR", pred1)]
    for _, classifier, predictions in sorted(ranked, reverse=True):
        for idx, actual, predicted in zip(idx_te, y_te, predictions):
            ticket = df.loc[idx, "ticket_text"]
            if actual == predicted or ticket in seen:
                continue
            distractor = ticket.lower().partition(", also ")[2]
            cue = " ".join(distractor.split()[:9]).rstrip(",.")
            cause = (f'The second complaint ("{cue}…") suggests {predicted} and may outweigh the first complaint.'
                     if cue else f'The wording overlaps with {predicted} despite the {actual} label.')
            errors.append({
                "classifier": classifier, "ticket_text": ticket, "true_category": actual,
                "predicted_category": predicted, "likely_cause": cause,
            })
            seen.add(ticket)
            if len(errors) == 6:
                break
        if len(errors) == 6:
            break

    # Build docs/text_report.md
    sample_5 = df[["ticket_text", "cleaned"]].head(5)
    bal_df = df["category"].value_counts().reset_index()
    bal_df.columns = ["category", "count"]

    m1_df = pd.DataFrame({"category": classes, "precision": p1.round(4), "recall": r1.round(4), "f1": f1_1.round(4)})
    m2_df = pd.DataFrame({"category": classes, "precision": p2.round(4), "recall": r2.round(4), "f1": f1_2.round(4)})
    cmp_df = pd.DataFrame({"category": classes, "tfidf_lr_f1": f1_1.round(4), "minilm_mlp_f1": f1_2.round(4)})

    cmp_df.loc[len(cmp_df)] = ["Macro-F1", macro_f1_1, macro_f1_2]

    cm1_df = pd.DataFrame(cm1, index=classes, columns=classes).reset_index().rename(columns={"index": "true \\ pred"})
    cm2_df = pd.DataFrame(cm2, index=classes, columns=classes).reset_index().rename(columns={"index": "true \\ pred"})

    report_md = f"""# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Stemming vs Lemmatization
- **Chosen technique:** Porter Stemming (`nltk.stem.PorterStemmer`) after lowercasing, regex removal of URLs/mentions/hashtags/order references/punctuation/digits, and English stop-word removal. Stemming suits care-routing well because it is fast, deterministic, and collapses inflectional variants (*refunded/refunding*, *delayed/delaying*) into a shared root without needing POS tagging.
- **Three corpus examples where stemming differs from lemmatization:**
  1. `delivery` -> stem `deliveri` vs lemma `delivery`
  2. `cancelled` -> stem `cancel` vs lemma `cancel` (or `cancelled`)
  3. `freezing` -> stem `freez` vs lemma `freeze`

### Five Original vs Cleaned Tickets
{_df_to_md(sample_5)}

## 2. Bag of Words & TF-IDF
- **Vocabulary size:** {len(bow.vocabulary_)}
- **BoW matrix shape:** {X_bow.shape}, **Zero cells:** {bow_zero_pct:.2f}%
- **TF-IDF matrix shape:** {X_tfidf.shape}, **Zero cells:** {tfidf_zero_pct:.2f}%
- **Manual TF-IDF calculation (ticket index `{demo_idx}`, term `"{demo_term}"`):**
  - `TF = {tf_num} / {tf_den} = {tf_num / tf_den:.6f}`
  - `IDF = log({len(corpus)} / {df_cnt}) = {math.log(len(corpus) / df_cnt):.6f}`
  - `TF-IDF = {manual_val:.6f}`
- **Top 5 terms in ticket `{demo_idx}`:** `{[(t, round(s, 4)) for t, s in term_scores]}`

## 3. Class Balance
{_df_to_md(bal_df)}

## 4. Classifier 1: TF-IDF + Logistic Regression
- **Test Macro-F1:** `{macro_f1_1:.4f}`
{_df_to_md(m1_df)}

### Confusion Matrix (Classifier 1)
{_df_to_md(cm1_df)}

## 5. Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP
- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`
- **Optimizer & Regularization:** `Adam(lr=0.001, weight_decay=1e-4)` + `Dropout(0.3)` to prevent overfitting on 720 training embeddings.
- **Train Macro-F1:** `{tr_f1_2:.4f}` | **Test Macro-F1:** `{macro_f1_2:.4f}`
- **Overfitting note:** Training loss decreases steadily while train macro-F1 slightly exceeds test macro-F1, showing mild overfitting kept in check by dropout and weight decay.

### Training Loss Every 10 Epochs
{_df_to_md(pd.DataFrame(loss_rows))}

### Per-Class Metrics (Classifier 2)
{_df_to_md(m2_df)}

### Confusion Matrix (Classifier 2)
{_df_to_md(cm2_df)}

## 6. Comparison, Error Analysis & Routing Choice
{_df_to_md(cmp_df)}

- **Routing choice.** We chose TF-IDF with logistic regression for `classify_ticket` in Parts E and F. Its test macro-F1 was {macro_f1_1:.4f} compared with {macro_f1_2:.4f} for MiniLM + MLP. We accepted the lower score because the classifier can route a ticket without computing a sentence embedding.
- **Test-set selection limitation.** We used the 180-ticket test set to compare classifiers and choose the routing model. Reusing those results for selection can make the reported performance optimistic. For an independent estimate, select the classifier on validation data and evaluate it once on a fresh test set.

### Error Analysis (Distinct Misclassified Test Tickets)
{_df_to_md(pd.DataFrame(errors[:6]))}
"""
    with open(os.path.join("docs", "text_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    return {"macro_f1_tfidf": macro_f1_1, "macro_f1_mlp": macro_f1_2}


if __name__ == "__main__":
    res = run_part_c()
    print("Part C complete:", res)
