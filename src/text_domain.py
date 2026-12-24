"""
Miền Văn bản (NLP Adversarial Attacks & Defenses — Xu et al. 2020 Sec 7 & Slide 31):
- Mô hình: PyTorch MLP trên đặc trưng TF-IDF phân loại cảm xúc (Positive vs Negative).
- Tấn công rời rạc:
  1) Character-level (DeepWordBug-style): Tính Word Saliency trên margin logits -> hoán đổi / thay thế ký tự ở từ quan trọng nhất.
  2) Word-level (Synonym Substitution): Thay từ quan trọng bằng từ đồng nghĩa giữ nguyên ngữ nghĩa với con người.
- Phòng thủ đặc thù (Stage 4): Chuẩn hóa ký tự homoglyph + khôi phục chính tả theo từ điển (Edit-distance Recovery).
"""

import difflib
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F


POSITIVE_ADJS = [
    "brilliant", "excellent", "wonderful", "amazing", "fantastic",
    "outstanding", "inspiring", "heartwarming", "superb", "delightful",
    "captivating", "remarkable", "enjoyable", "touching", "impressive",
]
NEGATIVE_ADJS = [
    "terrible", "awful", "horrible", "boring", "disappointing",
    "dreadful", "pathetic", "tedious", "predictable", "frustrating",
    "unwatchable", "mediocre", "painful", "sloppy", "forgettable",
]
NEUTRAL_TEMPLATES_1 = [
    "{subj} is {adj} and kept me watching until the final credits.",
    "I watched {subj_low} last weekend and found the story {adj}.",
    "Honestly {subj_low} turned out to be {adj} from start to finish.",
    "Among recent releases, {subj_low} feels truly {adj} overall.",
    "My friends discussed {subj_low} and everyone agreed it was {adj}.",
]
NEUTRAL_TEMPLATES_2 = [
    "{subj} has {adj1} pacing and a {adj2} ending for the audience.",
    "For most viewers, {subj_low} offers {adj1} direction with {adj2} acting.",
    "Looking back at {subj_low}, the script was {adj1} and the tone felt {adj2}.",
    "In theaters yesterday, {subj_low} felt {adj1} with {adj2} dialogue throughout.",
]
SUBJECTS = [
    "This movie", "The film", "This drama", "The story", "This documentary",
    "The sequel", "This performance", "The series", "This thriller", "The adaptation",
]

# Từ đồng nghĩa ngữ nghĩa tương đương cho mắt người nhưng nằm ngoài phân phối huấn luyện
SYNONYM_MAP = {
    "brilliant": "splendid",
    "excellent": "stellar",
    "wonderful": "marvelous",
    "amazing": "astonishing",
    "fantastic": "fabulous",
    "outstanding": "exceptional",
    "inspiring": "uplifting",
    "heartwarming": "wholesome",
    "superb": "magnificent",
    "delightful": "pleasing",
    "captivating": "engrossing",
    "remarkable": "extraordinary",
    "enjoyable": "entertaining",
    "touching": "moving",
    "impressive": "admirable",
    "terrible": "atrocious",
    "awful": "abysmal",
    "horrible": "appalling",
    "boring": "monotonous",
    "disappointing": "underwhelming",
    "dreadful": "ghastly",
    "pathetic": "pitiful",
    "tedious": "tiresome",
    "predictable": "formulaic",
    "frustrating": "irritating",
    "unwatchable": "intolerable",
    "mediocre": "lackluster",
    "painful": "agonizing",
    "sloppy": "careless",
    "forgettable": "unmemorable",
}

HOMOGLYPH_TO_CHAR = {"0": "o", "1": "i", "3": "e", "@": "a", "5": "s", "$": "s", "!": "i"}
CHAR_TO_HOMOGLYPH = {"o": "0", "i": "1", "e": "3", "a": "@", "s": "5"}


def build_sentiment_dataset(seed: int = 42):
    """Tạo tập 240 câu đánh giá phim thực tế (1-2 từ khóa cảm xúc + ngữ cảnh trung tính)."""
    rng = np.random.default_rng(seed)
    texts, labels = [], []

    for cls_label, adj_pool in ((1, POSITIVE_ADJS), (0, NEGATIVE_ADJS)):
        for i in range(120):
            subj = SUBJECTS[i % len(SUBJECTS)]
            subj_low = subj[0].lower() + subj[1:]
            if i % 2 == 0:
                tpl = NEUTRAL_TEMPLATES_1[int(rng.integers(0, len(NEUTRAL_TEMPLATES_1)))]
                adj = adj_pool[int(rng.integers(0, len(adj_pool)))]
                texts.append(tpl.format(subj=subj, subj_low=subj_low, adj=adj))
            else:
                tpl = NEUTRAL_TEMPLATES_2[int(rng.integers(0, len(NEUTRAL_TEMPLATES_2)))]
                a1 = adj_pool[int(rng.integers(0, len(adj_pool)))]
                a2 = adj_pool[int(rng.integers(0, len(adj_pool)))]
                while a2 == a1:
                    a2 = adj_pool[int(rng.integers(0, len(adj_pool)))]
                texts.append(tpl.format(subj=subj, subj_low=subj_low, adj1=a1, adj2=a2))
            labels.append(cls_label)

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    return x_train, x_test, y_train, y_test


class NeuralTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


class TextSentimentSystem:
    """Bọc TfidfVectorizer + NeuralTextClassifier (PyTorch) kèm công cụ suy luận & tính saliency trên logits."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"[a-zA-Z0-9@!$']+")
        self.model = None
        self.vocab_words = []
        self.class_names = ("Negative", "Positive")

    def fit(self, x_train, y_train, epochs: int = 80, lr: float = 0.01):
        torch.manual_seed(self.seed)
        X_mat = self.vectorizer.fit_transform(x_train).toarray().astype(np.float32)
        self.vocab_words = sorted(self.vectorizer.vocabulary_.keys())

        self.model = NeuralTextClassifier(X_mat.shape[1], hidden_dim=64)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        x_t = torch.from_numpy(X_mat)
        y_t = torch.tensor(y_train, dtype=torch.long)

        self.model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(self.model(x_t), y_t)
            loss.backward()
            opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_logits(self, texts: list[str]) -> np.ndarray:
        self.model.eval()
        X_mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
        return self.model(torch.from_numpy(X_mat)).numpy()

    @torch.no_grad()
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        logits = torch.from_numpy(self.predict_logits(texts))
        return F.softmax(logits, dim=1).numpy()

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.predict_logits(texts).argmax(axis=1)

    def margin_score(self, text: str, true_label: int) -> float:
        logits = self.predict_logits([text])[0]
        return float(logits[true_label] - logits[1 - true_label])

    def word_saliency(self, text: str, true_label: int):
        """Tính độ quan trọng từng từ trên logit margin (không bị bão hòa như xác suất Softmax)."""
        tokens = re.findall(r"[A-Za-z0-9@!$']+|\W+", text)
        word_indices = [i for i, tok in enumerate(tokens) if re.fullmatch(r"[A-Za-z0-9@!$']+", tok)]
        base_margin = self.margin_score(text, true_label)

        saliencies = []
        for idx in word_indices:
            masked = tokens[:idx] + tokens[idx + 1:]
            m_masked = self.margin_score("".join(masked), true_label)
            saliencies.append((idx, tokens[idx], base_margin - m_masked))
        saliencies.sort(key=lambda item: item[2], reverse=True)
        return tokens, saliencies


def perturb_word_char_level(word: str, mode: str = "swap") -> str:
    """Biến đổi 1-2 ký tự ở mức DeepWordBug (swap / homoglyph / delete)."""
    if len(word) <= 3:
        return word + "x"
    if mode == "swap":
        mid = len(word) // 2
        return word[:mid - 1] + word[mid] + word[mid - 1] + word[mid + 1:]
    if mode == "homoglyph":
        chars = list(word)
        for idx in range(1, len(chars) - 1):
            low = chars[idx].lower()
            if low in CHAR_TO_HOMOGLYPH:
                chars[idx] = CHAR_TO_HOMOGLYPH[low]
                return "".join(chars)
        return perturb_word_char_level(word, mode="swap")
    mid = len(word) // 2
    return word[:mid] + word[mid + 1:]


def deepwordbug_attack(system: TextSentimentSystem, text: str, true_label: int, max_words: int = 3):
    """Tấn công mức ký tự (DeepWordBug-style — Xu et al. 2020 Sec 7.2.2).
    Chọn lần lượt các từ có logit-margin saliency cao nhất và chèn biến đổi ký tự nhỏ.
    """
    tokens, saliencies = system.word_saliency(text, true_label)
    cur_tokens = list(tokens)
    edits = []

    for idx, word, score in saliencies:
        if len(edits) >= max_words:
            break
        if score <= 0.05 or len(word) <= 3:
            continue
        best_tok = word
        best_margin = system.margin_score("".join(cur_tokens), true_label)
        for mode in ("swap", "homoglyph", "delete"):
            cand_w = perturb_word_char_level(word, mode=mode)
            trial = list(cur_tokens)
            trial[idx] = cand_w
            m = system.margin_score("".join(trial), true_label)
            if m < best_margin:
                best_margin = m
                best_tok = cand_w
        if best_tok != word:
            cur_tokens[idx] = best_tok
            edits.append((word, best_tok))
            if int(system.predict(["".join(cur_tokens)])[0]) != true_label:
                break

    return "".join(cur_tokens), edits


def synonym_word_attack(system: TextSentimentSystem, text: str, true_label: int, max_words: int = 3):
    """Tấn công mức từ (Word-level Synonym Substitution — Xu et al. 2020 Sec 7.2.2)."""
    tokens, saliencies = system.word_saliency(text, true_label)
    cur_tokens = list(tokens)
    edits = []

    for idx, word, score in saliencies:
        if len(edits) >= max_words:
            break
        low = word.lower()
        if score <= 0.05 or low not in SYNONYM_MAP:
            continue
        syn = SYNONYM_MAP[low]
        if word[0].isupper():
            syn = syn.capitalize()
        cur_tokens[idx] = syn
        edits.append((word, syn))
        if int(system.predict(["".join(cur_tokens)])[0]) != true_label:
            break

    return "".join(cur_tokens), edits


def normalize_text_defense(text: str, vocab_words: list[str]) -> str:
    """Stage 4 NLP Defense: Chuẩn hóa ký tự homoglyph + khôi phục chính tả theo từ điển (Edit-Distance Recovery)."""
    vocab_set = set(vocab_words)
    tokens = re.findall(r"[A-Za-z0-9@!$']+|\W+", text)
    restored = []
    for tok in tokens:
        if not re.fullmatch(r"[A-Za-z0-9@!$']+", tok):
            restored.append(tok)
            continue
        low = tok.lower()
        if low in vocab_set:
            restored.append(tok)
            continue
        de_leet = "".join(HOMOGLYPH_TO_CHAR.get(ch, ch) for ch in low)
        if de_leet in vocab_set:
            restored.append(de_leet.capitalize() if tok[0].isupper() else de_leet)
            continue
        matches = difflib.get_close_matches(de_leet, vocab_words, n=1, cutoff=0.72)
        if matches:
            m = matches[0]
            restored.append(m.capitalize() if tok[0].isupper() else m)
        else:
            restored.append(tok)
    return "".join(restored)


def char_edit_distance(a: str, b: str) -> int:
    """Khoảng cách Levenshtein ở mức ký tự (đo mức độ khó nhận biết trong miền văn bản)."""
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]
