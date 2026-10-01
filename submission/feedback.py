"""
submission/feedback.py -- THE REQUIRED COMPETITION ENTRYPOINT (v4).

Exposes exactly prepare(corpus_path), score_candidates(query,
candidate_doc_ids, k) and relevance_model_feedback(query,
pseudo_relevant_doc_ids, candidate_doc_ids, k).

Document model -- two-stage smoothing (Zhai & Lafferty, 2002):
    p(w|d) = (1 - lam) * (c(w,d) + mu * p(w|C)) / (|d| + mu) + lam * p(w|C)
    (lam = 0 -> Dirichlet, mu = 0 -> Jelinek-Mercer). v2: Dirichlet, mu = 250.

Tokenisation (submission/text_utils.py, ported from Assignment 1): Snowball
stemming, hyphen-compound tokens (covid19, sarscov2), SMART stopwords
removed from the query and from the expansion vocabulary.

Feedback (Lavrenko & Croft, 2001), estimated ONLY from
pseudo_relevant_doc_ids, then used to rerank candidate_doc_ids:
    RM1: P(w|R) ∝ Σ_D P(w|D) P(Q|D)
    RM2: P(w|R) ∝ P(w) Π_q Σ_D P(q|D) P(D|w)
    RM3: P(w|θ') = RM3_LAMBDA * P_ML(w|Q) + (1 - RM3_LAMBDA) * P(w|R)
Reranking: score(D) = Σ_w P(w|θ') log p(w|D)  (rank-equivalent to -KL).

v3 -- bigram document model, Jelinek-Mercer interpolated with the smoothed
unigram model M_d^(1) (the two-stage model above):
    P(w_i | w_{i-1}, M_d) = (1-BIGRAM_LAMBDA) P_MLE(w_i | w_{i-1}, d) + BIGRAM_LAMBDA P(w_i | M_d^(1))
Used for the ordered original query only:
    score_candidates:  score(D) = Σ_i log P(q_i | q_{i-1}, M_d)
    RM3 rerank:        score(D) = RM3_LAMBDA/|Q| Σ_i log P(q_i | q_{i-1}, M_d)
                                + (1-RM3_LAMBDA) Σ_w P(w|R) log p(w|D)
(the query half of the RM3 cross-entropy is RM3_LAMBDA log P(Q|D)/|Q|; the
expansion terms have no order and stay unigram). Doc bigrams are taken over
the stopword-filtered stream, like the query. BIGRAM_LAMBDA = 1 gives v2.

v4 -- TopRM3-L seed-document weights (Chen et al., Math. Probl. Eng. 2022):
RM1's P(D|Q) is replaced by a topic-based reliability P_T(D|F):
    P(z|D)      LDA topic vectors of the feedback docs (collapsed Gibbs, fit per call)
    TS(D)       = (1/3) Σ_{i=1..3} cos(P(z|D), P(z|D_i));  the top-3 docs get TS = 1
    P_T(D|F)    = TS(D) / Σ_D' TS(D')
    P_T(w|R)    ∝ Σ_D P(w|D) P_T(D|F)
LDA: stopwords removed, vocabulary = terms in >= 2 feedback docs, K = 10,
alpha = 0.1, beta = 0.01, up to 100 sweeps, RNG seeded by crc32 of the
feedback doc ids (deterministic, call-order independent). Work is capped by
token count (per-doc token cap, sweeps scaled to <= 300k token updates) so a
call stays well inside the 5 s budget for long documents or large seed sets.

Settings chosen on dev data: see experiments/experiment.md (E4, E6, S2, E9, S3, E10, S4).
"""
import math
import random
import zlib
from collections import Counter
from typing import Dict, List, Optional, Tuple

from submission.corpus_utils import load_corpus
from submission.text_utils import SMART_STOPWORDS, raw_tokens, stem

# --- Tokenisation (read in prepare(); changing these requires prepare() again) --
STEM = True              # Snowball/Porter2 stemming (A1)
HYPHEN_JOIN = True       # extra "covid19"/"sarscov2" compound tokens (A1)
INDEX_STOPWORDS = False  # drop stopwords from docs AND query at tokenisation (A1 style)
STOPLIST = "smart"       # "small" (built-in) | "smart" (571-word SMART list, A1)

# --- Document smoothing (two-stage) -----------------------------------------
SMOOTH_MU = 250.0       # Dirichlet prior mass
SMOOTH_LAMBDA = 0.0     # JM interpolation weight on p(w|C)

# --- Relevance feedback ------------------------------------------------------
RM_MODE = "rm3"         # "rm1" | "rm2" | "rm3"
RM3_BASE = "rm1"        # which relevance model RM3 interpolates: "rm1" | "rm2"
RM3_LAMBDA = 0.3        # weight on the original query model (1.0 = no feedback)
FB_DOCS: Optional[int] = None   # use only the first N seed docs (None = all)
FB_TERMS = 50           # keep top-N expansion terms of P(w|R), renormalised
REMOVE_STOPWORDS = True  # drop stopwords from the expansion vocabulary of P(w|R)
QUERY_STOPWORDS = True   # also drop stopwords from the query itself

# --- Bigram query model (v3) ---------------------------------------------------
BIGRAM_LAMBDA = 0.98    # weight on the unigram backoff M_d^(1); 1.0 = v2 behaviour

# --- TopRM3 feedback-doc weights (v4) -------------------------------------------
TOP_K = 10              # LDA topics
TOP_ITERS = 100         # Gibbs sweeps
TOP_ALPHA = 0.1         # doc-topic Dirichlet
TOP_BETA = 0.01         # topic-word Dirichlet
TOP_ANCHORS = 3         # top-s feedback docs taken as relevant (paper: s = 3)
# LDA work caps (deterministic, count-based; keep each call well under the 5 s budget
# for long docs / large seed sets): each doc contributes its first
# max(TOP_DOC_MIN, min(TOP_DOC_TOKENS, TOP_MAX_TOKENS // n)) in-vocab tokens, and
# sweeps = max(TOP_MIN_ITERS, min(TOP_ITERS, TOP_MAX_UPDATES // total tokens)).
TOP_DOC_TOKENS = 500
TOP_DOC_MIN = 20
TOP_MAX_TOKENS = 5000
TOP_MAX_UPDATES = 300_000
TOP_MIN_ITERS = 10


LOG_FLOOR = -50.0

_STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves also
may might must shall et al using used use one two however within without among
""".split())



class Stats:
    """Collection statistics under a configurable tokenizer (same attributes
    as submission.lm_utils.CollectionStats; per-doc counts computed lazily)."""

    def __init__(self, tokenize_fn, token_config) -> None:
        self.tokenize = tokenize_fn
        self.token_config = token_config
        self.doc_texts: Dict[str, str] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.collection_term_counts: Counter = Counter()
        self.collection_length = 0
        self.doc_ids: List[str] = []
        self._cache: Dict[str, Counter] = {}
        self._bigram_cache: Dict[Tuple[str, bool], Tuple[Counter, Counter]] = {}
        self._topic_cache: Dict[Tuple[str, ...], Dict[str, float]] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        toks = self.tokenize(text)
        self.doc_texts[doc_id] = text
        self.doc_lengths[doc_id] = len(toks)
        self.collection_term_counts.update(toks)
        self.collection_length += len(toks)
        self.doc_ids.append(doc_id)

    def doc_term_counts(self, doc_id: str) -> Counter:
        if doc_id not in self._cache:
            self._cache[doc_id] = Counter(self.tokenize(self.doc_texts[doc_id]))
        return self._cache[doc_id]

    def doc_bigram_counts(self, doc_id: str, drop=None) -> Tuple[Counter, Counter]:
        """(c(w_{i-1}, w_i, d), c(w, d)) over consecutive tokens of the doc
        stream, with `drop` stopwords removed first when given."""
        key = (doc_id, drop is not None)
        if key not in self._bigram_cache:
            text = self.doc_texts[doc_id]
            toks = self.tokenize(text, drop=drop) if drop is not None else self.tokenize(text)
            self._bigram_cache[key] = (Counter(zip(toks, toks[1:])), Counter(toks))
        return self._bigram_cache[key]

    def collection_prob(self, term: str) -> float:
        if self.collection_length == 0:
            return 0.0
        return self.collection_term_counts.get(term, 0) / self.collection_length


_STATS: Optional[Stats] = None


def _stoplist() -> frozenset:
    return SMART_STOPWORDS if STOPLIST == "smart" else _STOPWORDS


def _token_config():
    return (STEM, HYPHEN_JOIN, INDEX_STOPWORDS, STOPLIST if INDEX_STOPWORDS else None)


def _make_tokenizer():
    stem_on, hyphen, sw = STEM, HYPHEN_JOIN, (_stoplist() if INDEX_STOPWORDS else None)

    def tokenize_fn(text: str, drop=sw) -> List[str]:
        toks = raw_tokens(text, hyphen)
        if drop:
            toks = [t for t in toks if t not in drop]
        if stem_on:
            toks = [stem(t) for t in toks]
        return toks
    return tokenize_fn


# ---------------------------------------------------------------------------
# Required interface
# ---------------------------------------------------------------------------
def prepare(corpus_path: str) -> None:
    global _STATS
    _STATS = Stats(_make_tokenizer(), _token_config())
    for doc_id, text in load_corpus(corpus_path):
        _STATS.add_document(doc_id, text)


def score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]:
    _require_prepared()
    terms = query_terms(query)
    if not terms:
        return []
    return _rank(lambda d: bigram_query_log_likelihood(terms, d), candidate_doc_ids, k)


def relevance_model_feedback(
    query: str,
    pseudo_relevant_doc_ids: List[str],
    candidate_doc_ids: List[str],
    k: int = 10,
) -> List[Tuple[str, float]]:
    _require_prepared()
    query_model = query_ml_model(query)
    if not query_model:
        return []

    seed = _clean_seed(pseudo_relevant_doc_ids)
    if not seed:
        return rank_by_model(query_model, candidate_doc_ids, k)

    if RM_MODE == "rm1":
        model = estimate_rm1(query, seed)
    elif RM_MODE == "rm2":
        model = estimate_rm2(query, seed)
    elif RM_MODE == "rm3":
        base = estimate_rm2(query, seed) if RM3_BASE == "rm2" else estimate_rm1(query, seed)
        return rank_by_bigram_rm3(query_terms(query), base, RM3_LAMBDA, candidate_doc_ids, k)
    else:
        raise ValueError(f"unknown RM_MODE {RM_MODE!r}")

    if not model:
        model = query_model
    return rank_by_model(model, candidate_doc_ids, k)


# ---------------------------------------------------------------------------
# Document language model
# ---------------------------------------------------------------------------
def two_stage_prob(term_count: int, doc_length: int, p_collection: float,
                   mu: float = None, lam: float = None) -> float:
    """p(w|d) = (1-lam) * (c + mu*pC) / (|d| + mu) + lam * pC."""
    mu = SMOOTH_MU if mu is None else mu
    lam = SMOOTH_LAMBDA if lam is None else lam
    denom = doc_length + mu
    stage1 = (term_count + mu * p_collection) / denom if denom > 0 else 0.0
    return (1.0 - lam) * stage1 + lam * p_collection


def doc_log_prob(term: str, doc_id: str) -> float:
    p = two_stage_prob(
        _STATS.doc_term_counts(doc_id).get(term, 0),
        _STATS.doc_lengths.get(doc_id, 0),
        _STATS.collection_prob(term),
    )
    return math.log(p) if p > 0 else LOG_FLOOR


def query_log_likelihood(query_terms: List[str], doc_id: str) -> float:
    """log P(Q|D) under the two-stage model (OOV terms skipped: they add the
    same constant to every document)."""
    return sum(doc_log_prob(t, doc_id) for t in query_terms if _STATS.collection_prob(t) > 0)


def bigram_doc_log_prob(prev_term: Optional[str], term: str, doc_id: str) -> float:
    """log P(term | prev_term, M_d); prev_term=None -> unigram M_d^(1) alone."""
    p_uni = two_stage_prob(
        _STATS.doc_term_counts(doc_id).get(term, 0),
        _STATS.doc_lengths.get(doc_id, 0),
        _STATS.collection_prob(term),
    )
    if prev_term is None:
        return math.log(p_uni) if p_uni > 0 else LOG_FLOOR
    bigrams, unigrams = _STATS.doc_bigram_counts(doc_id, _stoplist() if QUERY_STOPWORDS else None)
    context_count = unigrams.get(prev_term, 0)
    p_mle = bigrams.get((prev_term, term), 0) / context_count if context_count > 0 else 0.0
    p = (1.0 - BIGRAM_LAMBDA) * p_mle + BIGRAM_LAMBDA * p_uni
    return math.log(p) if p > 0 else LOG_FLOOR


def bigram_query_log_likelihood(terms: List[str], doc_id: str) -> float:
    """Σ_i log P(q_i | q_{i-1}, M_d); OOV terms are skipped and reset the context."""
    total, prev = 0.0, None
    for t in terms:
        if _STATS.collection_prob(t) <= 0:
            prev = None
            continue
        total += bigram_doc_log_prob(prev, t, doc_id)
        prev = t
    return total


# ---------------------------------------------------------------------------
# Query / relevance models
# ---------------------------------------------------------------------------
def query_terms(query: str) -> List[str]:
    """Query tokens under the same tokenizer as the documents; QUERY_STOPWORDS
    filters (before stemming) with the current STOPLIST."""
    terms = _STATS.tokenize(query)
    if QUERY_STOPWORDS:
        kept = _STATS.tokenize(query, drop=_stoplist())
        terms = kept or terms  # all-stopword query: fall back to unfiltered terms
    return terms


def query_ml_model(query: str) -> Dict[str, float]:
    terms = query_terms(query)
    if not terms:
        return {}
    counts: Dict[str, float] = {}
    for t in terms:
        counts[t] = counts.get(t, 0.0) + 1.0
    return {t: c / len(terms) for t, c in counts.items()}


def doc_posteriors(query: str, seed: List[str]) -> Dict[str, float]:
    """P(D|Q) ∝ P(Q|D) (uniform document prior), normalised over the seed."""
    q_terms = query_terms(query)
    logs = {d: query_log_likelihood(q_terms, d) for d in seed}
    top = max(logs.values())
    unnorm = {d: math.exp(v - top) for d, v in logs.items()}
    z = sum(unnorm.values())
    return {d: v / z for d, v in unnorm.items()}


def topic_doc_weights(seed: List[str]) -> Dict[str, float]:
    """P_T(D|F), TopRM3-L (Chen et al. 2022, Eqs. 4-6); cached per ordered seed."""
    key = tuple(seed)
    if key not in _STATS._topic_cache:
        n = len(seed)
        vecs = _lda_vectors(seed)
        s = min(TOP_ANCHORS, n)
        ts = [1.0 if i < s else sum(_cos(vecs[i], vecs[j]) for j in range(s)) / s for i in range(n)]
        z = sum(ts)
        _STATS._topic_cache[key] = {d: t / z for d, t in zip(seed, ts)} if z > 0 else {d: 1.0 / n for d in seed}
    return _STATS._topic_cache[key]


def _cos(a: Dict[int, float], b: Dict[int, float]) -> float:
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _lda_vectors(seed: List[str]) -> List[Dict[int, float]]:
    """P(z|D) per feedback doc: LDA on the feedback docs, collapsed Gibbs sampling."""
    sw = _stoplist()
    toks = [_STATS.tokenize(_STATS.doc_texts[d], drop=sw) for d in seed]
    df = Counter(w for t in toks for w in set(t))
    vocab = sorted(w for w, c in df.items() if c >= 2)
    if not vocab:
        return [{} for _ in seed]
    idx = {w: i for i, w in enumerate(vocab)}
    cap = max(TOP_DOC_MIN, min(TOP_DOC_TOKENS, TOP_MAX_TOKENS // len(seed)))
    docs = [[idx[w] for w in t if w in idx][:cap] for t in toks]
    total = sum(len(doc) for doc in docs)
    sweeps = max(TOP_MIN_ITERS, min(TOP_ITERS, TOP_MAX_UPDATES // total)) if total else 0
    n_topics, n_vocab, a, b = TOP_K, len(vocab), TOP_ALPHA, TOP_BETA
    vb, topics = n_vocab * b, range(TOP_K)
    rng = random.Random(zlib.crc32("\x1f".join(seed).encode("utf-8")))
    ndk = [[0] * n_topics for _ in docs]
    nkw = [[0] * n_vocab for _ in topics]
    nk = [0] * n_topics
    z = []
    for d, doc in enumerate(docs):
        zd = []
        for w in doc:
            k = rng.randrange(n_topics)
            zd.append(k)
            ndk[d][k] += 1
            nkw[k][w] += 1
            nk[k] += 1
        z.append(zd)
    for _ in range(sweeps):
        for d, doc in enumerate(docs):
            nd, zd = ndk[d], z[d]
            for i, w in enumerate(doc):
                k = zd[i]
                nd[k] -= 1
                nkw[k][w] -= 1
                nk[k] -= 1
                p = [(nd[j] + a) * (nkw[j][w] + b) / (nk[j] + vb) for j in topics]
                r = rng.random() * sum(p)
                acc = 0.0
                for k in topics:
                    acc += p[k]
                    if r < acc:
                        break
                zd[i] = k
                nd[k] += 1
                nkw[k][w] += 1
                nk[k] += 1
    return [{k: (ndk[d][k] + a) / (len(doc) + n_topics * a) for k in topics}
            for d, doc in enumerate(docs)]


def _ml(term: str, doc_id: str) -> float:
    length = _STATS.doc_lengths.get(doc_id, 0)
    return _STATS.doc_term_counts(doc_id).get(term, 0) / length if length else 0.0


def _feedback_vocab(seed: List[str]) -> List[str]:
    vocab = set()
    for d in seed:
        vocab.update(_STATS.doc_term_counts(d).keys())
    if REMOVE_STOPWORDS:
        sw = _stoplist()
        sw_stemmed = {stem(w) for w in sw} if STEM else frozenset()
        vocab = {w for w in vocab if w not in sw and w not in sw_stemmed}
    return sorted(vocab)  # sorted, not set order: independent of PYTHONHASHSEED


def estimate_rm1(query: str, seed: List[str]) -> Dict[str, float]:
    """RM1 with TopRM3 doc weights: P(w|R) ∝ Σ_D P_ML(w|D) P_T(D|F)."""
    post = topic_doc_weights(seed)
    rm = {}
    for w in _feedback_vocab(seed):
        rm[w] = sum(_ml(w, d) * post[d] for d in seed)
    return _truncate_normalise(rm, FB_TERMS)


def estimate_rm2(query: str, seed: List[str]) -> Dict[str, float]:
    """RM2: P(w|R) ∝ P(w) Π_q Σ_D P(q|D) P(D|w),
    with P(D|w) = P(w|D) / Σ_D' P(w|D') (uniform P(D)) and P(w) = mean_D P(w|D).
    P(q|D) uses the smoothed document model (else one missing q zeroes w)."""
    q_terms = [t for t in query_terms(query) if _STATS.collection_prob(t) > 0]
    if not q_terms:
        return {}
    p_q_d = {(q, d): math.exp(doc_log_prob(q, d)) for q in set(q_terms) for d in seed}
    log_rm = {}
    for w in _feedback_vocab(seed):
        p_w_d = {d: _ml(w, d) for d in seed}
        total = sum(p_w_d.values())
        if total <= 0:
            continue
        log_score = math.log(total / len(seed))  # log P(w)
        for q in q_terms:
            s = sum(p_q_d[(q, d)] * p_w_d[d] / total for d in seed)
            log_score += math.log(s) if s > 0 else LOG_FLOOR
        log_rm[w] = log_score
    if not log_rm:
        return {}
    top = max(log_rm.values())
    return _truncate_normalise({w: math.exp(v - top) for w, v in log_rm.items()}, FB_TERMS)


def interpolate(query_model: Dict[str, float], rm: Dict[str, float], lam: float) -> Dict[str, float]:
    """RM3: lam * P_ML(w|Q) + (1 - lam) * P(w|R)."""
    out = {w: lam * p for w, p in query_model.items()}
    for w, p in rm.items():
        out[w] = out.get(w, 0.0) + (1.0 - lam) * p
    return out


def _truncate_normalise(dist: Dict[str, float], n: Optional[int]) -> Dict[str, float]:
    items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
    if n:
        items = items[:n]
    z = sum(p for _, p in items)
    return {w: p / z for w, p in items} if z > 0 else {}


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------
def rank_by_model(model: Dict[str, float], candidate_doc_ids: List[str], k: int) -> List[Tuple[str, float]]:
    """score(D) = Σ_w P(w|θ) log p(w|D)  (rank-equivalent to -KL(θ||D))."""
    terms = [(w, p) for w, p in model.items() if _STATS.collection_prob(w) > 0]
    return _rank(lambda d: sum(p * doc_log_prob(w, d) for w, p in terms), candidate_doc_ids, k)


def rank_by_bigram_rm3(terms: List[str], rm: Dict[str, float], lam: float,
                       candidate_doc_ids: List[str], k: int) -> List[Tuple[str, float]]:
    """lam/|Q| Σ_i log P(q_i|q_{i-1},M_d) + (1-lam) Σ_w P(w|R) log p(w|D).
    |Q| counts OOV terms too (as query_ml_model does), so BIGRAM_LAMBDA = 1
    reproduces rank_by_model(interpolate(query_model, rm, lam))."""
    if not terms:
        return []
    q_w = lam / len(terms)
    rm_terms = [(w, (1.0 - lam) * p) for w, p in rm.items() if _STATS.collection_prob(w) > 0]
    return _rank(lambda d: q_w * bigram_query_log_likelihood(terms, d)
                 + sum(p * doc_log_prob(w, d) for w, p in rm_terms), candidate_doc_ids, k)


def _rank(score_fn, candidate_doc_ids: List[str], k: int) -> List[Tuple[str, float]]:
    """Score each unique in-corpus candidate; ties broken by doc_id."""
    scores: Dict[str, float] = {}
    for d in candidate_doc_ids:
        if d in scores or d not in _STATS.doc_lengths:
            continue
        scores[d] = score_fn(d)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def _clean_seed(pseudo_relevant_doc_ids: List[str]) -> List[str]:
    """Dedupe, drop doc_ids not in the corpus, apply FB_DOCS cut."""
    seen, seed = set(), []
    for d in pseudo_relevant_doc_ids:
        if d not in seen and d in _STATS.doc_lengths:
            seen.add(d)
            seed.append(d)
    return seed[:FB_DOCS] if FB_DOCS else seed


def _require_prepared() -> None:
    if _STATS is None:
        raise RuntimeError("call prepare(corpus_path) before any retrieval call")
    if _STATS.token_config != _token_config():
        raise RuntimeError("tokenizer settings changed since prepare(); call prepare() again")
