# Standard library
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

# Third-party
import httpx
import pdfplumber
from pgvector.sqlalchemy import Vector
from sqlalchemy import String, Text, create_engine, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

N_RESULTS = int(os.getenv("N_RESULTS", "4"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.5"))
LANGUAGE = os.getenv("LANGUAGE", "en")
RETRIEVE_MODE = os.getenv("RETRIEVE_MODE", "simple")
MULTI_N = int(os.getenv("MULTI_N", "3"))

RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "false").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "qllama/bge-reranker-v2-m3:f16")
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "6"))
RERANKER_CANDIDATES = int(os.getenv("RERANKER_CANDIDATES", "20"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

DATABASE_URL = "postgresql+psycopg2://{}:{}@{}:{}/{}".format(
    os.getenv("POSTGRES_USER", "minirag"),
    os.getenv("POSTGRES_PASSWORD", "minirag"),
    os.getenv("POSTGRES_HOST", "localhost"),
    os.getenv("POSTGRES_PORT", "5432"),
    os.getenv("POSTGRES_DB", "minirag"),
)


@dataclass
class RetrieveResult:
    fragments: list[dict] = field(default_factory=list)
    mode: str = ""
    hypothesis: str = ""
    variants: list[str] = field(default_factory=list)
    reranked: bool = False

    @property
    def metadata(self) -> dict:
        meta = {}
        if self.hypothesis:
            meta["hypothesis"] = self.hypothesis
        if self.variants:
            meta["variants"] = self.variants
        if self.reranked:
            meta["reranked"] = True
        return meta


# ---------------------------------------------------------------------------
# ORM
# ---------------------------------------------------------------------------

engine = create_engine(DATABASE_URL)


class Base(DeclarativeBase):
    pass


class Doc(Base):
    __tablename__ = "docs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=True)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_collection() -> Session:
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    Base.metadata.create_all(engine)
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS docs_embedding_hnsw_idx
            ON docs
            USING hnsw (embedding vector_cosine_ops)
        """))
        conn.commit()
    return Session(engine)


def index(docs: list[dict]) -> None:
    """
    Index the docs list in pgvector.
    Each doc should have: {"id": str, "text": str, "source": str}
    Uses upsert — updates existing chunks if already indexed.
    """
    session = get_collection()
    print(f"indexing {len(docs)} docs...")

    for doc in docs:
        vector = embedded(doc["text"], is_query=False)
        session.merge(Doc(
            id=doc["id"],
            content=doc["text"],
            embedding=vector,
            source=doc["source"],
        ))
        print(f" doc upserted: {doc['id']}")

    session.commit()
    total = session.scalar(func.count(Doc.id))
    print(f"index completed. total: {total} docs in pgvector")


def _query_vector(vector: list[float]) -> list[dict]:
    session = get_collection()
    results = (
        session.query(
            Doc.content,
            Doc.source,
            Doc.embedding.cosine_distance(vector).label("distance"),
        )
        .order_by("distance")
        .limit(N_RESULTS)
        .all()
    )
    fragments = []
    for content, source, distance in results:
        similarity = round(1.0 - distance, 4)
        if similarity >= MIN_SIMILARITY:
            fragments.append({
                "text": content,
                "source": source or "unknown",
                "similarity": similarity,
            })
    return fragments


def simple_retrieve(question: str) -> RetrieveResult:
    """
    Embeds the question directly and retrieves the most similar fragments.
    Best for technical documents with specific questions.
    """
    vector = embedded(question, is_query=True)
    fragments = sorted(_query_vector(vector), key=lambda x: x["similarity"], reverse=True)
    return RetrieveResult(fragments=fragments, mode="simple")


def hyde_retrieve(question: str) -> RetrieveResult:
    """
    Generates a hypothetical answer with the LLM, embeds it, and retrieves fragments.
    Best for narrative documents or open-ended questions.
    """
    templates = _load_templates()
    hyde_prompt = templates.get(LANGUAGE, templates["en"])["hyde_prompt"]
    hypothesis = call_llm(hyde_prompt.format(question=question))
    vector = embedded(hypothesis, is_query=False)
    fragments = sorted(_query_vector(vector), key=lambda x: x["similarity"], reverse=True)
    return RetrieveResult(fragments=fragments, mode="hyde", hypothesis=hypothesis)


def multi_retrieve(question: str) -> RetrieveResult:
    """
    Generates N variants of the question, retrieves fragments for each,
    then merges and deduplicates by best similarity score.
    Best for ambiguous questions or mixed documents.
    """
    templates = _load_templates()
    multi_prompt = templates.get(LANGUAGE, templates["en"])["multi_prompt"]
    variants_raw = call_llm(multi_prompt.format(question=question, n=MULTI_N))
    variants = [line.strip() for line in variants_raw.splitlines() if line.strip()]
    variants = ([question] + variants)[:MULTI_N + 1]

    seen: dict[str, dict] = {}
    for variant in variants:
        vector = embedded(variant, is_query=True)
        for fragment in _query_vector(vector):
            key = fragment["text"]
            if key not in seen or fragment["similarity"] > seen[key]["similarity"]:
                seen[key] = fragment

    fragments = sorted(seen.values(), key=lambda x: x["similarity"], reverse=True)[:N_RESULTS]
    return RetrieveResult(fragments=fragments, mode="multi", variants=variants)


def retrieve(question: str) -> RetrieveResult:
    """
    Routes to the correct retrieve strategy based on RETRIEVE_MODE env var.
    If RERANKER_ENABLED=true, fetches RERANKER_CANDIDATES and reranks to RERANKER_TOP_N.
    Modes: simple | hyde | multi
    """
    if RETRIEVE_MODE == "hyde":
        result = hyde_retrieve(question)
    elif RETRIEVE_MODE == "multi":
        result = multi_retrieve(question)
    else:
        result = simple_retrieve(question)

    if RERANKER_ENABLED and result.fragments:
        result.fragments = rerank(question, result.fragments)
        result.reranked = True

    return result


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def embedded(text_input: str, is_query: bool = False) -> list[float]:
    if is_query:
        text_input = f"search_query: {text_input}"
    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBEDDING_MODEL, "input": text_input},
        )
        return response.json()["embeddings"][0]


def embedded_with(text_input: str, model: str) -> list[float]:
    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": model, "input": text_input},
        )
        return response.json()["embeddings"][0]


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Computes cosine similarity between two vectors.
    Returns a score between -1 (opposite) and 1 (identical direction).
    Used to measure relevance between a question vector and a fragment vector.
    """
    # Step 1 — dot product: measures how much both vectors point in the same direction
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    # Step 2 — magnitude: the "length" of each vector in N-dimensional space
    magnitude_a = sum(a * a for a in vec_a) ** 0.5
    magnitude_b = sum(b * b for b in vec_b) ** 0.5

    # Step 3 — normalize: divide by both magnitudes to get a score between -1 and 1
    # returns 0.0 if either vector is empty to avoid division by zero
    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def rerank(question: str, fragments: list[dict]) -> list[dict]:
    """
    Reranks fragments using cosine similarity with bge-reranker-v2-m3 via Ollama.
    Both question and fragment are re-embedded with the reranker model so they
    share the same vector space (1024 dims), which is optimized for relevance scoring.

    --- HuggingFace alternative (true reranker with classification head) ---
    For better accuracy, replace this function body with:

        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
        model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-v2-m3")
        model.eval()

        pairs = [[question, f["text"]] for f in fragments]
        inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
        with torch.no_grad():
            scores = model(**inputs).logits.squeeze(-1).tolist()

        for i, fragment in enumerate(fragments):
            fragment["rerank_score"] = scores[i] if isinstance(scores, list) else scores
        return sorted(fragments, key=lambda x: x["rerank_score"], reverse=True)[:RERANKER_TOP_N]

    Required: pip install transformers torch
    The output contract is identical — same input, same output — so switching is a drop-in replacement.
    -------------------------------------------------------------------------
    """
    question_vector = embedded_with(question, RERANKER_MODEL)
    for fragment in fragments:
        fragment_vector = embedded_with(fragment["text"], RERANKER_MODEL)
        fragment["rerank_score"] = round(_cosine(question_vector, fragment_vector), 4)
    return sorted(fragments, key=lambda x: x["rerank_score"], reverse=True)[:RERANKER_TOP_N]


def call_llm(prompt: str) -> str:
    with httpx.Client(timeout=120.0) as client:
        response = client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": TEMPERATURE},
            },
        )
        return response.json()["response"].strip()


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_TEMPLATES: dict = {}

def _load_templates() -> dict:
    if not _TEMPLATES:
        _TEMPLATES.update(
            json.loads((Path(__file__).parent / "prompt_templates.json").read_text())
        )
    return _TEMPLATES


def build_prompt(question: str, fragments: list[dict]) -> str:
    """
    Builds the RAG prompt with fragments as context.
    Language is controlled by the LANGUAGE env var (en | es).
    """
    templates = _load_templates()
    language_template = templates.get(LANGUAGE, templates["en"])

    if not fragments:
        return language_template["no_context"].format(question=question)

    context = "\n\n".join(
        language_template["fragment"].format(
            index=index + 1,
            source=fragment["source"],
            similarity=fragment["similarity"],
            text=fragment["text"],
        )
        for index, fragment in enumerate(fragments)
    )

    return language_template["prompt"].format(context=context, question=question)


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------

def _print_retrieve_result(result: RetrieveResult) -> None:
    if result.hypothesis:
        print(f"\n[HYDE] {result.hypothesis[:120]}...")

    if result.variants:
        print(f"\n[MULTI] variants used:")
        for variant in result.variants:
            print(f"  - {variant}")

    rerank_label = " + RERANKED" if result.reranked else ""
    print(f"\n[RETRIEVE:{result.mode}{rerank_label}] {len(result.fragments)} fragments found:")
    for fragment in result.fragments:
        rerank_score = f" rerank={fragment['rerank_score']:.3f}" if "rerank_score" in fragment else ""
        print(f"  similarity={fragment['similarity']:.3f}{rerank_score} | {fragment['source']} | {fragment['text'][:60]}...")


def _collect_alerts(fragments: list[dict], answer: str) -> list[str]:
    alerts = []

    if not fragments:
        return ["CRITICAL: No fragments retrieved. Are documents indexed?"]

    max_similarity = max(fragment["similarity"] for fragment in fragments)
    if max_similarity < 0.4:
        alerts.append("WARNING: Very low similarities. The document may not contain the information.")

    no_info_phrase = _load_templates().get(LANGUAGE, _load_templates()["en"]).get("no_info_phrase", "")
    if no_info_phrase and no_info_phrase in answer:
        alerts.append("WARNING: LLM says 'not found' but fragments exist. Check relevance.")

    return alerts


def rag(question: str, verbose: bool = True) -> str:
    """
    Full RAG pipeline: Retrieve → Augment → Generate.
    """
    if verbose:
        print(f"\n{'=' * 60}")
        print(f"QUESTION: {question}")
        print("=" * 60)

    # 1. RETRIEVE
    result = retrieve(question)

    if verbose:
        _print_retrieve_result(result)

    # 2. AUGMENT
    prompt = build_prompt(question, result.fragments)

    # 3. GENERATE
    answer = call_llm(prompt)

    if verbose:
        print(f"\n[ANSWER]\n{answer}")

    return answer


def diagnose_rag(question: str) -> dict:
    """
    Runs the RAG pipeline and analyzes quality signals.
    Useful for detecting problems before they reach production.
    """
    result = retrieve(question)
    answer = rag(question, verbose=False)
    alerts = _collect_alerts(result.fragments, answer)
    max_similarity = max((fragment["similarity"] for fragment in result.fragments), default=0)

    return {
        "n_fragments": len(result.fragments),
        "max_similarity": max_similarity,
        "answer": answer,
        "alerts": alerts,
        "status": "OK" if not alerts else "WARNING — see alerts",
        "metadata": result.metadata,
    }


# ---------------------------------------------------------------------------
# File ingestion
# ---------------------------------------------------------------------------

def _chunk_text(text: str, source: str) -> list[dict]:
    chunks = []
    start = 0
    chunk_index = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "id": f"{source}_{chunk_index}",
                "text": chunk,
                "source": source,
            })
            chunk_index += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def load_file(file_path: str) -> list[dict]:
    """
    Extracts text from a .txt or .pdf file and splits it into chunks.
    Returns a list of dicts ready for index(): {"id", "text", "source"}
    """
    path = Path(file_path)
    source = path.name

    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            full_text = "\n\n".join(
                page.extract_text() or "" for page in pdf.pages
            )
    elif path.suffix.lower() == ".txt":
        full_text = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}. Use .txt or .pdf")

    chunks = _chunk_text(full_text.strip(), source)
    print(f"[load_file] {source} → {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks
