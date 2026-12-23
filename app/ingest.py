"""Policy search: split the Markdown policies, embed them, store them in Qdrant.

python -m app.ingest           rebuild the collection
python -m app.ingest --scores  show match scores, to help tune MIN_SCORE
"""

import re
import sys
import time
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app import config

MAX_WORDS = 300


@dataclass
class Chunk:
    file: str
    section: str
    text: str
    score: float = 0.0

    @property
    def source(self) -> str:
        return f"{self.file} > {self.section}"


def split_policy(file: str, markdown: str) -> list[Chunk]:
    """One chunk per '##' section. Long sections are split by paragraph."""
    title = re.search(r"^# (.+)$", markdown, re.M)
    title = title.group(1).strip() if title else file
    chunks = []
    for part in re.split(r"^## ", markdown, flags=re.M)[1:]:
        section, _, body = part.partition("\n")
        current: list[str] = []
        for paragraph in [p.strip() for p in body.split("\n\n") if p.strip()]:
            if current and len(" ".join([*current, paragraph]).split()) > MAX_WORDS:
                chunks.append(Chunk(file, section.strip(), "\n\n".join(current)))
                current = []
            current.append(paragraph)
        if current:
            chunks.append(Chunk(file, section.strip(), "\n\n".join(current)))
    for chunk in chunks:
        # The headings carry meaning, so they are embedded with the text.
        chunk.text = f"{title} - {chunk.section}\n{chunk.text}"
    return chunks


class PolicyStore:
    def __init__(self, client: QdrantClient, embedder):
        self.client = client
        self.embedder = embedder

    @classmethod
    def connect(cls) -> "PolicyStore":
        from fastembed import TextEmbedding

        embedder = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODELS_DIR / "embed"))
        return cls(QdrantClient(url=config.QDRANT_URL), embedder)

    def rebuild(self) -> int:
        chunks = [
            chunk
            for path in sorted(config.POLICY_DIR.glob("*.md"))
            for chunk in split_policy(path.name, path.read_text(encoding="utf-8"))
        ]
        vectors = [v.tolist() for v in self.embedder.embed([c.text for c in chunks])]
        if self.client.collection_exists(config.COLLECTION):
            self.client.delete_collection(config.COLLECTION)
        self.client.create_collection(
            config.COLLECTION,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self.client.upsert(
            config.COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.source}#{i}")),
                    vector=vector,
                    payload={"file": c.file, "section": c.section, "text": c.text},
                )
                for i, (c, vector) in enumerate(zip(chunks, vectors))
            ],
        )
        return len(chunks)

    def search(self, query: str, min_score: float | None = None) -> list[Chunk]:
        vector = next(iter(self.embedder.query_embed(query))).tolist()
        hits = self.client.query_points(config.COLLECTION, query=vector, limit=config.TOP_K).points
        limit = config.MIN_SCORE if min_score is None else min_score
        return [
            Chunk(h.payload["file"], h.payload["section"], h.payload["text"], h.score)
            for h in hits
            if h.score >= limit
        ]


def wait_for_qdrant(client: QdrantClient, seconds: int = 60) -> None:
    deadline = time.time() + seconds
    while True:
        try:
            client.get_collections()
            return
        except Exception:
            if time.time() > deadline:
                raise
            time.sleep(2)


def main() -> None:
    store = PolicyStore.connect()
    wait_for_qdrant(store.client)
    if "--scores" not in sys.argv:
        print(f"Stored {store.rebuild()} policy sections in Qdrant.")
        return
    print(f"MIN_SCORE is {config.MIN_SCORE}\n")
    for question, covered in [
        ("How many annual leave days do we get?", True),
        ("How often must I change my password?", True),
        ("What's the expense claim deadline?", True),
        ("My laptop was stolen, what do I do?", True),
        ("Does the company offer pet insurance?", False),
        ("What is the dress code?", False),
    ]:
        best = store.search(question, min_score=-1)[0]
        print(f"{best.score:.3f}  {'covered    ' if covered else 'NOT covered'}  {question}  ->  {best.source}")


if __name__ == "__main__":
    main()
