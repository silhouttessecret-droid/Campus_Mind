"""RAG hybride à preuves vérifiables : le LLM désigne des phrases, le code les recopie."""
import csv, json, re, unicodedata
from pathlib import Path

import chromadb
import ollama
from rank_bm25 import BM25Okapi

REFUS = "Information non disponible dans les documents fournis."
# mxbai attend ce préfixe sur les requêtes (pas sur les documents)
PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("le la les un une des du de d l et ou à a au aux en est ce que qui quoi je j peux "
           "puis pour dans sur il elle on mon ma mes quel quelle quels quelles comment avec".split())


def tokens(text):
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return [w[:6] for w in re.findall(r"\w+", t) if w not in STOP]  # racinisation légère

def read_text(path):
    """Lit un fichier en UTF-8, UTF-16 ou Windows-1252."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_metadata(root):
    path = next(root.rglob("metadata.csv"), None)
    if not path:
        return {}
    text = read_text(path)
    delim = ";" if text.split("\n")[0].count(";") > text.split("\n")[0].count(",") else ","
    meta = {}
    for row in csv.DictReader(text.splitlines(), delimiter=delim):
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        for v in row.values():
            if v.lower().endswith((".md", ".txt")):
                meta[Path(v).name] = row
    return meta


def split(text, limit=900):
    """Découpe par titres Markdown, puis par lignes si la section est trop longue."""
    title, buf = "Introduction", []
    def flush():
        chunk = ""
        for line in buf:
            if chunk and len(chunk) + len(line) > limit:
                yield title, chunk.strip()
                chunk = ""
            chunk += line + "\n"
        if chunk.strip():
            yield title, chunk.strip()
    for line in text.splitlines():
        head = re.match(r"^#{1,6}\s+(.*)", line)
        if head:
            yield from flush()
            title, buf = head.group(1).strip(), []
        else:
            buf.append(line[:limit])
    yield from flush()


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ü])|\n+", text)
    return [s.strip(" -*|>") for s in parts if len(s.strip(" -*|>")) > 8]


class RAG:
    def __init__(self, corpus, llm="llama3.1", embed="mxbai-embed-large"):
        self.llm, self.embed = llm, embed
        root = Path(corpus)
        meta = read_metadata(root)
        self.chunks = []
        for f in sorted(root.rglob("*")):
            if f.suffix.lower() not in (".md", ".txt") or f.name.lower().startswith("readme"):
                continue
            for section, text in split(read_text(f)):
                self.chunks.append({"file": f.name, "section": section, "text": text,
                                    "meta": meta.get(f.name, {})})
        if not self.chunks:
            raise ValueError(f"Aucun document .md ou .txt dans « {corpus} »")
        full = [f"{c['file']} | {c['section']}\n{c['text']}" for c in self.chunks]
        self.bm25 = BM25Okapi([tokens(t) for t in full])
        db = chromadb.EphemeralClient()
        try:
            db.delete_collection("corpus")
        except Exception:
            pass
        self.col = db.create_collection("corpus", metadata={"hnsw:space": "cosine"})
        self.col.add(ids=[str(i) for i in range(len(full))], documents=full,
                     embeddings=self._embed(full),
                     metadatas=[{**c["meta"], "file": c["file"], "section": c["section"]}
                                for c in self.chunks])

    def _embed(self, texts):
        return ollama.embed(model=self.embed, input=texts, truncate=True)["embeddings"]

    def retrieve(self, question, k=5):
        """Fusion (Reciprocal Rank Fusion) de la recherche sémantique et de BM25."""
        prefix = PREFIX if "mxbai" in self.embed else ""
        res = self.col.query(query_embeddings=self._embed([prefix + question]),
                             n_results=min(15, len(self.chunks)))
        dense = [int(i) for i in res["ids"][0]]
        sim = {i: 1 - d for i, d in zip(dense, res["distances"][0])}
        scores = self.bm25.get_scores(tokens(question))
        lexical = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:15] if scores[i] > 0]
        fused = {}
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [{**self.chunks[i], "sim": sim.get(i, 0.0)} for i in best]

    def answer(self, question, threshold=0.45, k=5):
        hits = self.retrieve(question, k)
        top = max(h["sim"] for h in hits)
        refusal = {"answer": REFUS, "ok": False, "evidence": [], "hits": hits, "score": top}
        if top < threshold:  # garde-fou 1 : rien d'assez proche
            return {**refusal, "why": "similarité sous le seuil"}
        index, context = {}, ""
        for h in hits:
            context += f"\n### {h['file']} — {h['section']} {h['meta'].get('date', '')} {h['meta'].get('version', '')}\n"
            for s in sentences(h["text"]):
                sid = f"P{len(index) + 1}"
                index[sid] = (h, s)
                context += f"[{sid}] {s}\n"
        schema = {
                   "type": "object",
                   "required": ["phrases", "reponse"],
                     "properties": {
                    "phrases": {"type": "array", "items": {"type": "string"}},
                    "reponse": {"type": "string"}
                       }
                  }
        system = (
    "Tu es l'assistant de l'Université X. Utilise UNIQUEMENT les phrases numérotées [P1], [P2], etc. "
    "Si une phrase répond directement à la question, liste son identifiant dans 'phrases' et rédige "
    "'reponse' en français, courte et fidèle, avec les conditions et exceptions. "
    "ATTENTION : ne réponds JAMAIS à une question sur une date limite, un délai ou une autorisation "
    "à partir d'une phrase qui ne mentionne pas de date ou de règle correspondante. "
    "Si les phrases ne répondent pas directement à la question, laisse 'phrases' vide ([]). "
    "Pour une question oui/non avec date, compare la date demandée aux dates limites : "
    "si la date limite est dépassée, la réponse est « Non » en citant la date limite et les dérogations."
)

        raw = ollama.chat(model=self.llm, format=schema,
                          options={"temperature": 0, "num_ctx": 8192},
                          messages=[{"role": "system", "content": system},
                                    {"role": "user", "content": f"{context}\nQuestion : {question}"}])
        try:
            out = json.loads(raw["message"]["content"])
            ids = [m for p in out["phrases"] for m in re.findall(r"P\d+", p)]
        except (ValueError, KeyError, TypeError):
            return {**refusal, "why": "réponse illisible du modèle"}
        evidence = [{**index[i][0], "quote": index[i][1]} for i in dict.fromkeys(ids) if i in index]
        print("DEBUG LLM:", out)
        if not evidence:
            return {**refusal, "why": "aucune phrase du corpus ne prouve une réponse"}
        return {"answer": out["reponse"], "ok": True, "evidence": evidence,
                "hits": hits, "score": top, "why": ""}

    def llm_alone(self, question):
        r = ollama.chat(model=self.llm, options={"temperature": 0},
                        messages=[{"role": "user", "content": question}])
        return r["message"]["content"]
