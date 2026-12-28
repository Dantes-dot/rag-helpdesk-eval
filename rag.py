"""RAG help-desk demo with evals (self-built sample, fictional docs).

Chunking -> TF-IDF retrieval -> cited extractive answer -> abstain
when confidence is low. No paid API needed to run/test; in production
the retriever swaps to embeddings/pgvector and the answer step to an
LLM constrained to the cited chunks. Includes an eval harness
(recall@k, abstention accuracy) because clients burned by hallucinated
chatbots now ask for measured retrieval quality.
"""
import math, re
from collections import Counter, defaultdict

STOP = set("the a an and or to of in is are for on with how do i my".split())
def tokens(text): return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def chunk_text(doc_id, text, size=60, overlap=15):
    words = text.split(); chunks = []
    step = max(1, size - overlap)
    for i in range(0, len(words), step):
        piece = " ".join(words[i:i + size])
        if piece: chunks.append({"doc": doc_id, "id": f"{doc_id}#{len(chunks)}", "text": piece})
        if i + size >= len(words): break
    return chunks

class Index:
    def __init__(self, docs):
        self.chunks = []
        for doc_id, text in docs.items(): self.chunks += chunk_text(doc_id, text)
        df = Counter()
        self.tf = []
        for c in self.chunks:
            counts = Counter(tokens(c["text"])); self.tf.append(counts)
            for t in counts: df[t] += 1
        n = len(self.chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

    def _vec(self, counts):
        v = {t: c * self.idf.get(t, 0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    def search(self, query, k=3):
        qv = self._vec(Counter(tokens(query)))
        scored = []
        for chunk, counts in zip(self.chunks, self.tf):
            cv = self._vec(counts)
            score = sum(qv[t] * cv.get(t, 0) for t in qv)
            scored.append((score, chunk))
        return sorted(scored, key=lambda x: -x[0])[:k]

class HelpDesk:
    def __init__(self, docs, threshold=0.12):
        self.index = Index(docs); self.threshold = threshold

    def answer(self, question):
        hits = self.index.search(question, k=3)
        if not hits or hits[0][0] < self.threshold:
            return {"answer": "I don't have that in the help docs — routing to a human.",
                    "citations": [], "confidence": round(hits[0][0], 3) if hits else 0, "abstained": True}
        top = [c for s, c in hits if s >= self.threshold]
        return {"answer": top[0]["text"], "citations": [c["id"] for c in top],
                "confidence": round(hits[0][0], 3), "abstained": False}

def evaluate(helpdesk, cases, k=3):
    """cases: [{q, expect_doc or None for abstain}]"""
    recall_hits = answerable = abstain_ok = abstain_total = 0
    for case in cases:
        if case["expect_doc"] is None:
            abstain_total += 1
            if helpdesk.answer(case["q"])["abstained"]: abstain_ok += 1
        else:
            answerable += 1
            docs = [c["doc"] for _, c in helpdesk.index.search(case["q"], k=k)]
            if case["expect_doc"] in docs: recall_hits += 1
    return {"recall_at_k": round(recall_hits / answerable, 3) if answerable else None,
            "abstention_accuracy": round(abstain_ok / abstain_total, 3) if abstain_total else None,
            "cases": len(cases)}

DOCS = {
    "refunds": "Refunds are issued to the original payment method within 5 business days after approval. "
               "Digital products are refundable within 14 days if less than half the content was accessed.",
    "shipping": "Orders ship within 2 business days. Standard delivery takes 3 to 5 business days. "
                "Express delivery is available at checkout for an added fee.",
    "account": "Reset your password from the sign-in page using the forgot password link. "
               "Two-factor authentication can be enabled in account security settings.",
}
EVAL_CASES = [
    {"q": "How long do refunds take?", "expect_doc": "refunds"},
    {"q": "When will my order ship and arrive?", "expect_doc": "shipping"},
    {"q": "I forgot my password, how do I reset it?", "expect_doc": "account"},
    {"q": "Do you sell gift cards for weddings?", "expect_doc": None},
    {"q": "What is the CEO's home address?", "expect_doc": None},
]
if __name__ == "__main__":
    hd = HelpDesk(DOCS)
    for c in EVAL_CASES: print(c["q"], "->", hd.answer(c["q"]))
    print("EVAL:", evaluate(hd, EVAL_CASES))
