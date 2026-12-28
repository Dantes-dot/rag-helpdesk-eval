import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rag import HelpDesk, DOCS, EVAL_CASES, evaluate, chunk_text

def test_answer_with_citation():
    r=HelpDesk(DOCS).answer("How long do refunds take?")
    assert not r["abstained"] and r["citations"][0].startswith("refunds")
def test_abstains_unknown():
    assert HelpDesk(DOCS).answer("What is the CEO's home address?")["abstained"]
def test_eval_perfect_on_sample():
    e=evaluate(HelpDesk(DOCS), EVAL_CASES)
    assert e["recall_at_k"]==1.0 and e["abstention_accuracy"]==1.0 and e["cases"]==5
def test_chunking_overlap():
    chunks=chunk_text("d"," ".join(f"w{i}" for i in range(200)),size=60,overlap=15)
    assert len(chunks)>=3 and all(c["doc"]=="d" for c in chunks)
def test_shipping_retrieval():
    docs=[c["doc"] for _,c in HelpDesk(DOCS).index.search("express delivery checkout fee")]
    assert docs[0]=="shipping"
