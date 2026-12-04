# tests/test_cited_items.py
from src.agents.answer_agent import cited_items
from src.models.evidence import EvidenceItem


def _items(n):
    return [EvidenceItem(claim=f"claim {i}", evidence_sentence=f"sentence {i}", paper_id="p",
                         chunk_index=i, source="p.pdf") for i in range(1, n + 1)]


def test_only_cited_items_are_returned_in_order():
    text = "ORKG ASK uses X [C3]. It also uses Y [C1].\n\nEvidence:\n[C1] ...\n[C3] ..."
    assert [i.chunk_index for i in cited_items(text, _items(4))] == [1, 3]


def test_unknown_labels_and_no_citations():
    assert cited_items("See [C9] and [C0].", _items(2)) == []
    assert cited_items("The evidence is insufficient.", _items(2)) == []
