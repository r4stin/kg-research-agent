# tests/test_evidence_key.py
"""Tests for the Evidence node key."""
from src.kg.kg_client import Neo4jClient
from src.models.evidence import EvidenceItem
from src.utils.dedup_evidence import evidence_hash


def test_different_sentences_get_different_keys():
    assert evidence_hash("ORKG ASK uses Qdrant.") != evidence_hash("ORKG ASK uses Mistral.")


def test_same_sentence_ignoring_case_and_whitespace_gets_same_key():
    assert evidence_hash("ORKG ASK  uses\nQdrant.") == evidence_hash("orkg ask uses qdrant.")


class _FakeTx:
    def __init__(self):
        self.calls = []

    def run(self, query, **params):
        self.calls.append((query, params))


def _item(sentence, claim):
    return EvidenceItem(claim=claim, evidence_sentence=sentence,
                        paper_id="p1", chunk_index=3, source="p1.pdf")


def test_two_sentences_from_one_chunk_and_question_are_two_evidence_nodes():
    tx = _FakeTx()
    question = "What does ORKG ASK use?"
    Neo4jClient._upsert_evidence_item(tx, question, _item("It uses Qdrant.", "Qdrant is the store."))
    Neo4jClient._upsert_evidence_item(tx, question, _item("It uses Mistral.", "Mistral is the LLM."))

    (query, a), (_, b) = tx.calls
    assert "text_hash: $text_hash" in query
    assert "question_hash: $question_hash\n            })" not in query
    assert (a["paper_id"], a["chunk_index"]) == (b["paper_id"], b["chunk_index"])
    assert a["text_hash"] != b["text_hash"]
