# tests/test_graph_expansion.py
"""Integration test of graph expansion; skipped when Neo4j is not reachable."""
import pytest

from src.kg.kg_client import Neo4jClient, entity_key
from src.models.evidence import EvidenceItem, EvidenceResponse

P = "zztest_"


def _item(paper, chunk, claim, sentence, entities):
    return EvidenceItem(claim=f"ZZTEST {claim}", evidence_sentence=sentence, paper_id=P + paper,
                        chunk_index=chunk, source=f"{paper}.pdf", entities=[f"ZZTEST {e}" for e in entities])


def _cleanup(client):
    with client._driver.session() as s:
        s.run("MATCH (n) WHERE n.paper_id STARTS WITH $p OR n.text STARTS WITH 'ZZTEST' "
              "OR n.key STARTS WITH 'zztest' DETACH DELETE n", p=P)


@pytest.fixture
def client():
    try:
        c = Neo4jClient()
        c._driver.verify_connectivity()
    except Exception as e:
        pytest.skip(f"Neo4j not reachable: {e}")
    _cleanup(c)
    yield c
    _cleanup(c)
    c.close()


def test_entity_key_merges_spelling_variants():
    assert entity_key("DBpedia Spotlight") == entity_key("DBPedia-Spotlight") == "dbpediaspotlight"


def test_expansion_reaches_other_paper_through_shared_entity(client):
    client.upsert_evidence_response(EvidenceResponse(question="build", items=[
        _item("A", 1, "ASK links entities with Spotlight.", "The entity linking is conducted using Spotlight.",
              ["DBpedia Spotlight", "ORKG"]),
        _item("A", 1, "ASK stores vectors in Qdrant.", "Qdrant is used as a vector store.", ["Qdrant"]),
        _item("B", 7, "Falcon beat Spotlight.", "The results suggest that Falcon is most promising.",
              ["DBPedia-Spotlight", "Falcon", "ORKG"]),
        _item("B", 7, "Falcon covers most entities.", "Falcon has the highest coverage.", ["Falcon", "ORKG"]),
        _item("A", 5, "Qdrant also stores metadata.", "Qdrant is used as a data store.", ["Qdrant"]),
        _item("C", 2, "ORKG stores contributions.", "ORKG describes research contributions.", ["ORKG"]),
        _item("D", 4, "Unrelated.", "Something else entirely.", ["Other Thing"]),
    ]))

    with client._driver.session() as s:
        n_ev = s.run("MATCH (e:Evidence {paper_id: $p, chunk_index: 1}) RETURN count(e) AS n", p=P + "A").single()["n"]
    assert n_ev == 2

    related = client.related_evidence([(P + "A", 1)], limit=5)
    got = [(r.paper_id, r.chunk_index) for r in related]

    assert got == [(P + "B", 7), (P + "C", 2)]  # one item per chunk, other papers only
    assert "ZZTEST DBpedia Spotlight" in related[0].entities
    assert related[0].evidence_sentence == "The results suggest that Falcon is most promising."
    assert client.related_evidence([(P + "D", 4)]) == []
    assert client.related_evidence([]) == []
