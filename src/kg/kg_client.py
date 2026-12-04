# src/kg/kg_client.py

import re
from typing import Iterable, List, Optional, Tuple

from neo4j import GraphDatabase

from src.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from src.models.evidence import EvidenceResponse, EvidenceItem
from src.utils.dedup_evidence import _question_hash, evidence_hash  # reuse helpers


def entity_key(name: str) -> str:
    """Normalised key of an entity name (lowercase letters and digits only)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Neo4jClient:
    """
    Minimal Neo4j client for writing evidence into a graph and reading it back.

    Nodes:
      (p:Paper    {paper_id, source})
      (c:Claim    {text})
      (e:Evidence {paper_id, chunk_index, text_hash, text})
      (n:Entity   {key, name})

    Relationships:
      (p)-[:HAS_CLAIM]->(c)
      (c)-[:SUPPORTED_BY]->(e)
      (c)-[:MENTIONS]->(n)
      (e)-[:EVIDENCE_FOR_QUESTION {question}]->(c)
    """

    def __init__(self, uri: Optional[str] = None, user: Optional[str] = None, password: Optional[str] = None):
        self.uri = uri or NEO4J_URI
        self.user = user or NEO4J_USER
        self.password = password or NEO4J_PASSWORD

        if not self.uri or not self.user or not self.password:
            raise RuntimeError("Neo4j connection settings are not fully configured.")

        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        if self._driver is not None:
            self._driver.close()

    # ----- Public API: write -----

    def upsert_evidence_response(self, evidence: EvidenceResponse):
        """
        Write all EvidenceItems for a given question into the graph.
        """
        with self._driver.session() as session:
            for item in evidence.items:
                session.execute_write(self._upsert_evidence_item, evidence.question, item)

    # ----- Public API: read -----

    def related_evidence(
        self,
        seed_chunks: Iterable[Tuple[str, int]],
        limit: int = 5,
    ) -> List[EvidenceItem]:
        """
        Return evidence from other papers whose claims share an entity with the
        claims of the seed chunks, given as (paper_id, chunk_index); one item per chunk.
        """
        seeds = [[paper_id, int(chunk_index)] for paper_id, chunk_index in seed_chunks]
        if not seeds:
            return []

        with self._driver.session() as session:
            rows = session.run(self._RELATED_EVIDENCE_QUERY, seeds=seeds, limit=limit).data()

        return [
            EvidenceItem(
                claim=r["claim"],
                evidence_sentence=r["evidence_sentence"],
                paper_id=r["paper_id"],
                chunk_index=r["chunk_index"],
                source=r["source"] or f"{r['paper_id']}.pdf",
                entities=r["shared_entities"],
            )
            for r in rows
        ]

    _RELATED_EVIDENCE_QUERY = """
    // seed claims
    MATCH (seed:Claim)-[:SUPPORTED_BY]->(se:Evidence)
    WHERE [se.paper_id, se.chunk_index] IN $seeds

    // seed claim -> entity -> claim with evidence in another paper
    MATCH (seed)-[:MENTIONS]->(n:Entity)<-[:MENTIONS]-(other:Claim)-[:SUPPORTED_BY]->(e:Evidence)
    WHERE e.paper_id <> se.paper_id
      AND NOT [e.paper_id, e.chunk_index] IN $seeds
    WITH DISTINCT other, e, n

    // number of papers mentioning the entity
    MATCH (n)<-[:MENTIONS]-(:Claim)-[:SUPPORTED_BY]->(anyEv:Evidence)
    WITH other, e, n, count(DISTINCT anyEv.paper_id) AS papers_with_entity
    WITH other, e,
         sum(1.0 / papers_with_entity) AS score,
         collect(DISTINCT n.name) AS shared_entities
    ORDER BY score DESC, e.paper_id, e.chunk_index, other.text

    // best item per chunk
    WITH e.paper_id AS paper_id, e.chunk_index AS chunk_index,
         collect({claim: other.text, evidence_sentence: e.text,
                  shared_entities: shared_entities, score: score})[0] AS best
    OPTIONAL MATCH (p:Paper {paper_id: paper_id})
    RETURN best.claim AS claim,
           best.evidence_sentence AS evidence_sentence,
           paper_id,
           chunk_index,
           p.source AS source,
           best.shared_entities AS shared_entities,
           best.score AS score
    ORDER BY score DESC, paper_id, chunk_index
    LIMIT $limit
    """

    def counts(self) -> dict:
        """Number of nodes per label."""
        with self._driver.session() as session:
            rows = session.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n").data()
        return {r["label"]: r["n"] for r in rows}

    # ----- Internal helpers -----

    @staticmethod
    def _upsert_evidence_item(tx, question: str, item: EvidenceItem):
        q_hash = _question_hash(question)

        entities = [
            {"key": entity_key(name), "name": name.strip()}
            for name in item.entities
            if entity_key(name)
        ]

        tx.run(
            """
            // Upsert Paper node
            MERGE (p:Paper {paper_id: $paper_id})
              ON CREATE SET p.source = $source

            // Upsert Claim node (still deduped by text)
            MERGE (c:Claim {text: $claim})

            // Upsert Evidence node: one per (paper, chunk, evidence sentence)
            MERGE (e:Evidence {
              paper_id: $paper_id,
              chunk_index: $chunk_index,
              text_hash: $text_hash
            })
              ON CREATE SET e.text = $evidence_sentence

            // Relationships
            MERGE (p)-[:HAS_CLAIM]->(c)
            MERGE (c)-[:SUPPORTED_BY]->(e)
            MERGE (e)-[:EVIDENCE_FOR_QUESTION {question: $question, question_hash: $question_hash}]->(c)

            // Entities the claim mentions
            FOREACH (ent IN $entities |
              MERGE (n:Entity {key: ent.key})
                ON CREATE SET n.name = ent.name
              MERGE (c)-[:MENTIONS]->(n)
            )
            """,
            paper_id=item.paper_id,
            source=item.source,
            claim=item.claim,
            evidence_sentence=item.evidence_sentence,
            chunk_index=item.chunk_index,
            question=question,
            question_hash=q_hash,
            text_hash=evidence_hash(item.evidence_sentence),
            entities=entities,
        )
