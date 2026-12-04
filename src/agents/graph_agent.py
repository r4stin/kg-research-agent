# src/agents/graph_agent.py
"""Graph expansion step: related evidence from Neo4j for the retrieved chunks."""
from typing import List

from src.kg.kg_client import Neo4jClient
from src.models.agent_messages import RetrievedContext
from src.models.evidence import EvidenceItem
from src.utils.dedup_evidence import evidence_hash


def run_graph_expansion(
    ctx: RetrievedContext,
    already_have: List[EvidenceItem],
    limit: int = 5,
) -> List[EvidenceItem]:
    """Return up to `limit` graph evidence items linked to the retrieved chunks, excluding `already_have`."""
    seeds = [(c.paper_id, c.chunk_index) for c in ctx.chunks]
    have = {(i.paper_id, evidence_hash(i.evidence_sentence)) for i in already_have}

    client = Neo4jClient()
    try:
        related = client.related_evidence(seeds, limit=limit + len(have))
    finally:
        client.close()

    fresh = [r for r in related if (r.paper_id, evidence_hash(r.evidence_sentence)) not in have]
    return fresh[:limit]
