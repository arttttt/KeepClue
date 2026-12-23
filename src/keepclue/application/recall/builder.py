"""Assemble the recall pipeline: embedder -> reranker -> generator, the refinements optional.

The gather stage retrieves the query-relevant memories with the embedder (the relevance step,
always present). With a reranker it inserts ``RerankStage`` to re-order that gather by the
query; with a generator it appends ``SynthesizeStage`` for a written answer. Without a
generator recall is the structured grouping — the same degradation philosophy as consolidation
(each refinement earns its place when its model is configured).
"""
from __future__ import annotations

from llmkit.ports.generator import Generator
from llmkit.ports.reranker import Reranker

from keepclue.application.fusion.fuser import Fuser
from keepclue.application.pipeline.pipeline import Pipeline
from keepclue.application.ports.embedder import TextEmbedder
from keepclue.application.ports.memory_repository import MemoryRepository
from keepclue.application.recall.assemble_stage import AssembleStage
from keepclue.application.recall.bundle import RECALL, RecallBundle
from keepclue.application.recall.gather_stage import GatherStage
from keepclue.application.recall.rerank_stage import RerankStage
from keepclue.application.recall.request import RECALL_REQUEST, RecallRequest
from keepclue.application.recall.synthesize_stage import SynthesizeStage


def build_recall_pipeline(
    repository: MemoryRepository,
    embedder: TextEmbedder,
    fuser: Fuser,
    *,
    reranker: Reranker | None = None,
    generator: Generator | None = None,
    top_k: int = 20,
    max_tokens: int = 512,
) -> Pipeline[RecallRequest, RecallBundle]:
    stages = [GatherStage(repository, embedder, fuser)]
    if reranker is not None:
        stages.append(RerankStage(reranker, top_k=top_k))
    stages.append(AssembleStage())
    if generator is not None:
        stages.append(SynthesizeStage(generator, max_tokens=max_tokens))
    return Pipeline(stages, intake=RECALL_REQUEST, produces=RECALL)
