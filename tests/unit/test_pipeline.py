"""A pipeline put together in the wrong order is rejected when it is built, not when it runs."""
from __future__ import annotations

import pytest

from keepclue.application.pipeline.context import PipelineContext
from keepclue.application.pipeline.errors import PipelineError
from keepclue.application.pipeline.pipeline import Pipeline
from keepclue.application.pipeline.slot import Slot

INTAKE: Slot[str] = Slot("intake")
NUMBERS: Slot[tuple[int, ...]] = Slot("numbers")
TOTAL: Slot[int] = Slot("total")


class _Produce:
    key = "produce"
    requires: frozenset[str] = frozenset()
    provides = frozenset({NUMBERS.name})

    def run(self, ctx: PipelineContext) -> PipelineContext:
        return ctx.set(NUMBERS, (1, 2, 3))


class _Sum:
    key = "sum"
    requires = frozenset({NUMBERS.name})
    provides = frozenset({TOTAL.name})

    def run(self, ctx: PipelineContext) -> PipelineContext:
        return ctx.set(TOTAL, sum(ctx.get(NUMBERS)))


def test_a_stage_whose_input_no_earlier_stage_produces_is_rejected_on_build():
    with pytest.raises(PipelineError, match="numbers"):
        Pipeline([_Sum(), _Produce()], intake=INTAKE, produces=TOTAL)


def test_a_pipeline_that_never_produces_its_output_is_rejected_on_build():
    with pytest.raises(PipelineError, match="total"):
        Pipeline([_Produce()], intake=INTAKE, produces=TOTAL)
