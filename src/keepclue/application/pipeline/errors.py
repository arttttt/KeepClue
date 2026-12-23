"""Errors raised while assembling or running a pipeline."""


class PipelineError(Exception):
    """A pipeline was mis-assembled or a stage broke its contract."""
