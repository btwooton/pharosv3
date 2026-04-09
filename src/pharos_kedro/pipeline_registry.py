"""Project pipelines."""
from __future__ import annotations

from kedro.pipeline import Pipeline

import pharos_kedro.pipelines.pharos_raw_initial_processing as idp


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """

    pharos_raw_idp_pipeline = idp.create_pipeline()

    return {
        "pharos_raw_idp_pipeline": pharos_raw_idp_pipeline,
        "__default__": pharos_raw_idp_pipeline
    }


