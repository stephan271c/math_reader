"""PDF selection alignment utilities."""

from doc_processing.selection.resolution import (
    BASE_SELECTION_RESOLUTION_METHODS,
    SELECTION_RESOLUTION_METHODS,
    BaseSelectionResolutionMethod,
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionMethod,
    SelectionResolutionResult,
    resolve_from_alignment_index,
)

__all__ = [
    "BASE_SELECTION_RESOLUTION_METHODS",
    "SELECTION_RESOLUTION_METHODS",
    "BaseSelectionResolutionMethod",
    "MatchedBlocksByPage",
    "SelectionLineRegion",
    "SelectionOffsets",
    "SelectionResolutionDebugMetrics",
    "SelectionResolutionMethod",
    "SelectionResolutionResult",
    "resolve_from_alignment_index",
]
