import pytest

import app.ingestion.tex_source as tex_source_module


@pytest.fixture(autouse=True)
def _reset_tex_result_cache():
    tex_source_module._TEX_RESULT_CACHE.clear()
    tex_source_module._PREPARED_TEX_CACHE.clear()
    yield
    tex_source_module._TEX_RESULT_CACHE.clear()
    tex_source_module._PREPARED_TEX_CACHE.clear()
