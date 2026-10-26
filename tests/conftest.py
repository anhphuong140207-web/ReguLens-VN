import pytest

from src import analysis


@pytest.fixture(autouse=True)
def isolate_analysis_runtime():
    analysis.clear_analysis_cache()
    analysis._GEMINI_QUOTA_UNTIL = 0
    yield
    analysis.clear_analysis_cache()
    analysis._GEMINI_QUOTA_UNTIL = 0
