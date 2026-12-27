"""Tests that need no API key: the model's answers are written by hand."""

import pandas as pd
import pytest

from agent_coder.agents import CodeExecutor, FileAccessAgent
from streamlit_app.services.metadata_service import MetadataService
from streamlit_app.utils.error_handler import ErrorHandler
from streamlit_app.utils.markdown_processor import process_markdown_for_html

DATASETS = [
    {"filename": "sales_data.csv", "summary": "Sales by region and product", "description": "date, region, sales_amount"},
    {"filename": "iris.csv", "summary": "Flower measurements", "description": "sepal and petal length, species"},
]

FIND_FILE = """
from pathlib import Path
import pandas as pd
path = next(p for p in [Path("iris.csv"), Path("input_files/iris.csv")] if p.exists())
df = pd.read_csv(path)
"""


@pytest.fixture
def executor(monkeypatch):
    """The real executor on the host backend, without the model that repairs the code."""
    monkeypatch.delenv("USE_DOCKER_BACKEND", raising=False)
    agent = CodeExecutor.__new__(CodeExecutor)
    agent.max_attempts = 3
    return agent


@pytest.mark.parametrize(
    "question, expected",
    [("total sales per region", "sales_data.csv"), ("compare petal length by species", "iris.csv")],
)
def test_keyword_search_picks_the_right_dataset(question, expected):
    match = FileAccessAgent._find_file_with_keywords(None, question, DATASETS)
    assert match["filename"] == expected


def test_keyword_search_returns_nothing_without_a_match():
    assert FileAccessAgent._find_file_with_keywords(None, "xyzzy", DATASETS) is None


def test_generated_code_runs_on_a_dataset(executor):
    code = FIND_FILE + "print('rows', len(df))"
    state = executor({"python_code": code, "filename": "iris.csv"})
    assert "rows 150" in state["execution_result"]
    assert "Execution successful" in state["execution_result"]


def test_broken_code_is_repaired_and_run_again(executor, monkeypatch):
    errors = []

    def fake_model(code, error):
        errors.append(error)
        return "print('repaired')"

    monkeypatch.setattr(executor, "_refine_code", fake_model)
    state = executor({"python_code": "raise ValueError('first attempt')", "filename": None})
    assert len(errors) == 1
    assert state["python_code"] == "print('repaired')"
    assert "Attempt 2" in state["execution_result"]


def test_repairs_stop_after_three_attempts(executor, monkeypatch):
    calls = []
    monkeypatch.setattr(executor, "_refine_code", lambda code, error: calls.append(1) or code)
    state = executor({"python_code": "raise ValueError('always')", "filename": None})
    assert len(calls) == 2
    assert "Attempt 3" in state["execution_result"]
    assert "Execution successful" not in state["execution_result"]


def test_no_silent_fallback_to_the_host(executor, monkeypatch):
    monkeypatch.setenv("USE_DOCKER_BACKEND", "true")
    monkeypatch.setattr("agent_coder.agents.os.path.exists", lambda _: False)
    with pytest.raises(RuntimeError, match="Docker was not found"):
        executor._execute_code("print(1)", None)


@pytest.mark.parametrize(
    "answer",
    ['{"summary": "ok"}', '```json\n{"summary": "ok"}\n```', 'Here it is: {"summary": "ok"} Enjoy!'],
)
def test_json_is_found_in_model_answers(answer):
    assert MetadataService._extract_json_from_response(None, answer) == {"summary": "ok"}


def test_metadata_without_a_model():
    metadata = MetadataService._get_fallback_metadata(None, pd.DataFrame({"a": [1, 2]}), "x.csv")
    assert metadata["summary"] == "x.csv dataset with 2 rows"


def test_rate_limit_errors_are_recognised():
    assert ErrorHandler.is_rate_limit_error(Exception("429 RESOURCE_EXHAUSTED"))
    assert not ErrorHandler.is_rate_limit_error(Exception("file not found"))


def test_embedded_charts_are_made_responsive():
    html = process_markdown_for_html("<img src='data:image/png;base64,AAAA'>")
    assert "max-width: 100%" in html
    assert "data:image/png;base64,AAAA" in html
