# Agentic Data Analyst

[![Tests](https://github.com/oelbourki/AgenticDataAnalyst/actions/workflows/tests.yml/badge.svg)](https://github.com/oelbourki/AgenticDataAnalyst/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Ask a question about a CSV file in plain English. An agent picks the dataset, writes the Python, runs it, repairs its own errors and shows you the chart.**

![Results: the generated chart and explanation](assets/msedge_I4NO2Ub53P.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> F[Find the dataset]
    F --> G[Write Python<br/>Gemini]
    G --> E[Run it<br/>codibox]
    E --> C{Worked?}
    C -->|no, up to 3 attempts| R[Repair the code<br/>from the error]
    R --> E
    C -->|yes| S[Charts, tables<br/>and explanation]
```

- **LangGraph** connects the steps.
- **Finding the dataset:** the app uses the one you select. Otherwise the model scores the summary of each dataset against your question, with embeddings and keywords as a fallback.
- **[codibox](https://github.com/oelbourki/codibox)**, my own package, runs the code and returns the charts.
- **Gemini 2.5 Flash Lite** writes the code. OpenAI is used if there is no Gemini key.

## Try it

You need Python 3.10+ and a [Gemini API key](https://aistudio.google.com/app/apikey).

```bash
git clone https://github.com/oelbourki/AgenticDataAnalyst.git
cd AgenticDataAnalyst
pip install -r requirements.txt
echo "GOOGLE_API_KEY=your_key" > .env
streamlit run streamlit_app.py
```

Four sample datasets are included, and you can upload your own. Some questions to start with:

- *Show me the survival rate by passenger class*
- *Compare total sales across regions*
- *Plot sepal length against sepal width, coloured by species*

There is also a command line version: `python -m agent_coder.main`.

## Where the code runs

The model writes the code, so where it runs matters.

| | Host (default) | Docker |
|---|---|---|
| Isolation | **None: the code has your permissions** | Container without network access |
| Works on Streamlit Cloud | Yes | No |
| Use it for | Your own questions, on your own files | Anything open to other people |

To use Docker:

```bash
python scripts/setup_docker.py
export USE_DOCKER_BACKEND=true
```

If Docker is requested but not found, the app stops with an error. It does not run the code on the host instead.

## Tests

```bash
pip install pytest
python -m pytest
```

They cover the dataset search, the run and repair loop with real code execution, and the reading of model answers. They need no API key.

## Not done yet

- There is no measure of how often the answers are correct. Next step: a set of questions with known answers.
- Each question uses one file.

## License

MIT. Made by [Otmane El Bourki](https://oelbourki.com).
