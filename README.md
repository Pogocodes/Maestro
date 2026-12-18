# Maestro

### A local, adaptive multi-agent workflow for turning requirements into reviewed software artifacts.

Maestro takes a natural-language request, breaks it into dependent tasks, assigns each task to a role configured for that work, and coordinates execution and review using a local [Ollama](https://ollama.com/) model. Its planner, developer, and QA agents share one model while using separate prompts and responsibilities.

<p align="center">
  <strong>Plan → Build → Review → Recover</strong><br>
  Local-first · Dependency-aware · Built in Python
</p>

---

## How it works

```mermaid
flowchart LR
    A[Requirement] --> B[Planner agent]
    B --> C[Task graph]
    C --> D[Capability-based routing]
    D --> E[Developer agent]
    E --> F[QA review]
    F -->|Pass| G[Validated artifacts]
    F -->|Fail| H[Retry, reassign, or replan]
    H --> E
```

Maestro builds on a dependency-aware task graph and a shared blackboard. It tracks task status, synchronizes newly added context, routes tasks according to agent capabilities, and uses review outcomes to choose a recovery path. Website smoke checks use deterministic local checks for HTML structure, linked assets, and in-page anchors.

## Highlights

- **Dynamic planning:** Convert a plain-language request into a validated task graph.
- **Role-based agents:** Planner, developer, and QA roles share one local model with distinct prompts.
- **Capability-aware routing:** Match tasks to agent profiles using completeness, relevance, and confidence scores.
- **Failure recovery:** Retry generation errors, reassign mismatched work, and replan affected dependencies.
- **Local-first inference:** Send model requests to Ollama on your machine; no cloud API is required.
- **Artifact generation:** Save generated files to a project workspace and preview generated websites locally.

## Get started

### Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download) installed and running
- A model available in Ollama (the default is `qwen3:8b`)

Pull the default model and start Ollama:

```bash
ollama pull qwen3:8b
ollama serve
```

In another terminal, from the project directory:

```bash
python main.py
```

Press Enter to run the built-in demonstration, or enter your own software requirement. You can also pass a requirement directly:

```bash
python main.py --requirement "Build a responsive landing page for a neighborhood bakery"
```

Generated artifacts are written to the workspace. For website projects, Maestro starts a local preview at [http://localhost:8000](http://localhost:8000); press Ctrl+C to stop it.

## Configuration

Maestro reads these environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `qwen3:8b` | Model shared by all agent roles |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |

Set them in your shell before launching Maestro. The `.env.example` file documents the same settings; automatic `.env` loading is not enabled by default.

## Run tests

The core and LLM integration use Python's standard library. Run the test suites with:

```bash
python -m unittest test_maestro_core.py -v
python -m unittest discover -s tests -v
```

The deterministic tests do not require a live Ollama server. To check local model connectivity, run:

```bash
python test_ollama.py
```

## Project layout

```text
.
├── agents/                 # Planner, developer, and QA roles
├── llm/                    # Ollama client
├── orchestration/          # Task adapter, registry, execution, artifact and frontend checks
├── tests/                  # Integration and agent tests
├── maestro_core.py         # Task graph, blackboard, matching and recovery primitives
├── main.py                 # Interactive CLI
├── test_maestro_core.py    # Core orchestration tests
└── test_ollama.py          # Ollama connectivity check
```

## Current scope

Maestro currently provides a command-line orchestration demo, local Ollama integration, artifact generation, agent review, recovery routing, and deterministic frontend smoke checks. Persistent storage, a web dashboard, an API server, sandboxed execution, and retrieval-augmented memory are possible future extensions.

## License

No license has been added yet. Until one is included, standard copyright restrictions apply.
