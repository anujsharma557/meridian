# Meridian

**Python Codebase Knowledge Graph Tool**

Meridian scans a Python codebase, builds a structured knowledge graph
of every function and class, enriches it with LLM-generated business
summaries, and lets you query dependencies, impact, and architecture
in plain English.

---

## Quick Start

```bash
# 1. Clone and enter the project
cd meridian

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 5. Scan your codebase
python src/cli.py scan ./your_project

# 6. Ask a question
python src/cli.py query ./your_project "how does authentication work?"
```

---

## Commands

| Command | Description |
|---|---|
| `scan <dir>` | Scan a codebase and build the knowledge graph |
| `scan <dir> --full` | Force full rescan (ignore incremental cache) |
| `query <dir> "<question>"` | Ask a natural-language question about the code |
| `impact <dir> <fn_name>` | Show blast radius of changing a function |
| `deps <dir> <fn_name>` | Show all dependencies of a function |
| `dead-code <dir>` | Find functions that are never called |
| `compliance <dir> --approved os,sys` | Check all deps are approved |
| `stats` | Show cache statistics and token savings |
| `clear --all` | Clear all caches |

---

## Architecture

```
meridian/
├── src/
│   ├── parser/
│   │   ├── cst_extractor.py   # tree-sitter CST parsing
│   │   ├── pseudocode.py      # pseudocode conversion + complexity
│   │   └── incremental.py     # file hash tracking
│   ├── graph/
│   │   └── builder.py         # NetworkX knowledge graph
│   ├── llm/
│   │   ├── cache.py           # SQLite summary cache
│   │   └── summariser.py      # batch LLM calls + context injection
│   ├── query/
│   │   └── engine.py          # traversal, impact, Q&A, compliance
│   ├── pipeline.py            # main orchestrator
│   └── cli.py                 # CLI entry point
├── tests/
├── data/cache/                # generated — not committed
├── config.py
├── requirements.txt
└── .env.example
```

---

## The 6 Token-Saving Improvements

| # | Improvement | Saving |
|---|---|---|
| 1 | Pseudocode conversion | ~70% per function |
| 2 | Summary caching | ~95% on repeat scans |
| 3 | Batch LLM calls | 20x fewer API calls |
| 4 | Complexity filter (auto-label trivial) | skip ~40% of functions |
| 5 | Graph context injection | better summaries, same tokens |
| 6 | Incremental parsing | ~10x faster re-scans |

**Combined: ~97% token reduction vs naive approach.**

---

## License
MIT
