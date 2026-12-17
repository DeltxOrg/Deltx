# Deltx — Agent Instructions

## Project Identity & Scope

Deltx is a PhD research prototype (with product ambitions) that predicts software quality decay in Python repositories. It combines AI authorship detection, SQUALE-inspired quality scoring, PatchTST time-series forecasting, and SHAP explainability into a unified pipeline. Every analyzed commit is encoded as a 15-dimensional numeric vector (`CommitDataVector`) that feeds the forecasting model.

**Hard scope constraint:** Python repositories only. No multi-language generalization.

## Pipeline Status & Repository Layout

```text
.
├── AGENTS.md                  # Canonical cross-agent instructions (imported by CLAUDE.md)
├── CLAUDE.md                  # Thin @AGENTS.md shim for Claude Code
├── pyproject.toml             # uv / PEP 621 config, CLI scripts, ruff/mypy/pytest config
├── uv.lock                    # Committed cross-platform lockfile
├── .python-version            # Pinned Python 3.12 for uv
├── .env.example               # SONAR_HOST_URL / SONAR_TOKEN template
├── extract_ai_confidence.py   # Script shim -> deltx.extraction.cli:main
├── visualize_ai_confidence.py # Script shim -> deltx.extraction.visualize:main
├── docker/sonarqube/
│   └── compose.yaml           # Local sonarqube:latest stack (project: deltx-sonarqube-current)
├── docs/
│   ├── detection/README.md    # Stage 2 specification and empirical findings
│   ├── extraction/README.md   # Stage 1 AI-only Parquet + visualization guide
│   └── scoring/README.md      # Full 15-feature dataset, Docker/SonarQube, and SQUALE guide
├── src/deltx/
│   ├── common/                # Shared config, constants, exceptions, models, process, settings
│   │   ├── config.py          # DeltxConfig (DELTX_ env prefix)
│   │   ├── constants.py       # Checkpoint facts, file-scope constants, Parquet columns
│   │   ├── exceptions.py      # DeltxError hierarchy
│   │   ├── models.py          # CommitDataVector (canonical 15-D feature model)
│   │   ├── process.py         # run_process(): shell=False subprocess boundary + secret redaction
│   │   └── settings.py        # PrefixedSettings: namespace-isolated .env loading
│   ├── extraction/            # Stage 1: Git history, filtering, topology, dataset export [implemented]
│   │   ├── git_history.py     # Clone, branch resolution, reverse-topo traversal, blob decoding
│   │   ├── checkpoints.py     # Isolated shared clone, rename-aware diffs, ancestral churn
│   │   ├── semantics.py       # Conservative AST/token semantic fingerprinting
│   │   ├── topology.py        # Static Python import graph, PageRank, ECDF percentiles
│   │   ├── models.py          # CommitRow (AI-only Parquet schema)
│   │   ├── pipeline.py        # CommitAiConfidenceExtractor (AI-only per-commit orchestration)
│   │   ├── storage.py         # Atomic Parquet persistence and --resume support
│   │   ├── dataset.py         # Full 15-feature CSV + metadata sidecar orchestration
│   │   ├── visualize.py       # Static PNG chart generation (deltx-visualize)
│   │   └── cli.py             # CLI entry points: deltx (dataset/extract/sonar) & deltx-extract
│   ├── detection/             # Stage 2: AI Authorship Detection [implemented]
│   │   ├── models.py          # DroidLabel, ClassDistribution, File/CommitAnalysisResult
│   │   ├── modeling.py        # Local TLModel architecture + strict checkpoint loading
│   │   ├── detector.py        # AST-aligned chunking + single-sample DroidDetect scoring
│   │   ├── inference.py       # AIDetectionInference: skip rules + LOC-weighted commit scoring
│   │   └── cli.py             # deltx-detect (analyze, analyze-dir)
│   ├── scoring/               # Stage 3: SQUALE-inspired quality scoring [implemented]
│   │   ├── models.py          # Severity, Dimension, IssueType, CleanCodeAttribute, RuleCatalog, Analysis
│   │   ├── config.py          # ScoringConfig (PYTHON_RESEARCH_BASELINE_V3), frozen mappings
│   │   ├── sonarqube/         # DockerSonarQubeManager, DockerSonarScanner, SonarQubeClient, SonarConfig
│   │   └── squale/            # Pure formulas.py and engine.py (issue mapping + 4-score aggregation)
│   ├── prediction/            # Stage 4: PatchTST forecasting [planned stub]
│   └── interpretation/        # Stage 5: SHAP explainability over 15-D vector [planned stub]
└── tests/                     # Offline-by-default unit/integration suite (common, detection, extraction, scoring)
```

## Technology Stack & Critical Version Constraints

- **Implemented runtime:** Python 3.12, `uv`, PyTorch (`>=2.3,<3`), HuggingFace Transformers (`>=4.48,<5`), `huggingface-hub` (`>=0.23`), Pydantic v2 (`>=2.7,<3`), `pydantic-settings` (`>=2.3,<3`), Click (`>=8.1,<9`), Rich (`>=13.7,<14`), pandas (`>=2.2,<3`), pyarrow (`>=24.0`), numpy (`>=2.0,<3`), scipy (`>=1.13,<2`), scikit-learn (`>=1.4,<2`), networkx (`>=3.3,<4`), matplotlib (`>=3.8,<4`), tqdm (`>=4.65`), and Docker (`sonarqube:latest` + `sonarsource/sonar-scanner-cli:latest`).
- **Planned (Stages 4–5, not yet in `pyproject.toml`):** PatchTST forecasting and SHAP explainability.
- **Dev & CI:** `pytest`, `pytest-cov`, `ruff`, `mypy` (`strict = true` + `pydantic.mypy`), `hypothesis`, `pre-commit`, GitHub Actions (`.github/workflows/ci.yml`).

> **Do not break these dependency pins:**
> - **`pyarrow >= 24.0` (floor, not cap) & `numpy >= 2.0,<3`:** Earlier pyarrow releases (16.x confirmed) bundle DLLs that break `import torch` on Windows (`WinError 1114` on `c10.dll`) once pandas auto-imports pyarrow, while `pyarrow >= 26` requires NumPy 2.0+ at runtime.
> - **`transformers >= 4.48,<5`:** ModernBERT requires `>= 4.48`; version 5 removes `build_inputs_with_special_tokens`, which `DroidDetector._forward` uses.
> - **`huggingface-hub >= 0.23` and `tqdm >= 4.65` (floors, not caps):** Capping these pins `transformers` to outdated releases.
> - **Never add `sentence-transformers` as a runtime dependency:** Only needed for training-time triplet loss, which inference omits.

## Commands

```bash
# Environment setup
uv sync                                 # Default PyPI torch + dev dependencies from uv.lock
uv sync --extra cpu                     # CPU-only torch (also used by CI)
uv sync --extra cu118                   # CUDA 11.8 torch (<2.8; supports Pascal sm_61 GPUs)
uv sync --extra cu126                   # CUDA 12.6 torch (also available: --extra cu128)
# Note: when synced with a torch extra, pass --extra <name> or --no-sync to `uv run`.

# Quality checks (run before committing)
uv run pytest --cov-fail-under=80       # Default offline suite (addopts includes -m 'not slow')
uv run ruff check .                     # CI checks src/; check full repo locally
uv run ruff format --check .
uv run mypy src tests                   # CI checks src/; check src + tests locally

# Opt-in heavy / live tests
uv run pytest -m slow                   # Downloads ~569 MB DroidDetect checkpoint; verifies label order
DELTX_RUN_SONAR_INTEGRATION=1 uv run pytest tests/scoring/test_integration.py

# Stage 2: AI detection CLI
uv run deltx-detect analyze --file path/to/module.py [--verbose]
uv run deltx-detect analyze-dir --dir path/to/package [--verbose]

# Stage 1 + 3: Full 15-feature dataset CSV + SonarQube lifecycle
uv run deltx sonar up                   # Starts sonarqube:latest using SONAR_HOST_URL from .env
uv run deltx dataset /path/to/repo --output dataset.csv [--no-filter] [--scoring-config cfg.json] [--device auto|cpu|cuda]
uv run deltx sonar down                 # Stops managed stack, preserves volumes

# Stage 1: AI-only Parquet extraction + visualization
uv run deltx extract --repo-url <url> --output out.parquet [--branch main] [--device auto|cpu|cuda] [--resume partial.parquet] [--verbose]
uv run deltx-extract ...                # Equivalent entry point (or: uv run python extract_ai_confidence.py ...)
uv run deltx-visualize --input out.parquet [--output-dir dir] [--rolling-window 20] [--bins 20] [--min-author-commits 3] [--dpi 130]
```

## Load-Bearing Engineering Invariants

### Stage 2 — AI Authorship Detection (`deltx.detection`)

Full specification and empirical findings: [docs/detection/README.md](docs/detection/README.md).

- **Fixed pre-trained component:** Wraps `project-droid/DroidDetect-Base-Binary` (`answerdotai/ModernBERT-base` backbone, 149M params, 8,192-token context). Deltx does not train or re-evaluate a detector.
- **Checkpoint loading contract (`detection/modeling.py`):**
  - No `auto_map` or modeling file ships on HF — `AutoModelForSequenceClassification` cannot load it. Build `TLModel` locally with an `AutoModel.from_config` ModernBERT container (`reference_compile = False`) and load `pytorch_model.bin` via `torch.load(..., weights_only=True)`.
  - **`projection_dim` is `256` (768 → 256 → 2), NOT `128`.** Both `config.json` and the model card misreport 128; actual tensors are `text_projection.weight (256, 768)` and `classifier.weight (2, 256)`.
  - **272 tensors in file:** Filter out only `additional_loss.*` (134 aliased training-time triplet-loss tensors) and load the remaining **138 tensors with `strict=True`**. Never use blanket `strict=False`.
- **Unmasked mean pooling — never batch with padding:** `TLModel.forward` uses `hidden.mean(dim=1)` (matching training). Do **not** "fix" this to mask-aware pooling (it shifts the operating point), and do **not** add a batch-size knob or padded batching (padding contaminates predictions). Score one sequence per forward pass.
- **Labels & score:** `0 = HUMAN_GENERATED`, `1 = MACHINE_GENERATED` (broad: generated, refined, and adversarial; no `MACHINE_REFINED` channel exists downstream). `ai_confidence_pct = 100 * (1 - P(HUMAN_GENERATED))` — raw ordinal softmax mass, not a calibrated probability. Always retain the full `ClassDistribution`. `tests/detection/test_checkpoint_integration.py` pins label ordering against real weights.
- **Whole files & AST chunking (`detection/detector.py`):** Never feed short fragments or diff hunks (decontextualization spikes false positives; dedenting makes it worse). `split_into_chunks` cuts on **non-overlapping top-level AST statement boundaries** and falls back to overlapping sliding token windows (`chunk_stride=4096`) only when source fails to parse or a single top-level block exceeds `max_sequence_length`. Chunks combine by token-count weighting.
- **Skip & unscored rules (`detection/inference.py`):** Skip non-`.py`, `setup.py`, `conftest.py`, and `__pycache__`. Files with 0 non-comment code lines or `< min_tokens_to_score` (default 10) tokens are returned unscored and excluded from commit averaging. Unparseable files still score via fallback token windows if they meet line/token floors. Commits with nothing scorable return `0.0` in `CommitAnalysisResult` (and `NaN` in AI-only Parquet extraction).
- **No module-local SHAP:** Explainability belongs exclusively in Stage 5 over the 15-D vector.
- **CPU throughput:** ~2.5 commits/min on CPU (quadratic attention); keep the module importable and free of CLI-only state for GPU notebook bulk runs.

### Stage 1 & 3 — Extraction, SonarQube & SQUALE Scoring (`deltx.extraction`, `deltx.scoring`)

Full guides: [docs/extraction/README.md](docs/extraction/README.md) and [docs/scoring/README.md](docs/scoring/README.md).

- **Module boundaries:**
  - `scoring/sonarqube/`: Docker lifecycle, scanner invocation, paginated HTTP client, and `RuleCatalog` caching.
  - `scoring/squale/`: Pure mathematical formulas (`formulas.py`) and pure scoring engine (`engine.py`) with zero I/O.
  - `extraction/`: Git traversal, isolated shared clones, AST/token semantic filtering, static import graph, detector invocation (`AIDetectionInference.analyze_commit`, whose `ai_confidence_pct` is already a percentage — never rescale it), CSV/Parquet export, and visualization.
- **Git & temporal hygiene:**
  - `deltx dataset` creates a temporary `--shared --no-checkout` clone (never writes to the user's `.git`, index, worktrees, or working tree), captures `HEAD` once, rejects shallow repos, and traverses `git log -z --reverse --topo-order` (ancestors before descendants).
  - First-parent diffs (`git diff-tree --root ... --find-renames`) and rename-aware ancestral churn (`H=50`, `delta=0.9`) over all prior first-parent checkpoints (including filtered ones) — never leak current, future, or sibling-branch data.
  - Default semantic filter (`extraction/semantics.py`) strips comments, formatting, and recognized module/class/function/async-function docstrings (falling back to tokens, then raw source on parse/tokenize failures). `--no-filter` / `-no-filter` includes every reachable commit.
  - Topology (`extraction/topology.py`) is a **static Python import graph**, not a runtime call graph. `avg_pagerank_centrality` averages raw PageRank over meaningfully changed files (0.0 for deleted/excluded files or commits with no meaningful Python changes, even under `--no-filter`). ECDF uses upper ranks (`bisect_right`).
- **SonarQube infrastructure:**
  - Uses `sonarqube:latest` (Community Build 25+ / Server 2025+) and `sonarsource/sonar-scanner-cli:latest` (pulled once per analyzer and pinned by immutable `sha256:` image ID for the entire run).
  - `SONAR_HOST_URL` in `.env` drives API URL, Docker loopback binding, web context, and scanner routing (`host` network on Linux, `host.docker.internal` on Docker Desktop). Never bypass `deltx sonar up/down` without derived env vars.
  - Never send `SONAR_TOKEN` in CLI argv (use temporary `0600` `scanner.properties` + `run_process(..., secrets=(token,))`); reject HTTP redirects; wait for Compute Engine `SUCCESS`; verify latest `analysisId`, server version, and Python quality profile before and after collection; partition by file above Sonar's 10,000-issue cap rather than truncating.
  - Required measures (`ncloc`, `cognitive_complexity`, `duplicated_lines_density`, and MQR `software_quality_maintainability_remediation_effort` falling back to `sqale_index`) must be present — including on empty snapshots; never invent zeros for missing data.
- **Scoring model (`PYTHON_RESEARCH_BASELINE_V3`, `MQR_EFFICIENT_V2`):**
  - Prefer MQR impacts (`INFO/LOW/MEDIUM/HIGH/BLOCKER` → `INFO/MINOR/MAJOR/CRITICAL/BLOCKER`, ordinal weights 1–5). Map `MAINTAINABILITY→MAINTAINABILITY`, `RELIABILITY→CORRECTNESS`, `SECURITY→SECURITY`. Deduplicate repeated impacts per dimension by max severity. Legacy type fallbacks (`BUG`, `VULNERABILITY`/`SECURITY_HOTSPOT`, `CODE_SMELL`) apply only when modern impacts are absent.
  - **Efficiency is additive iff** authoritative active Python rule metadata has `cleanCodeAttribute == EFFICIENT` (scored at the issue's strongest modern impact severity, or legacy severity if impacts absent). `RuleCatalog` is cached per profile outside the engine; missing rule metadata or zero active `EFFICIENT` rules must raise `ConfigurationError`. `rule_overrides` may scale already-mapped dimensions in `(0, 1]`, never invent dimensions.
  - Dynamic risk: `W = M * S * [1 + rho * (alpha * F' + beta * C' + gamma * CH')]` (`F'` and `CH'` use bounded log `ln(1+x)/(1+ln(1+x))`; `C'` uses ECDF).
  - Individual mark: `IM = 3 * (1 - clip(W / (5 * (1 + rho)), 0, 1)^kappa)`.
  - Nonlinear SQUALE: `score_d = clip((100/3) * (-ln(weighted_mean(lambda^(-IM))) / ln(lambda)), 0, 100)` (`lambda=9` baseline, configurable per dimension; provisional baseline, not empirically calibrated).
  - Maintainability first aggregates all `MAINTAINABILITY` issue marks into one 0–3 issue practice mark, then combines four practices via nonlinear SQUALE: issue practice (`maintainability_issue_omega=1`), `metric_mark(debt/KLOC, tau=1000)`, `metric_mark(cognitive_complexity/KLOC, tau=100)`, and `metric_mark(duplicated_lines_density, tau=5)` where `metric_mark(x) = 3 / (1 + (x/tau)^k)`.

### Canonical Data Contracts

`CommitDataVector` (`src/deltx/common/models.py`) has exactly 15 ordered numeric fields:

| Idx | Field | Notes |
|-----|-------|-------|
| 0–3 | `score_maintainability`, `score_correctness`, `score_security`, `score_efficiency` | `[0, 100]` |
| 4 | `ai_confidence_pct` | `[0, 100]` (`0.0` fallback when no scorable files; check sidecar `ai_evidence`) |
| 5–7 | `loc_added`, `loc_deleted`, `files_modified_count` | Non-negative ints (Python changes) |
| 8 | `avg_pagerank_centrality` | `[0, 1]` |
| 9–12 | `density_blocker_issues`, `density_critical_issues`, `density_major_issues`, `density_minor_issues` | Per KLOC; each issue counted once at max impact severity (`INFO` omitted here, still scored) |
| 13 | `cognitive_complexity` | Raw project-level Sonar measure (SQUALE normalizes per KLOC internally) |
| 14 | `duplication_density` | Sonar `duplicated_lines_density` percentage `[0, 100]` |

- **Dataset CSV (17 columns):** `repository` (directory name only), `commit_hash` (full Git SHA), followed by the 15 `CommitDataVector` fields. Identifiers are for grouping/traceability only — never feed them as transformer channels and never sort by commit hash (preserve reverse-topological order within each repository).
- **Metadata sidecar (`<output>.metadata.csv`, 23 columns):** Full resolved `repository` path, `commit_sha`, `first_parent_sha`, traversal/filter flags, Sonar/scanner/profile/config provenance, `ai_evidence`, `unmapped_rules`, and `python_version`. Staged and published as a pair; no resume for `deltx dataset` (resume exists for AI-only `deltx extract` Parquet every `CHECKPOINT_INTERVAL=25` commits).

## Configuration Architecture

Configuration is split across three typed models (do not hardcode paths or thresholds):
- `DeltxConfig` (`common/config.py`, `DELTX_` prefix) — detector repo, cache dir, device, sequence/chunk/token limits, seed.
- `SonarConfig` (`scoring/sonarqube/config.py`, `SONAR_` prefix) — `SONAR_HOST_URL`, `SONAR_TOKEN`, scanner image, timeouts, compose file.
- `ScoringConfig` (`scoring/config.py`, loaded via `--scoring-config` JSON) — SQUALE hyperparameters, weights, churn/PageRank settings.

`DeltxConfig` and `SonarConfig` both inherit `PrefixedSettings` (`common/settings.py`) so they share `.env` safely while enforcing `extra="forbid"` to catch typos.

## Coding Conventions & Testing Rules

- **Strict typing:** Annotate all function signatures and return types (`mypy --strict`, `ANN` ruff rules).
- **Models:** Pydantic v2 (`frozen=True`, `extra="forbid"`, `allow_inf_nan=False` where appropriate) for validated configs/schemas; `@dataclass(frozen=True)` for internal domain records.
- **Docstrings:** Google-style docstrings on all public functions and classes.
- **Style & imports:** Ruff `line-length = 88`, rules `E, F, I, N, W, UP, ANN, S, B` (`isort` order: stdlib → third-party → local).
- **Logging & CLI output:** Use `logging` (with `RichHandler` in CLIs) for diagnostics and `rich.console.Console` or `click.echo` for CLI output — never use bare `print()`.
- **Errors & subprocesses:** No bare `except:`; raise custom subclasses of `DeltxError` (`common/exceptions.py`); run external processes via `common.process.run_process` (`shell=False`, explicit timeout, secret redaction).
- **Paths & constants:** Always use `pathlib.Path` (never string path concatenation); put invariant constants in UPPER_SNAKE_CASE in `common/constants.py`.
- **Offline test guarantee:** Default `pytest` must **never** download the 569 MB checkpoint or require Docker. Mock the detector/SonarQube; mark real-weight tests `@pytest.mark.slow` (keep `-m 'not slow'` in `pyproject.toml` `addopts`) and real-Docker tests behind `DELTX_RUN_SONAR_INTEGRATION=1`. Maintain `>= 80%` test coverage.
