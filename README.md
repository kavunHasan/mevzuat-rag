# mevzuat-rag

Question answering over Turkish legislation where every sentence of the answer cites the article (madde) and paragraph (fıkra) it comes from, a verifier removes sentences the cited text does not support, and the system says "Mevzuatta bunu bulamadım" when the corpus has no answer. Retrieval is hybrid (BM25 + dense vectors in Qdrant, fused and reranked), a tool-using agent follows cross-references between articles, the embedding model is fine-tuned on the corpus, and a CI gate fails the build when retrieval quality drops.

**Demo:** [kavunhasan.github.io/mevzuat-rag](https://kavunhasan.github.io/mevzuat-rag/), a static version (Turkish UI) with recorded answers and the evaluation results, served from GitHub Pages. The full system runs locally with `docker compose up` (see [Quickstart](#quickstart)).

![Answer with clickable citations, verifier badge and retrieved articles](docs/answer.jpg)

## Problem

Legal questions from ordinary people ("İnternetten aldığım ürünü kaç gün içinde iade edebilirim?") have exact answers in statute text, but the text is long, cross-referenced ("7 nci maddede öngörülen şartlar çerçevesinde…") and split between a law and its regulations. A chatbot that paraphrases from memory invents durations and article numbers. This project answers only from the statute, shows where each sentence comes from, checks that claim against the cited text, and measures how often all of that works.

## How it works

```mermaid
flowchart LR
    A[mevzuat.gov.tr<br/>8 laws and regulations] -->|fetch.py<br/>robots.txt, cache, manifest| B[data/raw/*.html.gz]
    B -->|parse.py| C[996 articles<br/>stable ids kvkk/m5/f2]
    C -->|chunk.py<br/>madde / fıkra groups| D[1,140 chunks<br/>with outline header]
    D --> E[BM25<br/>Turkish normalization]
    D -->|multilingual-e5-small<br/>base or fine-tuned| F[(Qdrant)]
    Q[question] --> E & F
    E & F -->|reciprocal rank fusion| G[cross-encoder rerank<br/>mMiniLM, local]
    G -->|low score| X[Mevzuatta bunu bulamadım]
    G --> H[agent: Claude / Ollama / extractive<br/>tools: search, get_article,<br/>define, effective_date]
    H --> V[citation verifier<br/>ids shown? numbers? support?]
    V --> API[FastAPI + SSE] --> UI[web UI]
```

**Corpus.** KVKK (6698), Tüketicinin Korunması Hakkında Kanun (6502), İş Kanunu (4857), Türk Borçlar Kanunu (6098), and four regulations issued under them (deletion and destruction of personal data, distance contracts, warranty certificates, annual paid leave). The consolidated texts come from the official database [mevzuat.gov.tr](https://www.mevzuat.gov.tr); legislative texts are outside copyright under Law No. 5846 art. 31. The fetcher reads `robots.txt` first (it only lists `Noindex` paths, none of them ours) and skips anything listed, makes one request every few seconds, and stores the raw pages gzip-compressed with source URL, retrieval date and SHA-256 in `data/raw/manifest.json`, so everything downstream rebuilds offline. CI checks that the parsed corpus rebuilds byte-for-byte from the raw pages.

**Structure.** The parser turns Word-exported HTML into document → section (kısım/bölüm/ayırım) → madde → fıkra → bent, with stable ids: `kvkk/m5` (article 5), `kvkk/m5/f2` (its second paragraph), `is/gm1` (provisional article 1), `tkhk/m47a` (article 47/A). Laws written in the old style (the Code of Obligations) do not number their paragraphs and title articles with an outline (`A.` › `I.` › `1.`); the outline is kept and put in each chunk's header, e.g. `TBK (6098) Madde 344 – Belirlenmesi [Özel Borç İlişkileri › Kira Sözleşmesi › Konut ve Çatılı İşyeri Kiraları › Kira bedeli]`. Repealed articles are kept for lookup but not indexed. Amendment notes (`(Değişik: 2/3/2024-7499/33 md.)`) are recorded per article.

**Retrieval.** A chunk is a whole article, or for long articles a group of consecutive fıkras (never a cut fıkra). BM25 runs on Turkish-normalized tokens (dotted/dotless i handled, diacritics folded, 5-character prefix stemming, stop words). Dense vectors from multilingual-e5-small live in Qdrant: embedded local mode for development and tests, the Qdrant server in Docker. The two top-50 lists are fused with reciprocal rank fusion and the top 30 are reranked by a local multilingual cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`). The collection stores a fingerprint of the corpus and model, so a changed corpus is re-indexed automatically.

**Agent and answers.** The question and the top passages go to the model with four tools: `search` (optionally within one law), `get_article(law, madde)`, `define(term)` (statutory definitions parsed from "Tanımlar" articles) and `effective_date(law)`. Cross-reference phrases are also resolved in code (`corpus.find_references`), including "Kanunun 5 inci maddesi" in a regulation pointing at its parent law. The loop is capped at 6 tool rounds and each answer's trace is returned and optionally logged. Providers follow the sibling projects: Claude (`claude-opus-5-5`, with server-side refusal fallback) when `ANTHROPIC_API_KEY` is set, a local Ollama model when one is running, otherwise an **extractive baseline** that quotes the best-matching fıkras with their ids and follows cross-references by rule. Everything, tests and CI included, runs without a key.

**Citation verifier.** Each answer sentence must cite at least one fıkra or article id. A sentence is rejected if it has no citation, cites an id the model was never shown, contains a number (digits or Turkish number words: "ondört gün" is 14) that does not occur in the cited text, or shares too few content words with it. Rejected sentences are removed and listed; if nothing supported remains, the answer becomes "Mevzuatta bunu bulamadım." Before any model call, the system abstains when the best reranked passage scores below a threshold calibrated on half of the eval set.

**Embedding fine-tuning.** 2,966 synthetic question→article pairs are generated without an LLM (title templates, definition questions, inverse-cloze spans with the sentence removed from the passage half of the time); with a key, `--llm` adds Claude-written questions. Pairs are **split by law**: training uses TBK, İş Kanunu, TKHK and two regulations; KVKK, its deletion regulation and the distance-contracts regulation are held out entirely. Training is a plain PyTorch loop (InfoNCE over in-batch negatives plus a BM25 hard negative, AdamW, warmup and linear decay) for one epoch on CPU (24 min on a Ryzen 5 5500). The result is mixed; see Results. Weights are not committed (`models/` is git-ignored); `python -m mevzuat_rag.finetune pairs && python -m mevzuat_rag.finetune train` reproduces them with a fixed seed.

**Evaluation.** `eval/questions.jsonl` holds 101 Turkish questions written for this project: 67 direct, 6 definition, 8 cross-reference (the answer needs the referenced article), 8 multi-hop (two articles, sometimes two laws) and 12 unanswerable ones that sound in scope but are not in the corpus (severance pay ceiling, alimony, minimum wage…). Each answerable question lists its gold articles and the facts a correct answer must state (durations, amounts, key terms); `python -m mevzuat_rag.evaluate check` verifies every gold id and fact against the parsed text, and each question was read against the article by hand. CI runs the retrieval evaluation with the real models and fails if any metric falls below `eval/thresholds.json`.

## Results

Full tables, including results by question type: [`reports/eval.md`](reports/eval.md). Corpus retrieved 14 Dec 2026: 8 documents, 996 articles (18 repealed), 1,140 chunks.

**Retrieval** (89 answerable questions, article level, base multilingual-e5-small, CPU):

| Method | R@1 | R@5 | R@10 | MRR | s/query |
|---|---|---|---|---|---|
| BM25 (Turkish-normalized) | 61.2 | 88.2 | 93.8 | 0.769 | <0.01 |
| Dense (Qdrant) | 68.5 | 92.1 | 95.5 | 0.840 | 0.03 |
| Hybrid (RRF) | 70.2 | 90.5 | 96.1 | 0.853 | 0.03 |
| **Hybrid + cross-encoder rerank** | **80.9** | **97.2** | **98.9** | **0.929** | 2.2 |

![Recall@5 and MRR by retrieval method](docs/retrieval.png)

- Reranking is the step that matters: +10.7 points R@1 over hybrid. The cost is ~2 s per query on a laptop CPU (30 candidates).
- Cross-reference questions are the hardest: R@5 is 68.8 for BM25, dense and hybrid alike, and 87.5 with reranking. Those are the questions the agent's `get_article` tool exists for.
- RRF on its own is not better than dense here: dense already beats BM25 on natural questions, and fusing in a weaker list costs a little R@5 while improving MRR.

**Embedding fine-tuning** (one epoch, 2,966 pairs, 24 min on CPU):

| Evaluation set | Model | R@1 | R@5 | MRR |
|---|---|---|---|---|
| Synthetic queries, **held-out laws** (297) | base → fine-tuned | 48.8 → 56.9 | 69.0 → 78.5 | 0.570 → 0.666 |
| Hand-written questions, dense only (89) | base → fine-tuned | 68.5 → 55.6 | 92.1 → 89.3 | 0.840 → 0.747 |
| Hand-written questions, hybrid + rerank (89) | base → fine-tuned | 80.9 → 80.9 | 97.2 → 96.1 | 0.929 → 0.929 |

The fine-tuned model transfers to laws it never saw (+9.5 R@5 on held-out synthetic queries), but it is **worse on the human-written questions**: the template and cloze queries teach it to match titles and copied spans, which is not how people ask. The reranker hides most of the difference. So the system keeps the base model by default, and the fine-tuned one is a measured experiment, not a claimed improvement. The obvious next step is training on natural questions (`finetune pairs --llm` with a key) and scoring against the hand-written set.

**Answers** (101 questions; the extractive baseline, i.e. no LLM, since no key or Ollama was available):

| Provider · mode | Answered | Citation precision | Citation recall | Facts | Faithfulness | "Bulamadım" P / R |
|---|---|---|---|---|---|---|
| extractive · agent | 87/101 | 57.9 | 86.8 | 75.9 | 99.6* | 84.6 / 91.7 |
| extractive · single step | 87/101 | 57.9 | 86.8 | 77.0 | 99.6* | 84.6 / 91.7 |

\* The baseline quotes the statute, so the verifier accepts almost everything; this column is meaningful for LLM answers only.

- Abstention: the rerank-score threshold (−0.37) was picked on the odd-numbered half of the questions and scores F1 0.86 on the even half (precision 0.75, recall 1.00). Over all 101: 11 of the 12 out-of-corpus questions get "Mevzuatta bunu bulamadım", and 2 of the 89 answerable ones are wrongly refused.
- Citation precision is low for the baseline because it quotes three units and some come from neighbouring articles; citation recall (a gold article is cited) is the more useful number here.
- The rule-based agent made tool calls in 52 of 101 questions (86 `get_article` calls following cross-references, 10 `define` lookups), but its fixed quoting rule rarely uses the fetched text: on the 8 cross-reference questions its fact score equals single-step's. That gap is the job of a model that writes the answer, which needs a key: `python -m mevzuat_rag.evaluate answers --provider claude --mode agent`.

## Limitations

- **The LLM rows need a key.** The committed answer metrics come from the extractive baseline: its faithfulness is high by construction (it quotes), and its fact recall is a floor, not what an LLM achieves. Claude numbers appear in the table only after `python -m mevzuat_rag.evaluate answers --provider claude` is run with a key; Ollama was not available on the development machine either.
- **Eight documents.** The corpus is a focused slice of Turkish law. Questions that touch other statutes (social security, tax, the Civil Code, the old İş Kanunu 1475 that still governs severance pay) are answered with "bulamadım" by design, and a question that needs one of those laws plus a corpus law can get a partial answer.
- **The eval set was written by the author**, with the corpus in view. It is small (101 questions), so one question moves recall@5 by about 1.1 points. The abstention threshold is tuned on half of it.
- **The verifier is lexical.** It catches invented numbers, wrong ids and sentences with no overlap, but a fluent sentence that reuses the cited article's words with a changed meaning (a missing "not", a swapped party) can pass. The faithfulness number is the verifier's judgment, not a human's.
- **Point in time.** Texts are as consolidated on mevzuat.gov.tr on the retrieval date in the manifest; later amendments are not reflected until `python -m mevzuat_rag.fetch --refresh`. Answers are not legal advice.
- **Docker is verified in CI only.** The images and the compose smoke test (health, search through the nginx proxy, SSE answer, vectors in Qdrant) run in GitHub Actions; Docker was not installed on the development machine.

## Quickstart

**Docker** (Qdrant + API + UI):

```bash
docker compose up --build           # UI on http://localhost:8080, first start indexes the corpus (~1-2 min)
ANTHROPIC_API_KEY=... docker compose up   # answers by Claude instead of the extractive baseline
```

**Local** (Python 3.11+; Qdrant runs embedded, no server needed):

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml,llm,dev,report]"

uvicorn mevzuat_rag.api:app --port 8000             # UI on http://localhost:8000, API under /api
curl -N "http://localhost:8000/api/ask?q=Deneme%20s%C3%BCresi%20en%20fazla%20ne%20kadar%3F&mode=agent"

pytest -q && ruff check src tests eval              # no model download needed
```

**Pipeline**

```bash
python -m mevzuat_rag.fetch                          # only missing documents; --refresh to re-download
python -m mevzuat_rag.parse && python -m mevzuat_rag.chunk
python -m mevzuat_rag.evaluate check                 # eval set vs corpus
python -m mevzuat_rag.evaluate retrieval             # all retrieval modes -> reports/retrieval.json
python -m mevzuat_rag.finetune pairs && python -m mevzuat_rag.finetune train && python -m mevzuat_rag.finetune report
python -m mevzuat_rag.evaluate retrieval --embedders models/e5-small-mevzuat
python -m mevzuat_rag.evaluate answers --mode agent  # --provider claude|ollama|extractive
python -m mevzuat_rag.report markdown                # reports/eval.md and docs/*.png
python -m mevzuat_rag.report examples && python -m mevzuat_rag.report site   # static demo in _site/
```

Settings (environment): `MEVZUAT_EMBED_MODEL` (a model name or `models/e5-small-mevzuat`), `MEVZUAT_RERANK_MODEL`, `QDRANT_URL` (server) or `QDRANT_PATH` (embedded), `MEVZUAT_LLM=auto|claude|ollama|extractive`, `MEVZUAT_CLAUDE_MODEL`, `OLLAMA_MODEL` / `OLLAMA_HOST`, `MEVZUAT_ABSTAIN_LOGIT`, `MEVZUAT_TRACE_DIR`.

**API.** `GET /api/health`, `GET /api/search?q=&k=&mode=&law=`, `GET /api/article?id=kvkk/m5`, `GET|POST /api/ask` (server-sent events: `retrieval`, `step`, `token`, `verification`, `final`).

**CI** (`.github/workflows/ci.yml`): lint, format check and tests; corpus rebuild check; the retrieval eval gate with the real models; hadolint, image build and a `docker compose` smoke test. `pages.yml` deploys the static demo; enable Pages with source "GitHub Actions" in the repository settings.

## License

Code: MIT. Legislative texts: public, not subject to copyright (FSEK art. 31); source mevzuat.gov.tr.
