# The `ragcore` package: module map

Import as `from ragcore.<layer> import <module>` (for example `from ragcore.core import config`). File names are the ones used in logs
and in the reports.

## core: settings, model access, bookkeeping
| Module | Purpose |
|---|---|
| `config` | Loads `backend/.env` and holds every setting and feature switch. |
| `turn_ledger` | One record of everything that went wrong or less than right in a turn; `StageFailure` ends a turn with a named message. |
| `Token_tracker` | Token usage per call bag, per query and per session. |
| `llm_client`, `ragcore_llm_client`, `llm_gateway` | Model access: raw endpoints, the Yukta client for the RAGCORE backend, and the one way the pipeline asks for a structured answer. |
| `citations` | The one place a passage's citation string is built. |
| `answer_numbers` | Every figure an answer states must be a figure its sources state; recomputes calculations. |
| `understanding` | Labels the role each entity in a question plays, so only entities that select documents become filters. |
| `ragcore_callbacks`, `ragcore_tracing` | Bridge agent events into the token tracker; Phoenix / OpenTelemetry tracing. |

## db: stores and registries
| Module | Purpose |
|---|---|
| `db_gateway`, `chunk_tables` | The one place a connection pool is held and repaired; which generation of chunk tables the read path uses. |
| `ragcore_db_client`, `standards_db_client`, `envaudit_db_client`, `ragcore_manuals_db_client`, `working_groups_db_client` | Data access for each corpus. |
| `registry` | The canonical metadata registry (countries, institutions, documents). |
| `*_doc_resolver` (5) | Resolve a document id to the real source PDF for the "open source document" link. |

## retrieval: finding the passages
| Module | Purpose |
|---|---|
| `unified_search` | One ranking over every corpus: vector search, IDF-weighted keyword search, rank fusion. No reranker. |
| `corpus_bm25` | The keyword leg: IDF-weighted full-text scoring. |
| `named_documents` | Which documents does a question name (by identifier)? |
| `ragcore_filter_normalizer` | Live metadata cache and plain parsing of filter values. |

## pipeline: from question to answer
| Module | Purpose |
|---|---|
| `ragcore_pipeline` | The orchestrator: resolve, rewrite, route, guardrail, understand, search, execute, write, check. |
| `ragcore_agents` | The agents and the model-call classifiers (query type, corpus, subject, part check, writer rules). |
| `ragcore_tools` | The tools the executor can call, including the live-document tools. |
| `count_route` | Questions answered from document metadata alone, composed in code. |
| `absence_gate`, `abstention` | Optional checks for answers that claim a source is absent (switched off). |

## corpus: cleaning chunks
`chunk_clean` (repair text damaged by PDF extraction), `corpus_clean` (document-level clean-up shared by both ingestion paths).

## live: uploaded documents
| Module | Purpose |
|---|---|
| `live_db` | Persistence for uploaded documents, search over them, bounded reads. |
| `live_vectors` | The embedding half of storage (on the corpus database). |
| `live_es` | The Elasticsearch keyword leg for uploaded documents. |
| `live_routes` | Upload, status, viewer, delete and ADM routes. |

## web: the server
`server` (the ASGI app, `ragcore.web.server:app`), `auth` (login and sessions), `chat_db` (chat history), `static/` (assets).

## Outside the package
`backend/ingestion/` (the upload worker: render, convert, chunk, describe, embed), `backend/adm/` (audit design matrices),
`backend/scripts/` (maintenance tools, `registry_admin.py`, data tools), `backend/tests/`.
