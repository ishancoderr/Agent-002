# Multi-Agent Geospatial Missing Data System — Agent 2

A KQML-based multi-agent system for handling missing data in a geospatial statistics
dataset. Two autonomous agents (this repo, and its sibling **Agent-001**) each hold their
own partition of the data and collaborate over KQML to answer a query neither one can
fully answer alone.

Everything in this system — which entities exist, what data is tracked about them, and
what SQL gets run — is driven by config files and an LLM, not hand-written Python. See
**`EXTENDING.md`** for how to add or remove an entity type (a river, a hospital, whatever)
or edit the prompts. This file is the "how does it work" overview.

---

## Overview

When a user submits a natural-language query such as:

> *"Give me population data for Hessen from 2022 to 2025"*

the system:

1. **Classifies** the query into one of eight categories with an LLM call
2. **Extracts** the structured fields (which entity, which years, which attributes) with a
   second, category-specific LLM call
3. **Resolves** spatial relationships (adjacency, direction, distance) using PostGIS, if
   the category needs it
4. **Looks up** local data — via SQL the LLM writes and a validator checks, not
   hand-written SQL — and classifies every missing cell as one of three gap types
5. **Asks** the peer agent over KQML to fill those gaps
6. **Merges** the combined result, adds totals across places where the question asks for
   them, and returns it

All three LLM calls (classify, extract, SQL) run on one model chosen per request: GPT-4o
mini by default, with other GPT-4 models, Claude, and a self-hosted Qwen3-8B (with or
without a QLoRA adapter) also available. See [Choosing the language model](#2-configure-environment-agent2env).

---

## End-to-end request flow

```
POST /query  {"query": "Give me population data for Hessen from 2022 to 2025"}
       │
       ▼
controller/query_controller.py  ← orchestrates every step, logs each one
       │
       │  STEP 1 ── pipeline/pipeline_main.py's run()
       │              CleanQuery         rewrites names to their DB spelling
       │                │
       │                ▼  chosen LLM (config/prompts/classify.yaml)
       │              QueryClassifier    → query_type = "DIRECT_LOOKUP"
       │                │
       │                ▼  chosen LLM (config/prompts/direct_lookup.yaml)
       │              QueryExtractor     → {spatial: ["Hessen"], temporal: [2022..2025],
       │                                     attributes: ["population"], entity_type: "state"}
       │                │
       │                ▼
       │              QueryParams        the one object every later step reads
       │
       │  STEP 2 ── (relationship questions only) retrieval/spatial_compute.py
       │              resolve_relationship(): get the shapes it needs (step 3-5 below,
       │              for shapes), then one LLM-written SQL decides WHICH states touch /
       │              lie north of / lie within N km of the reference. Those states
       │              then go through steps 3-5 as a normal data question.
       │
       │  STEP 3-5 ── retrieval/gap_detector.py's answer_query()
       │              │
       │              ├─ fetch_values()
       │              │    retrieval/sql_writer.py's SqlWriter: the LLM writes one SELECT
       │              │    from the question + parameters (config/prompts/sql/direct_lookup.yaml);
       │              │    Python binds :names/:years; validate_sql() checks it; it runs
       │              │    against this agent's own DB (one self-correcting retry on error).
       │              │
       │              ├─ detect_gaps()
       │              │    requested (entity × year × attribute) − what came back, each
       │              │    missing slot classified spatial / temporal / thematic →
       │              │    gap signature (S, T, A); grouped into as few GapSlots as possible
       │              │
       │              ├─ if gaps: messaging/peer_client.py's ask_data(gaps)
       │              │    GapSlot → kqml_messaging.MissingSlot (carries entity_type) →
       │              │    AskMessage → POST http://<peer>/kqml/receive
       │              │    Peer replies with a TellMessage; retried up to 3× on failure
       │              │
       │              ├─ result/merger.py's merge_results()
       │              │    this agent's DataRecords + the peer's flat dicts, merged and
       │              │    sorted by (entity, year), each row tagged with its source
       │              │
       │              └─ result/totals.py's year_totals()   (combined questions only)
       │                   "combined population of Hessen and Thüringen": a total per
       │                   (year, attribute), made only when every place has a value
       │
       ▼
QueryResponse
  .status  = "complete" | "partial-complete" | "not-found" | "rejected"
  .query   = {type, spatial, temporal, attributes, entity_type}
  .data    = {complete: [...], partial: [...], missing: [...]}
  .totals  = [{year, attribute, aggregate, total, missing}, ...]   (combined questions)
  .llm     = {id, label}                                           the model that answered
  .provenance = {kqml_turns, records_local, records_peer, records_from_both, ...}
  .trace   = {...}                                                 only with "trace": true
```

**Totals.** A total is never made from part of the data. If one place has no value for a
year, that year gets no total, the values that do exist are still returned, and the missing
places are named. The agent then looks up to `total_hint_window_years` years either side and
names the years where a full total *is* possible. Which columns may be combined, and how, is
set by `aggregate:` in `attributes.yaml` (a count adds up; a rate would not). A `Union`
operation can also carry data ("merge Hessen and Thüringen into one shape and give me its
population for 2017"). Intersections and differences never do, because their area doesn't
hold the places' combined values.

`GEOMETRY_LOOKUP` and `SPATIAL_OPERATION` (shape combination — union, intersection,
difference, symmetric difference) and `SPATIAL_RELATIONSHIP_BUFFER` (an open-ended "which
cities are within N km of X" query, where the targets can't be named in advance) each
follow their own handler in `query_controller.py`. They run the same steps on shapes
instead of values — `gap_detector.get_shapes()` writes the shape fetch with SqlWriter, finds
the missing shapes (no row = unknown-feature, NULL shape = geometry-null), asks the peer
for them in one `:missing-geometries` ask, and `retrieval/spatial_compute.py` then lets
SqlWriter write the one statement that computes the answer (ST_Union, ST_Touches, the
buffer zone, ...). For the open-ended buffer question the zone itself is sent to the peer
to test its own cities (query delegation).

---

## Repository structure

```
Agent-002/
├── requirements.txt
├── README.md                        ← this file
├── EXTENDING.md                     ← how to add/remove entities, edit prompts
├── SETUP.txt                        ← step-by-step Windows setup guide
├── Dockerfile                       ← image for the kqml-deploy docker-compose setup
├── .dockerignore
│
├── config/
│   ├── settings.yaml                ← system-wide settings: LLM models, login, logs,
│   │                                  evaluator, direction sectors, operations, timeouts
│   ├── users.example.yaml           ← format of config/users.yaml (login accounts, git-ignored)
│   ├── schema/
│   │   ├── entities.yaml            ← every entity type: table, columns, geometry kind
│   │   ├── attributes.yaml          ← every attribute table hanging off an entity
│   │   └── name_aliases.yaml        ← name spelling variants (Munich/München, ...)
│   └── prompts/
│       ├── classify.yaml            ← stage-1: which of the 8 categories is this?
│       ├── direct_lookup.yaml       ← stage-2 extraction prompt, per category
│       ├── geometry_lookup.yaml
│       ├── spatial_operation.yaml
│       ├── spatial_relationship.yaml         (adjacency/direction/distance, shared)
│       ├── spatial_relationship_buffer.yaml
│       └── sql/                     ← SqlWriter prompts: rules.yaml (shared) + one file
│                                      per category with its steps (fetch, compute, ...)
│
└── agent2/
    ├── main.py                      ← FastAPI app + startup kqml-messaging version check
    ├── settings.py                  ← reads config/settings.yaml; fills ${placeholders} in prompts
    ├── database.py                  ← SQLAlchemy engine + SessionLocal
    ├── .env.example                 ← copy to .env: DB, agent names, secrets, LLM keys
    │
    ├── controller/
    │   ├── query_controller.py      ← POST /query   GET /llms   GET /health
    │   └── kqml_controller.py       ← POST /kqml/receive (answering a peer's ask)
    │
    ├── auth/                        ← login for the workbench and the API
    │   ├── routes.py                ← POST /auth/login, /auth/logout   GET /auth/me
    │   ├── session.py               ← signed JWT session cookie; require_user, require_agent_key
    │   ├── users.py                 ← config/users.yaml accounts (bcrypt), lockout
    │   └── __main__.py              ← python -m agent2.auth add-user / list-users / remove-user
    │
    ├── llm/                         ← one interface over every model in settings.yaml llm.models
    │   ├── __init__.py              ← using(model) for a request; complete(); which models are available
    │   ├── openai_provider.py
    │   ├── anthropic_provider.py
    │   └── openweight_provider.py   ← Qwen3-8B (base / QLoRA) on the openweight-llm service
    │
    ├── pipeline/                    ← natural language → QueryParams
    │   ├── pipeline_main.py         ← run(): the one function query_controller.py calls
    │   ├── clean_query.py           ← rewrites raw query text to canonical DB spellings
    │   ├── query_classifier.py      ← stage 1: LLM call using classify.yaml
    │   ├── query_extractor.py       ← stage 2: LLM call using the per-category template
    │   ├── query_parser.py          ← turns raw extraction JSON into a validated QueryParams
    │   ├── query_params.py          ← QueryParams/SpatialRelationship + config-derived constants
    │   ├── prompt_loader.py         ← assembles config/prompts/*.yaml into the text sent to the LLM
    │   └── gazetteer.py             ← name normalization, built from name_aliases.yaml
    │
    ├── retrieval/                   ← local DB lookup, LLM-generated SQL, gap detection
    │   ├── sql_writer.py            ← SqlWriter: question + parameters + category → one validated
    │   │                              SELECT; validate_sql(); run()
    │   ├── gap_detector.py          ← own data → gaps → ask Agent-1 → merge, for values and shapes;
    │   │                              also answers Agent-1's asks
    │   └── spatial_compute.py       ← operations, relationships, buffer/delegation on complete shapes
    │
    ├── messaging/                   ← KQML agent-to-agent communication
    │   ├── agent_registry.py        ← N-agent URL registry, read from .env
    │   └── peer_client.py           ← builds and sends every KQML message this agent asks with
    │
    ├── result/
    │   ├── merger.py                ← combine this agent's + the peer's records, sorted
    │   └── totals.py                ← totals across places, only where every place has a value
    │
    └── evaluation/
        ├── metrics_logger.py        ← writes logs/evaluation_metrics.log (full ask/tell trace per request)
        ├── log_files.py             ← daily log files, deleted after logs.keep_days
        ├── trace.py                 ← per-request record of LLM calls, tokens, SQL attempts, KQML
        └── evaluator_launcher.py    ← GET /evaluator/status   POST /evaluator/start
```

The shared package **`kqml-messaging`** (a separate repo,
[github.com/ishancoderr/kqml-geo](https://github.com/ishancoderr/kqml-geo), installed
editable) defines the actual KQML message types — `MessageFactory`, `MissingSlot`,
`FoundSlot`, `MissingGeometrySlot`, `FoundGeometrySlot`, `AskMessage`, `TellMessage`,
`JSONSerializer` — used identically by both agents. `main.py` checks the installed version
against a minimum at startup and refuses to start against a stale copy.

---

## Config-driven design, in one paragraph

`config/schema/entities.yaml` is the single source of truth for what kinds of named,
located things this system knows about (state, city, ...) — table name, key/id/geometry
columns, whether the set is small and fixed ("enumerable") or open-ended.
`config/schema/attributes.yaml` is the single source of truth for what's measured about
each one (population, marriages, ...), including the aliases a user might type for each
column. Both are read by `agent2/pipeline/query_params.py` (to build the valid
entity-type/attribute sets), `agent2/pipeline/gazetteer.py` (to recognize names in a
query), `agent2/retrieval/sql_writer.py` (to build the SQL allowlist and the schema
description the LLM is shown), and `agent2/pipeline/prompt_loader.py` (to generate the
prompt text). Adding a new entity or attribute table is a YAML edit plus a database
migration — see `EXTENDING.md`. Everything that belongs to no one entity, such as the
compass sectors for "north of", the default distance, the PostGIS function for each
operation, the LLM models, login, logs and peer timeouts, lives in `config/settings.yaml`
and is read through `agent2/settings.py`. Prompts refer to these values as
`${placeholders}`, so the prompt text can't drift from what the code uses.

---

## How SQL actually gets written

Every SQL statement that runs against this agent's own database — values, shapes, an
operation, a relationship test, a buffer zone — is written by one class,
`agent2/retrieval/sql_writer.py`'s `SqlWriter`. Because the category is already known and
the parameters are already extracted, it needs no method per query shape: the model is
shown the shared rules (`config/prompts/sql/rules.yaml`), the schema declared in
`entities.yaml`/`attributes.yaml`, and the task, placeholders, output columns and worked
examples for this category and step (`config/prompts/sql/<category>.yaml`). The model
writes only the SQL text; every value is bound by Python under the placeholder names the
prompt lists. Before anything runs, `validate_sql()` parses the statement with a real SQL
parser (`sqlglot`, not regex) and rejects it unless it's a single, read-only `SELECT` on
allowlisted tables/columns with no forbidden functions. If a statement fails a check or the
database rejects it, the error goes back to the model once so it can correct itself.

---

## Missing-data types

| Type | Meaning | What happens |
|---|---|---|
| **Spatial gap** | Entity has zero rows in this agent's DB at all | Whole entity → sent to the peer |
| **Temporal gap** | Entity exists but has no row for that year | Missing years → sent to the peer |
| **Attribute gap** | Row exists but the column value is `NULL` | Affected years → sent to the peer |

---

## KQML message exchange

```
Agent-2                                           Agent-1
   │  POST /kqml/receive                             │
   │ ─────────────────────────────────────────────► │
   │  {"performative": "ask", "sender": "Agent-2",   │
   │   "receiver": "Agent-1", "reply_with": "req-1", │
   │   "content": {"missing_slots": [{               │
   │     "spatial": "Hessen", "temporal": [2024,2025],│
   │     "attributes": ["population"],               │
   │     "entity_type": "state"                      │
   │   }]}}                                           │
   │                                                 │
   │  HTTP 200                                        │
   │ ◄───────────────────────────────────────────── │
   │  {"performative": "tell", "in_reply_to": "req-1",│
   │   "content": {"found_slots": [{                 │
   │     "spatial": "Hessen", "temporal": [2024,2025],│
   │     "attributes": ["population"], "entity_type": "state",
   │     "data": [{"year":2024,"population":6510000},│
   │               {"year":2025,"population":6580000}]│
   │   }], "missing_slots": []}}                      │
```

`entity_type` on the slot is what lets the peer know *which table to look in* — without
it, a request for a non-state entity would silently be checked against the state
partition and come back as a false "missing" even when the peer genuinely holds it. Every
entity type is a plain string here, not a fixed enum — the wire format itself never needs
to change when a new entity type is added on either side.

---

## Prerequisites

- Python 3.10+
- Git (`requirements.txt` installs `kqml-messaging` from GitHub)
- PostgreSQL 14+ with the **PostGIS** extension
- Credentials for at least one language model: an OpenAI API key (for the default
  `gpt-4o-mini`), an Anthropic API key, or access to the openweight-llm service
- The peer agent (**Agent-001**) running, for questions this agent can't fully answer alone

---

## Setup

### 1. Create the database and load the schema/data

```sql
CREATE DATABASE geostats_agent2;
\c geostats_agent2
CREATE EXTENSION postgis;
```

Then run whatever `entities.yaml`/`attributes.yaml` describe against it (see
`EXTENDING.md` §1 for the table-creation pattern used for every entity in this system).

### 2. Configure environment (`agent2/.env`)

Copy `agent2/.env.example` to `agent2/.env` and fill it in:

```env
DB_HOST=localhost
DB_PORT=5433
DB_USER=postgres
DB_PASS=your_password
DB_NAME=geostats_agent2

# who this agent is, and the peers it may ask (name=url, comma-separated)
AGENT_NAME=Agent-2
PEER_AGENTS=Agent-1=http://localhost:8000

OPENAI_API_KEY=sk-proj-...

# the language model when a request doesn't choose one (an id from config/settings.yaml llm.models)
LLM_DEFAULT=gpt-4o-mini
# Claude models
# ANTHROPIC_API_KEY=sk-ant-...      (CLAUDE_API_KEY works too)
# Qwen3-8B with / without the QLoRA adapter, on the openweight-llm service
# QWEN_HOST=http://<ec2-public-ip>
# QWEN_API_KEY=<API_KEY from the openweight-llm server's .env>
```

**Choosing the language model.** All three LLM calls — classify, extract and SQL — run on one
model, chosen per question. The models are listed in `config/settings.yaml` (`llm.models`):

| id | model | provider | needs in `.env` |
|---|---|---|---|
| `gpt-4o-mini` | GPT-4o mini | OpenAI | `OPENAI_API_KEY` |
| `gpt-4` | GPT-4 (the original; no JSON mode, 8k context) | OpenAI | `OPENAI_API_KEY` |
| `gpt-4o` | GPT-4o | OpenAI | `OPENAI_API_KEY` |
| `claude-haiku` | Claude Haiku 5.5 | Anthropic | `ANTHROPIC_API_KEY` |
| `claude-opus` | Claude Opus 5.5 | Anthropic | `ANTHROPIC_API_KEY` |
| `qwen3-8b` | Qwen3-8B, not fine-tuned | openweight-llm | `QWEN_HOST`, `QWEN_API_KEY` |
| `qwen3-8b-lora` | Qwen3-8B + QLoRA adapter | openweight-llm | `QWEN_HOST`, `QWEN_API_KEY` |

A model is offered only when its credentials are set. `GET /llms` lists them (the GeoQuery
workbench shows them in a dropdown), a `/query` request picks one with `"llm"`, and every
response says which model answered. A KQML request from the peer is answered with the default.

To add a third or fourth agent later, add it to `PEER_AGENTS`
(`Agent-1=http://localhost:8000,Agent-3=http://localhost:8002`) — no code change needed.

### 3. Install dependencies and run

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (source venv/bin/activate elsewhere)
pip install -r requirements.txt
python -m uvicorn agent2.main:app --port 8001 --reload
```

The agent won't start without `AGENT_NAME`, `PEER_AGENTS`, `AUTH_SECRET` and
`AGENT_SHARED_KEY` (see step 4), or with an installed `kqml-messaging` older than 2.3.0.
`SETUP.txt` has the same steps in more detail for Windows, plus troubleshooting.

**Docker.** The `Dockerfile` builds the agent on port 8001 and runs it as a non-root user.
It is built and run by `docker-compose.yml` in the separate **kqml-deploy** folder. Settings
and secrets come from that folder's `.env`, never from the image, and `/app/var` (login
accounts, via `USERS_FILE`) is a volume so accounts survive a rebuild.

### 4. Login

`/query` and `/llms` answer only a logged-in user; `/health` stays open, and `/kqml/receive`
takes the agents' shared key instead. Add the secrets to **both** agents' `.env`, with the
**same** values in each:

```env
AUTH_SECRET=<long random value>        # signs the session cookie, so a login works on both agents
AGENT_SHARED_KEY=<long random value>   # sent by each agent to the other as X-Agent-Key
COOKIE_SECURE=false                    # only on a computer without HTTPS; leave out on EC2
```

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"      # a random value
python -m agent2.auth add-user ishan --name "Ishan Weerakoon"      # asks for the password
python -m agent2.auth list-users
python -m agent2.auth remove-user ishan
```

Accounts are kept in `config/users.yaml` as bcrypt hashes (git-ignored; see
`config/users.example.yaml`). Settings are under `auth` in `config/settings.yaml`: session length
(8 h), cookie name, and the lockout (5 wrong passwords, 10 minutes).

| Endpoint | Needs |
|---|---|
| `POST /auth/login` `{username, password}` | nothing; sets the session cookie (HttpOnly, SameSite=Strict, Secure unless `COOKIE_SECURE=false`) |
| `POST /auth/logout` | nothing; clears the cookie |
| `GET /auth/me` | session |
| `POST /query`, `GET /llms` | session, else 401 |
| `GET /evaluator/status`, `POST /evaluator/start` | session, else 401 |
| `POST /kqml/receive` | `X-Agent-Key`, else 401 |
| `GET /health` | nothing |

---

## API endpoints

### `POST /query`

```bash
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Give me population data for Hessen from 2022 to 2025", "llm": "qwen3-8b-lora"}'
```

`llm` is optional (default: `LLM_DEFAULT`). The response carries `"llm": {"id": …, "label": …}`.
With `"trace": true` it also carries `"trace"`: every LLM call (stage, model, input/output
tokens, ms), every SQL attempt (passed the safety check, ran, error), the KQML round trips and
the classify/extract results — what the evaluator scores.

| Status | Meaning |
|---|---|
| `complete` | Everything requested was found, across both agents |
| `partial-complete` | Some found, some still missing everywhere |
| `not-found` | Nothing found anywhere |
| `rejected` | The query was classified `UNRELATED`, or named an attribute with no year given |

### `POST /kqml/receive`

Receives a KQML `ask` from the peer agent, answers it against this agent's own database,
returns a KQML `tell`.

### `GET /llms`

```json
{"default": "gpt-4o-mini",
 "models": [{"id": "gpt-4o-mini", "label": "GPT-4o mini", "provider": "openai", "available": true}, …]}
```

### `GET /evaluator/status`, `POST /evaluator/start`

Used by the workbench's Evaluation tab. `status` reports whether the evaluator (the folder
named by `evaluator.module` in `config/settings.yaml`) is installed in this repository and
whether it's running. `start` launches it as a separate, detached process, so it keeps
running when this agent reloads. On an agent whose repository has no evaluator folder,
`status` returns `"installed": false` and the workbench hides the button.

### `GET /health`

```json
{"status": "ok", "agent": "Agent-2"}
```

---

## Supported query categories

| Category | Example |
|---|---|
| `DIRECT_LOOKUP` | `"Population of Bayern in 2021"` |
| `SPATIAL_ADJACENCY` | `"Which state borders both Hessen and Hamburg? Show population 2015-2024"` |
| `SPATIAL_DIRECTION` | `"States north of Bayern, population 2020-2021"` |
| `SPATIAL_DISTANCE` | `"States within 100 km of München, population in 2021"` |
| `GEOMETRY_LOOKUP` | `"What is the geometry of Bayern?"` |
| `SPATIAL_OPERATION` | `"Give me one combined boundary for Bayern and Sachsen"` |
| `SPATIAL_RELATIONSHIP_BUFFER` | `"Which cities lie within 100 km of Dortmund?"` |
| `UNRELATED` | anything outside this system's scope — rejected, not guessed at |

---

## Developer tools

Every request also writes a full step-by-step trace, including the exact KQML `ask`/`tell`
JSON exchanged, to `logs/evaluation_metrics.log`. This is useful for debugging exactly what a
peer was asked and what it answered. A new file starts each day, and files older than
`logs.keep_days` (`config/settings.yaml`) are deleted automatically. The evaluator's own
`evaluator.log` goes to the same folder.

For measurements, send `"trace": true` with a `/query` request. The response then includes
every LLM call (stage, model, input/output tokens, milliseconds), every SQL attempt (whether
it passed `validate_sql()`, whether it ran, and the error if not), and the KQML round trips.
A peer answering a KQML ask reports its own token use back in its `tell`, so the totals
cover both agents.

---

## Dependencies

| Package | Purpose |
|---|---|
| `fastapi` | REST API framework |
| `uvicorn[standard]` | ASGI server |
| `sqlalchemy` | SQL toolkit — every statement still runs through bound parameters |
| `psycopg2-binary` | PostgreSQL driver |
| `httpx` | HTTP client for KQML inter-agent calls and the openweight-llm service |
| `openai` | OpenAI models (GPT-4o mini, GPT-4, GPT-4o) |
| `anthropic` | Claude models |
| `bcrypt` | Password hashes for the login accounts |
| `PyJWT` | Signed session cookie shared by both agents |
| `sqlglot` | Real SQL parser — powers `validate_sql()`'s injection-safety checks |
| `pyyaml` | Reads `config/schema/*.yaml` and `config/prompts/*.yaml` |
| `python-dotenv` | `.env` file loading |
| `pydantic` | Request/response validation |
| `kqml-messaging` | Shared KQML message models — [github.com/ishancoderr/kqml-geo](https://github.com/ishancoderr/kqml-geo) |

---

## License

MIT
