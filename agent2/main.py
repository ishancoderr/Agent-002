"""
Agent 2 – FastAPI entry point
  POST /auth/login     ← a workbench user logs in (session cookie)
  POST /query          ← a logged-in user submits a natural-language query
  GET  /llms           ← the language models a question can use (logged in)
  POST /kqml/receive   ← peer agents send KQML 'ask' messages here (agent key)
  GET  /health         ← liveness probe (open)
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from .auth import router as auth_router
from .controller import query_router, kqml_router
from .database import engine
from .evaluation.evaluator_launcher import router as evaluator_router
from .messaging.agent_registry import AGENT_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("agent2")

app = FastAPI(title=f"{AGENT_NAME} – Geospatial Missing Data", version="1.0.0")

app.include_router(auth_router)
app.include_router(query_router)
app.include_router(kqml_router)
app.include_router(evaluator_router)


@app.exception_handler(OperationalError)
def database_error(request: Request, exc: OperationalError) -> JSONResponse:
    """Say that the database is the problem, instead of a bare 500."""
    log.error("Database error on %s: %s", request.url.path, exc.orig)
    return JSONResponse(status_code=503, content={"detail": (
        f"{AGENT_NAME} could not use its database at "
        f"{engine.url.host}:{engine.url.port}/{engine.url.database} — check that "
        f"PostgreSQL is running and the DB_* values in the agent's .env")})

# The minimum version of the shared KQML library this agent's code needs.
# Raise it whenever this agent starts using something the library only gained
# in a newer release.
REQUIRED_KQML_VERSION = "2.4.0"


def _as_numbers(version: str) -> tuple:
    """Compare only the numeric head of a version, so a "2.3.0.dev1" or a
    "2.3.0rc1" still counts as 2.3.0 rather than failing to parse."""
    numbers = []
    for part in version.split("."):
        digits = ""
        for character in part:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            break
        numbers.append(int(digits))
    return tuple(numbers)


def _check_library_version() -> None:
    """Refuse to start against a shared library older than this agent needs.

    Both agents install kqml-messaging from a git URL, which cannot carry a
    version specifier - so requirements.txt cannot express this, and a stale
    copy already sitting in site-packages would satisfy the install either way.
    Without this check the mismatch surfaces at the first query as a bare
    ImportError for whatever name is missing, which says nothing about the
    cause. This says it plainly, at startup, once.
    """
    import kqml_messaging

    installed = getattr(kqml_messaging, "__version__", "0")
    if _as_numbers(installed) < _as_numbers(REQUIRED_KQML_VERSION):
        raise RuntimeError(
            "kqml-messaging {} is installed, but this agent needs {} or newer.\n"
            "  Loaded from: {}\n\n"
            "  Reinstall the shared library:\n"
            "    pip install -e <path to the kqml-geo checkout>\n"
            "  or, if you install it from git:\n"
            "    pip install --force-reinstall "
            "'kqml-messaging @ git+https://github.com/ishancoderr/kqml-geo.git'"
            .format(installed, REQUIRED_KQML_VERSION, kqml_messaging.__file__)
        )
    log.info("kqml-messaging %s (needs >= %s)", installed, REQUIRED_KQML_VERSION)


_check_library_version()
