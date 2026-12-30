"""REST API: turn a question into SQL, run it and return the rows."""

import sqlite3
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from text2sql.backends import BackendError
from text2sql.database import build_database, get_schema, run_query, score
from text2sql.prompts import extract_sql

SQL_ERRORS = (sqlite3.Error, sqlite3.Warning, ValueError)

SHOP = """\
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER, quantity INTEGER);
INSERT INTO customers VALUES (1,'Asha','Chennai'), (2,'Ben','London'), (3,'Dina','London');
INSERT INTO products VALUES (1,'Laptop','Electronics',900), (2,'Desk','Furniture',250);
INSERT INTO orders VALUES (1,1,1,1), (2,2,2,2), (3,3,1,2);
"""


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["Which customers live in London?"])
    database: str = Field(
        default=SHOP,
        min_length=1,
        max_length=20_000,
        description="SQL that creates the tables and rows. The model sees only the CREATE statements.",
    )
    model: str | None = Field(
        default=None, examples=["base"], description="One of GET /api/models. Default: the last one."
    )
    expected_sql: str | None = Field(
        default=None,
        max_length=5000,
        examples=["SELECT name FROM customers WHERE city = 'London'"],
        description="Optional correct query, used to grade the answer.",
    )


class QueryResponse(BaseModel):
    model: str
    sql: str
    columns: list[str] = []
    rows: list[list[Any]] = []
    error: str | None = Field(default=None, description="Why the generated query failed, if it did.")
    verdict: Literal["correct", "wrong_result", "invalid_sql"] | None = None
    seconds: float = Field(description="Time the model took to answer.")


class RequestError(Exception):
    """The caller sent something that can't be used."""


def answer(backend, request):
    model = request.model or backend.models[-1]
    if model not in backend.models:
        raise RequestError(f"Unknown model '{model}'. Available: {', '.join(backend.models)}")
    try:
        conn = build_database(request.database)
    except SQL_ERRORS as error:
        raise RequestError(f"The database SQL failed: {error}") from error
    try:
        schema = get_schema(conn)
        if not schema:
            raise RequestError("The database SQL must create at least one table.")
        if request.expected_sql:
            try:
                run_query(conn, request.expected_sql)
            except SQL_ERRORS as error:
                raise RequestError(f"The expected SQL failed: {error}") from error

        start = time.perf_counter()
        sql = extract_sql(backend.generate(model, schema, request.question))
        response = QueryResponse(model=model, sql=sql, seconds=round(time.perf_counter() - start, 2))
        try:
            response.columns, rows = run_query(conn, sql)
            # JSON can't hold raw bytes.
            response.rows = [[v.hex() if isinstance(v, bytes) else v for v in row] for row in rows]
        except SQL_ERRORS as error:
            response.error = str(error)
        if request.expected_sql:
            response.verdict = score(request.database, request.expected_sql, sql)
        return response
    finally:
        conn.close()


def create_api(backend):
    api = FastAPI(title="text2sql", description=__doc__)

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/api/models")
    def models() -> list[str]:
        return backend.models

    # A plain function, not async: FastAPI runs it in a thread, so slow answers don't block others.
    @api.post("/api/query")
    def query(request: QueryRequest) -> QueryResponse:
        try:
            return answer(backend, request)
        except RequestError as error:
            raise HTTPException(422, str(error)) from error
        except BackendError as error:
            raise HTTPException(502, str(error)) from error

    return api
