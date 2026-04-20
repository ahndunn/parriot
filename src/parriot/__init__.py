"""Parriot — agentic prompt refinement library.

Quick start (plain text)
------------------------
>>> from parriot import Parriot, TestCase
>>> import asyncio
>>> loop = Parriot(
...     original_prompt="You are a helpful assistant ...",
...     test_cases=[TestCase(name="greet", input="Hello!", expected_behavior="Warm greeting")],
... )
>>> report = asyncio.run(loop.run())

Quick start (structured output)
--------------------------------
>>> from parriot import Parriot, TestCase, ResponseSchema, FieldSchema
>>> schema = ResponseSchema(
...     name="SentimentResult",
...     fields=[
...         FieldSchema(name="sentiment", type="str", description="positive|negative|neutral"),
...         FieldSchema(name="score", type="float", description="0.0–1.0 confidence"),
...         FieldSchema(name="reason", type="str"),
...     ],
... )
>>> loop = Parriot(
...     original_prompt="Analyse sentiment...",
...     test_cases=[...],
...     response_schema=schema,
... )
>>> report = asyncio.run(loop.run())
"""  # noqa: RUF002

from parriot.engine import Parriot
from parriot.models import AnalysisResult
from parriot.models import CycleReport
from parriot.models import FieldSchema
from parriot.models import FinalReport
from parriot.models import Issue
from parriot.models import ResponseSchema
from parriot.models import Severity
from parriot.models import TestCase
from parriot.models import TestResult


__all__ = [
    "AnalysisResult",
    "CycleReport",
    "FieldSchema",
    "FinalReport",
    "Issue",
    "Parriot",
    "ResponseSchema",
    "Severity",
    "TestCase",
    "TestResult",
]
