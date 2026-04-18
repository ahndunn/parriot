"""parriot — agentic prompt refinement library.

Quick start
-----------
>>> from parriot import parriot, TestCase
>>> import asyncio
>>>
>>> loop = parriot(
...     original_prompt="You are a helpful assistant ...",
...     test_cases=[
...         TestCase(
...             name="basic greeting",
...             input="Hello!",
...             expected_behavior="Should greet the user warmly",
...         )
...     ],
... )
>>> report = asyncio.run(loop.run())
>>> print(report.final_prompt)
"""

from parriot.engine import Parriot
from parriot.models import AnalysisResult
from parriot.models import CycleReport
from parriot.models import FinalReport
from parriot.models import Issue
from parriot.models import Severity
from parriot.models import TestCase
from parriot.models import TestResult


__all__ = [
    "AnalysisResult",
    "CycleReport",
    "FinalReport",
    "Issue",
    "Parriot",
    "Severity",
    "TestCase",
    "TestResult",
]
