"""Semantic Kernel: the same native functions as a plugin, plus a prompt-based function."""

import asyncio
import json
from typing import Annotated

from openai import AsyncOpenAI
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.functions import KernelArguments, kernel_function

import agent


class StudentPlugin:
    """Thin wrappers: the logic lives once, in agent.py."""

    @kernel_function(name="calculate_mean", description="Average of the marks.")
    def calculate_mean(self, marks: Annotated[list, "List of marks"],
                       max_marks: float = 100) -> dict:
        return agent.calculate_mean(marks, max_marks)

    @kernel_function(name="identify_weak_subject", description="Weakest subject.")
    def identify_weak_subject(self, subject_marks: Annotated[dict, "Subject to marks"],
                              max_marks: float = 100) -> dict:
        return agent.identify_weak_subject(subject_marks, max_marks)

    @kernel_function(name="calculate_percentage", description="Total, percentage and grade.")
    def calculate_percentage(self, marks: Annotated[list, "List of marks"],
                             max_marks: float = 100) -> dict:
        return agent.calculate_percentage(marks, max_marks)


INTERPRET_PROMPT = """You are an academic mentor. These results were computed by Python code
and are correct, so do not recalculate or change any number.

Results: {{$results}}

In under 120 words write: an overall assessment, the main area to improve,
and two specific study actions."""


def build_kernel(api_key=None):
    """Create the Kernel. Without an API key only the native functions are available."""
    kernel = Kernel()
    kernel.add_plugin(StudentPlugin(), plugin_name="student")
    if api_key:
        client = AsyncOpenAI(api_key=api_key, base_url=agent.BASE_URL)
        kernel.add_service(OpenAIChatCompletion(
            ai_model_id=agent.MODEL, async_client=client, service_id="groq"))
        kernel.add_function(plugin_name="mentor", function_name="interpret",
                            prompt=INTERPRET_PROMPT)
    return kernel


async def native_results(kernel, subject_marks, max_marks=100):
    """Run all three native functions through kernel.invoke()."""
    marks = list(subject_marks.values())
    calls = {
        "calculate_mean": {"marks": marks, "max_marks": max_marks},
        "identify_weak_subject": {"subject_marks": subject_marks, "max_marks": max_marks},
        "calculate_percentage": {"marks": marks, "max_marks": max_marks},
    }
    results = {}
    for name, arguments in calls.items():
        outcome = await kernel.invoke(plugin_name="student", function_name=name,
                                      arguments=KernelArguments(**arguments))
        results[name] = outcome.value
    return results


async def final_report(subject_marks, max_marks=100, api_key=None):
    """Native functions -> semantic function -> one text report."""
    kernel = build_kernel(api_key)
    try:
        agent.identify_weak_subject(subject_marks, max_marks)  # fail early with a clear message
        results = await native_results(kernel, subject_marks, max_marks)
    except ValueError as exc:
        return f"Invalid input: {exc}"

    mean = results["calculate_mean"]
    weak = results["identify_weak_subject"]
    score = results["calculate_percentage"]
    lines = [
        "STUDENT PERFORMANCE REPORT",
        f"Marks      : {', '.join(f'{s} {m}' for s, m in subject_marks.items())}",
        f"Average    : {mean['average']}",
        f"Weakest    : {', '.join(weak['weakest_subjects'])} ({weak['lowest_marks']})",
        f"Percentage : {score['percentage']}% (grade {score['grade']})",
        "",
        "Interpretation:",
    ]
    if not api_key:
        lines.append("(skipped: no API key, native results only)")
    else:
        try:
            text = await kernel.invoke(plugin_name="mentor", function_name="interpret",
                                       arguments=KernelArguments(results=json.dumps(results)))
            lines.append(str(text))
        except Exception as exc:  # SK wraps API failures in its own exception types
            lines.append(f"(semantic function failed: {type(exc).__name__})")
    return "\n".join(lines)


def main():
    try:
        key = agent.load_api_key()
    except RuntimeError:
        key = None
    print(asyncio.run(final_report(
        {"Python": 85, "Statistics": 65, "Machine Learning": 90}, api_key=key)))


if __name__ == "__main__":
    main()
