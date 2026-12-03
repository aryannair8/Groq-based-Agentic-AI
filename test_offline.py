"""Offline tests: no API key or network. The model is replaced by a scripted stand-in."""

import asyncio
import json
import unittest
from types import SimpleNamespace

import agent

MARKS = {"Python": 85, "Statistics": 65, "Machine Learning": 90}


class ScriptedClient:
    def __init__(self, *messages):
        self._messages = list(messages)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self._messages.pop(0))])


def tool_message(name, arguments):
    call = SimpleNamespace(id=f"call_{name}",
                           function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    return SimpleNamespace(content=None, tool_calls=[call])


class FunctionTests(unittest.TestCase):
    def test_sample_interaction(self):
        self.assertEqual(agent.calculate_mean([85, 65, 90])["average"], 80)
        weak = agent.identify_weak_subject(MARKS)
        self.assertEqual(weak["weakest_subjects"], ["Statistics"])
        self.assertEqual(weak["lowest_marks"], 65)
        self.assertEqual(agent.calculate_percentage([85, 65, 90])["grade"], "A+")

    def test_invalid_input_is_rejected(self):
        for marks in ([], [120], [-1], ["abc"], [True], [float("nan")], "85"):
            with self.subTest(marks=marks), self.assertRaises(ValueError):
                agent.calculate_mean(marks)
        with self.assertRaises(ValueError):
            agent.calculate_percentage([10], max_marks=0)

    def test_execute_tool_never_raises(self):
        for name, arguments in (("nope", "{}"), ("calculate_mean", "not json"),
                                ("calculate_mean", "{}"), ("calculate_mean", "[1]"),
                                ("calculate_mean", '{"marks": [500]}')):
            with self.subTest(arguments=arguments):
                self.assertIn("error", agent.execute_tool(name, arguments))

    def test_schemas_match_functions(self):
        self.assertEqual({t["function"]["name"] for t in agent.TOOLS}, set(agent.FUNCTIONS))


class AgentLoopTests(unittest.TestCase):
    def test_sequential_tool_calls_return_real_results(self):
        client = ScriptedClient(
            tool_message("calculate_mean", {"marks": [85, 65, 90]}),
            tool_message("identify_weak_subject", {"subject_marks": MARKS}),
            SimpleNamespace(content="done", tool_calls=None))
        response = agent.run_agent("analyse my marks", client)
        self.assertEqual(response["answer"], "done")
        self.assertEqual(response["tool_calls"][0]["result"]["average"], 80)
        sent_back = [m for m in client.requests[-1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(sent_back), 2)

    def test_empty_input_skips_the_api(self):
        client = ScriptedClient()
        self.assertEqual(agent.run_agent("   ", client)["error"], "empty input")
        self.assertEqual(client.requests, [])

    def test_step_limit(self):
        client = ScriptedClient(*[tool_message("calculate_mean", {"marks": [1]})] * 2)
        response = agent.run_agent("loop", client, max_steps=2)
        self.assertEqual(response["error"], "step limit reached")


class KernelTests(unittest.TestCase):
    def setUp(self):
        try:
            import sk_integration
        except ImportError:
            self.skipTest("semantic-kernel is not installed")
        self.sk = sk_integration

    def test_native_functions_through_kernel_invoke(self):
        results = asyncio.run(self.sk.native_results(self.sk.build_kernel(), MARKS))
        self.assertEqual(results["calculate_mean"]["average"], 80)
        self.assertEqual(results["identify_weak_subject"]["weakest_subjects"], ["Statistics"])
        self.assertEqual(results["calculate_percentage"]["percentage"], 80)

    def test_report_handles_invalid_marks(self):
        report = asyncio.run(self.sk.final_report({"Python": 140}))
        self.assertTrue(report.startswith("Invalid input"), report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
