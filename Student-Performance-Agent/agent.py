"""Student Performance Agent: native functions, JSON schemas and the tool-calling loop."""

import json
import math
import os

import openai

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
PASS_MARK_PERCENT = 40


# ---------- Input validation ----------

def _check_max(max_marks):
    if isinstance(max_marks, bool) or not isinstance(max_marks, (int, float)):
        raise ValueError("max_marks must be a number.")
    if not math.isfinite(max_marks) or max_marks <= 0:
        raise ValueError("max_marks must be greater than 0.")


def _check_mark(label, value, max_marks):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: '{value}' is not a number.")
    if not math.isfinite(value) or not 0 <= value <= max_marks:
        raise ValueError(f"{label}: {value} is outside the range 0 to {max_marks}.")


def _check_marks_list(marks, max_marks):
    _check_max(max_marks)
    if not isinstance(marks, list) or not marks:
        raise ValueError("marks must be a non-empty list of numbers.")
    for position, value in enumerate(marks, start=1):
        _check_mark(f"Mark {position}", value, max_marks)


# ---------- Native functions ----------

def calculate_mean(marks, max_marks=100):
    """Average of a list of marks."""
    _check_marks_list(marks, max_marks)
    return {"average": round(sum(marks) / len(marks), 2), "subjects_counted": len(marks)}


def identify_weak_subject(subject_marks, max_marks=100):
    """Lowest scoring subject(s) and any subject below the pass mark."""
    _check_max(max_marks)
    if not isinstance(subject_marks, dict) or not subject_marks:
        raise ValueError("subject_marks must be a non-empty mapping of subject to mark.")
    for subject, value in subject_marks.items():
        _check_mark(subject, value, max_marks)
    lowest = min(subject_marks.values())
    pass_mark = max_marks * PASS_MARK_PERCENT / 100
    return {
        "weakest_subjects": [s for s, m in subject_marks.items() if m == lowest],
        "lowest_marks": lowest,
        "below_pass_mark": [s for s, m in subject_marks.items() if m < pass_mark],
    }


def calculate_percentage(marks, max_marks=100):
    """Total, percentage and grade. max_marks is the maximum for each subject."""
    _check_marks_list(marks, max_marks)
    total = sum(marks)
    maximum_total = max_marks * len(marks)
    percentage = round(total / maximum_total * 100, 2)
    grade = next(g for limit, g in
                 ((90, "O"), (80, "A+"), (70, "A"), (60, "B+"), (50, "B"), (40, "C"), (0, "F"))
                 if percentage >= limit)
    return {"total": total, "maximum_total": maximum_total,
            "percentage": percentage, "grade": grade}


# ---------- JSON schemas ----------

_MARKS = {"type": "array", "items": {"type": "number"},
          "description": "Marks exactly as the user gave them, for example [85, 65, 90]."}
_MAX = {"type": "number",
        "description": "Maximum marks for each subject. Omit if the user did not say (default 100)."}


def _schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


TOOLS = [
    _schema("calculate_mean", "Calculate the average (mean) of a student's marks.",
            {"marks": _MARKS, "max_marks": _MAX}, ["marks"]),
    _schema("identify_weak_subject",
            "Find the student's weakest subject, lowest marks and any failed subjects.",
            {"subject_marks": {"type": "object", "additionalProperties": {"type": "number"},
                               "description": "Subject name to marks, for example {\"Python\": 85}."},
             "max_marks": _MAX},
            ["subject_marks"]),
    _schema("calculate_percentage", "Calculate total marks, percentage and letter grade.",
            {"marks": _MARKS, "max_marks": _MAX}, ["marks"]),
]

FUNCTIONS = {f.__name__: f for f in (calculate_mean, identify_weak_subject, calculate_percentage)}


def execute_tool(name, arguments):
    """Run the function the model asked for. Errors are returned as data, never raised."""
    if name not in FUNCTIONS:
        return {"error": f"Unknown function '{name}'."}
    try:
        kwargs = json.loads(arguments or "{}")
        if not isinstance(kwargs, dict):
            return {"error": "Arguments must be a JSON object."}
        return FUNCTIONS[name](**kwargs)
    except json.JSONDecodeError:
        return {"error": "Arguments were not valid JSON."}
    except (TypeError, ValueError, OverflowError) as exc:
        return {"error": str(exc)}


# ---------- Agent ----------

SYSTEM_PROMPT = """You are a Student Performance Agent. You analyse a student's marks.
Rules:
1. Use the provided functions for every calculation. Never calculate yourself.
2. Call every function needed to answer the question.
3. Never invent marks or subject names. If something needed is missing, ask for it.
4. Pass the user's numbers unchanged, even if they look wrong; the functions validate them.
5. If a function returns an error, explain it and ask for corrected input.
6. Politely decline questions that are not about student performance.
7. After the results, add a short, encouraging academic interpretation."""


def load_api_key():
    """Colab Secrets first, then the environment, then a local .env file."""
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
        if key:
            return key
    except Exception:  # not on Colab, or the secret is not set
        pass
    if os.getenv("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    env_file = os.path.join(os.getcwd(), ".env")
    if os.path.exists(env_file):
        with open(env_file, encoding="utf-8-sig") as handle:
            for line in handle:
                name, _, value = line.partition("=")
                if name.strip() == "GROQ_API_KEY" and value.strip():
                    return value.strip().strip("\"'")
    raise RuntimeError("GROQ_API_KEY not found. Add it to Colab Secrets or a .env file.")


def create_client():
    return openai.OpenAI(api_key=load_api_key(), base_url=BASE_URL, max_retries=3, timeout=60)


def run_agent(query, client, model=MODEL, max_steps=6):
    """Answer one query. Returns {'answer': str, 'tool_calls': [...], 'error': str or None}."""
    trace = []

    def result(answer, error=None):
        return {"answer": answer, "tool_calls": trace, "error": error}

    if not isinstance(query, str) or not query.strip():
        return result("Please type a question about your marks.", "empty input")
    if len(query) > 2000:
        return result("Please shorten your question to under 2000 characters.", "input too long")

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query.strip()}]
    try:
        for _ in range(max_steps):
            reply = client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS,
                tool_choice="auto", temperature=0,
            ).choices[0].message
            if not reply.tool_calls:
                return result(reply.content or "I could not generate a response.")
            calls = [{"id": c.id, "type": "function",
                      "function": {"name": c.function.name, "arguments": c.function.arguments}}
                     for c in reply.tool_calls]
            messages.append({"role": "assistant", "content": reply.content or "",
                             "tool_calls": calls})
            for call in reply.tool_calls:
                output = execute_tool(call.function.name, call.function.arguments)
                trace.append({"name": call.function.name,
                              "arguments": call.function.arguments, "result": output})
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(output)})
        return result("I could not finish within the allowed steps. Please simplify the question.",
                      "step limit reached")
    except openai.AuthenticationError:
        return result("The API key was rejected. Check GROQ_API_KEY.", "authentication error")
    except openai.RateLimitError:
        return result("Free-tier rate limit reached. Wait a minute and try again.", "rate limit")
    except openai.APIConnectionError:
        return result("Could not reach Groq. Check your internet connection.", "connection error")
    except openai.APIStatusError as exc:
        return result("The API rejected the request. Please rephrase and check your numbers.",
                      f"API error {exc.status_code}: {exc.message}")


def show(query, response):
    print(f"You   : {query}")
    for call in response["tool_calls"]:
        print(f"Tool  : {call['name']}({call['arguments']}) -> {json.dumps(call['result'])}")
    if response["error"]:
        print(f"Error : {response['error']}")
    print(f"Agent : {response['answer']}\n")


def main():
    try:
        client = create_client()
    except RuntimeError as exc:
        print(exc)
        return
    print("Student Performance Agent. Type 'exit' to quit.")
    while True:
        try:
            query = input("\nAsk: ")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in {"exit", "quit"}:
            break
        show(query, run_agent(query, client))


if __name__ == "__main__":
    main()
