"""Activity 5: run the five scenarios against the live API and record the real outputs."""

import datetime

import agent

SCENARIOS = [
    ("Single function",
     "What is the average of 72, 88 and 95?"),
    ("Multiple functions",
     "My marks in Python, Statistics and Machine Learning are 85, 65 and 90. "
     "Calculate my average and identify my weakest subject."),
    ("Invalid numerical input",
     "My marks are Python 120, Statistics -5 and Machine Learning 90. What is my percentage?"),
    ("Missing information",
     "Can you tell me which subject I am weakest in?"),
    ("Outside functionality",
     "Can you book a train ticket to Bangalore for me?"),
]


def main(path="TEST_RESULTS.md"):
    client = agent.create_client()
    lines = ["# Test results", "",
             f"Model: `{agent.MODEL}` | Run on {datetime.date.today():%d %B %Y}", ""]
    for number, (name, query) in enumerate(SCENARIOS, start=1):
        response = agent.run_agent(query, client)
        agent.show(query, response)
        lines += [f"## {number}. {name}", "", f"**Query:** {query}", "", "**Functions called:**", ""]
        lines += [f"- `{c['name']}({c['arguments']})` returned `{c['result']}`"
                  for c in response["tool_calls"]] or ["- none"]
        if response["error"]:
            lines += ["", f"**Error:** {response['error']}"]
        lines += ["", "**Agent response:**", "", response["answer"], ""]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
