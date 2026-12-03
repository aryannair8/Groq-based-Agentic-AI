# Critical thinking and reflection

## 1. How does the agent differ from a conventional chatbot?
A conventional chatbot only produces text from what the model has learned, so its arithmetic can be wrong. This agent can act: it chooses a Python function, my code runs it, and the reply is built on the returned value.

## 2. How does the LLM identify the appropriate function?
Every request carries a list of tools, each with a name, a description and a JSON schema for its parameters. The model compares the user's intent with these and replies with the function name and arguments. Clear descriptions therefore matter more than clever code.

## 3. Does the LLM execute Python functions directly?
No. It only returns a structured request (name and JSON arguments). `execute_tool()` in my program checks the name, parses the arguments, runs the function and sends the result back as a `tool` message.

## 4. What happens when an incorrect function is selected?
If the name is unknown or the arguments do not fit, `execute_tool()` returns an error message instead of crashing, and the model can retry or ask the user. A valid but unsuitable function is harder to catch: the numbers are correct but answer the wrong question. Printing the tool trace makes this visible.

## 5. How does Semantic Kernel improve code reusability?
Functions are registered once as a plugin and can be called by name with `kernel.invoke()` from any workflow. The prompt is also a named function, and the AI service is configured in one place, so changing provider does not change the business logic.

## 6. Native versus semantic functions
A native function is ordinary Python: deterministic, testable and usable without an API key. A semantic function is a prompt template run by a language model: good for interpretation, but its wording can differ between runs and it needs a service.

## 7. How can the agent be made more reliable?
- Validate every input in code, as done here, and never trust model-supplied arguments.
- Keep temperature low and limit the number of tool-calling steps.
- Log tool calls and test them against known answers.
- Check that numbers in the final reply match the function results.
- Add conversation memory, so a follow-up can supply missing marks.

## 8. Limitations of the free API
- Requests and tokens are rate limited per minute and per day.
- Models are retired often: the older Llama models used in many tutorials were shut down in August 2026, so the model name is configurable through `GROQ_MODEL`.
- `openai/gpt-oss-120b` does not make parallel tool calls, so multi-function questions need several round trips.

## Areas for improvement
- The agent answers one question at a time and forgets it afterwards.
- It cannot read marks from a file or compare semesters.
- Semantic Kernel has been succeeded by Microsoft Agent Framework, which would be the choice for a new long-term project.
