import os
import re
import sys
import subprocess
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()


class CodeTeamState(TypedDict):
    user_task: str
    plan: str
    code: str
    output: str
    error: str
    status: str
    attempts: int
    max_attempts: int
    review: str
    debug_history: List[str]
    final_report: str


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    max_tokens=1200
)

WORKSPACE_DIR = "workspace"
GENERATED_FILE = os.path.join(WORKSPACE_DIR, "generated_app.py")
CODE_FENCE = "`" * 3


def call_llm(prompt: str) -> str:
    response = llm.invoke(prompt)
    return response.content


def extract_python_code(text: str) -> str:
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    return text.strip()


def basic_safety_check(code: str):
    blocked_patterns = [
        "os.remove",
        "os.rmdir",
        "shutil.rmtree",
        "socket",
        "requests.",
        "urllib",
        "open('/",
        'open("C:',
        "eval(",
        "exec(",
        "__import__",
        "pip install",
        "rm -rf",
        "del /",
    ]

    lowered_code = code.lower()

    for pattern in blocked_patterns:
        if pattern.lower() in lowered_code:
            return False, f"Blocked unsafe code pattern: {pattern}"

    return True, "safe"


def planner_agent(state: CodeTeamState):
    prompt = f"""
You are a Planner Agent in an AI Software Engineering Team.

User coding task:
{state["user_task"]}

Create a short implementation plan for a Python program.

Rules:
- Keep it simple.
- The program must run directly with python generated_app.py.
- Avoid external packages.
- Avoid input() because the program should run automatically.
- Use sample data inside the code when needed.
- The program should print clear output.

Return:
1. Goal
2. Program logic
3. Main functions/classes
4. Expected output
"""
    plan = call_llm(prompt)
    return {"plan": plan}


def code_writer_agent(state: CodeTeamState):
    prompt = f"""
You are a Code Writer Agent.

User task:
{state["user_task"]}

Implementation plan:
{state["plan"]}

Write a complete working Python program.

Rules:
- Return only Python code inside one markdown python code block.
- Do not explain anything outside the code.
- Do not use external libraries.
- Do not use input().
- Use sample data inside the program if needed.
- The file must run directly using: python generated_app.py
- Print useful output.
- Keep the code clean and beginner-friendly.
"""
    response = call_llm(prompt)
    code = extract_python_code(response)

    if "DEBUG_TEST" in state["user_task"].upper() and state["attempts"] == 0:
        code = code + "\n\nprint(undefined_variable_for_debug_test)"

    new_attempt = state["attempts"] + 1

    history = state["debug_history"] + [
        f"## Attempt {new_attempt}: Code Writer Agent generated code\n\n"
        f"{CODE_FENCE}python\n{code}\n{CODE_FENCE}\n"
    ]

    return {
        "code": code,
        "attempts": new_attempt,
        "debug_history": history
    }


def run_code_tool(state: CodeTeamState):
    os.makedirs(WORKSPACE_DIR, exist_ok=True)

    code = state["code"]

    is_safe, safety_message = basic_safety_check(code)

    if not is_safe:
        history = state["debug_history"] + [
            f"## Attempt {state['attempts']}: Safety Check Failed\n\n"
            f"Error:\n\n{CODE_FENCE}text\n{safety_message}\n{CODE_FENCE}\n"
        ]

        return {
            "status": "error",
            "output": "",
            "error": safety_message,
            "debug_history": history
        }

    with open(GENERATED_FILE, "w", encoding="utf-8") as file:
        file.write(code)

    try:
        result = subprocess.run(
            [sys.executable, GENERATED_FILE],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode == 0:
            history = state["debug_history"] + [
                f"## Attempt {state['attempts']}: Code Ran Successfully\n\n"
                f"Output:\n\n{CODE_FENCE}text\n{result.stdout}\n{CODE_FENCE}\n"
            ]

            return {
                "status": "success",
                "output": result.stdout,
                "error": "",
                "debug_history": history
            }

        history = state["debug_history"] + [
            f"## Attempt {state['attempts']}: Code Faced Error\n\n"
            f"Error:\n\n{CODE_FENCE}text\n{result.stderr}\n{CODE_FENCE}\n"
            f"Output before error:\n\n{CODE_FENCE}text\n{result.stdout}\n{CODE_FENCE}\n"
        ]

        return {
            "status": "error",
            "output": result.stdout,
            "error": result.stderr,
            "debug_history": history
        }

    except subprocess.TimeoutExpired:
        error_msg = "Program timed out after 10 seconds. Possible infinite loop."

        history = state["debug_history"] + [
            f"## Attempt {state['attempts']}: Timeout Error\n\n"
            f"Error:\n\n{CODE_FENCE}text\n{error_msg}\n{CODE_FENCE}\n"
        ]

        return {
            "status": "error",
            "output": "",
            "error": error_msg,
            "debug_history": history
        }

    except Exception as e:
        error_msg = str(e)

        history = state["debug_history"] + [
            f"## Attempt {state['attempts']}: Runtime Error\n\n"
            f"Error:\n\n{CODE_FENCE}text\n{error_msg}\n{CODE_FENCE}\n"
        ]

        return {
            "status": "error",
            "output": "",
            "error": error_msg,
            "debug_history": history
        }


def debugger_agent(state: CodeTeamState):
    prompt = f"""
You are a Debugger Agent.

The generated Python code failed.

User task:
{state["user_task"]}

Current code:
{state["code"]}

Error:
{state["error"]}

Output before error:
{state["output"]}

Fix the code.

Rules:
- Return only the full corrected Python code inside one markdown python code block.
- Do not explain outside the code.
- Do not use external packages.
- Do not use input().
- Use sample data if required.
- Make sure it runs directly.
"""
    response = call_llm(prompt)
    fixed_code = extract_python_code(response)

    explanation_prompt = f"""
Explain shortly how the debugger fixed this error.

Error:
{state["error"]}

Old code:
{state["code"]}

Fixed code:
{fixed_code}

Keep it simple in 3 bullet points.
"""
    fix_explanation = call_llm(explanation_prompt)

    history = state["debug_history"] + [
        f"## Debugger Agent Fix After Attempt {state['attempts']}\n\n"
        f"### What was the error?\n\n"
        f"{CODE_FENCE}text\n{state['error']}\n{CODE_FENCE}\n\n"
        f"### How self-debugger solved it\n\n"
        f"{fix_explanation}\n\n"
        f"### Fixed Code\n\n"
        f"{CODE_FENCE}python\n{fixed_code}\n{CODE_FENCE}\n"
    ]

    return {
        "code": fixed_code,
        "attempts": state["attempts"] + 1,
        "debug_history": history
    }


def reviewer_agent(state: CodeTeamState):
    prompt = f"""
You are a Code Reviewer Agent.

The code ran successfully.

User task:
{state["user_task"]}

Final code:
{state["code"]}

Program output:
{state["output"]}

Review the code shortly.

Include:
1. What the code does
2. Why it works
3. Possible improvements
4. Quality score out of 10

Keep it short.
"""
    review = call_llm(prompt)
    return {"review": review}


def final_report_agent(state: CodeTeamState):
    debug_history_text = "\n\n".join(state["debug_history"])

    if state["status"] == "success":
        final_report = (
            "# Self-Debugging Code Generation Completed\n\n"
            "## Status\n"
            "Success\n\n"
            "## Total Attempts\n"
            f"{state['attempts']}\n\n"
            "## Debug History\n\n"
            f"{debug_history_text}\n\n"
            "## Final Code\n\n"
            f"{CODE_FENCE}python\n"
            f"{state['code']}\n"
            f"{CODE_FENCE}\n\n"
            "## Program Output\n\n"
            f"{CODE_FENCE}text\n"
            f"{state['output']}\n"
            f"{CODE_FENCE}\n\n"
            "## Code Review\n\n"
            f"{state['review']}\n"
        )
    else:
        final_report = (
            "# Code Generation Failed\n\n"
            "## Status\n"
            f"Failed after {state['attempts']} attempts.\n\n"
            "## Debug History\n\n"
            f"{debug_history_text}\n\n"
            "## Last Error\n\n"
            f"{CODE_FENCE}text\n"
            f"{state['error']}\n"
            f"{CODE_FENCE}\n\n"
            "## Last Generated Code\n\n"
            f"{CODE_FENCE}python\n"
            f"{state['code']}\n"
            f"{CODE_FENCE}\n\n"
            "## Suggestion\n"
            "Try giving a simpler task or reduce the number of requirements.\n"
        )

    return {"final_report": final_report}


def should_debug_or_finish(state: CodeTeamState):
    if state["status"] == "success":
        return "reviewer_agent"

    if state["attempts"] < state["max_attempts"]:
        return "debugger_agent"

    return "final_report_agent"


def build_code_graph():
    graph = StateGraph(CodeTeamState)

    graph.add_node("planner_agent", planner_agent)
    graph.add_node("code_writer_agent", code_writer_agent)
    graph.add_node("run_code_tool", run_code_tool)
    graph.add_node("debugger_agent", debugger_agent)
    graph.add_node("reviewer_agent", reviewer_agent)
    graph.add_node("final_report_agent", final_report_agent)

    graph.add_edge(START, "planner_agent")
    graph.add_edge("planner_agent", "code_writer_agent")
    graph.add_edge("code_writer_agent", "run_code_tool")

    graph.add_conditional_edges(
        "run_code_tool",
        should_debug_or_finish,
        {
            "debugger_agent": "debugger_agent",
            "reviewer_agent": "reviewer_agent",
            "final_report_agent": "final_report_agent"
        }
    )

    graph.add_edge("debugger_agent", "run_code_tool")
    graph.add_edge("reviewer_agent", "final_report_agent")
    graph.add_edge("final_report_agent", END)

    return graph.compile()


def run_code_team(user_task: str):
    app = build_code_graph()

    initial_state = {
        "user_task": user_task,
        "plan": "",
        "code": "",
        "output": "",
        "error": "",
        "status": "",
        "attempts": 0,
        "max_attempts": 3,
        "review": "",
        "debug_history": [],
        "final_report": ""
    }

    result = app.invoke(initial_state)
    return result