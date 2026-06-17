from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()


class SoftwareTeamState(TypedDict):
    project_idea: str
    supervisor_notes: str
    requirements: str
    architecture: str
    frontend: str
    backend: str
    database: str
    testing: str
    documentation: str
    final_output: str


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    max_tokens=650
)


def call_llm(prompt: str) -> str:
    response = llm.invoke(prompt)
    return response.content


def short_text(text: str, limit: int = 900) -> str:
    if not text:
        return ""
    return text[:limit]


def supervisor_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Supervisor Agent for an AI Software Engineering Team.

User project idea:
{state["project_idea"]}

Your task:
Understand the project and guide the other agents.

Give short notes only:
1. Project type
2. Main goal
3. Important modules
4. Suggested complexity level
5. Special instruction for other agents

Keep it short.
"""
    return {"supervisor_notes": call_llm(prompt)}


def requirement_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Requirement Analyst Agent.

Project idea:
{state["project_idea"]}

Supervisor notes:
{short_text(state["supervisor_notes"], 700)}

Create software requirements.

Include:
1. Project overview
2. Main users
3. Core features
4. Functional requirements
5. Non-functional requirements
6. Assumptions

Keep it short and practical.
"""
    return {"requirements": call_llm(prompt)}


def architecture_agent(state: SoftwareTeamState):
    prompt = f"""
You are a System Architect Agent.

Project idea:
{state["project_idea"]}

Supervisor notes:
{short_text(state["supervisor_notes"], 500)}

Requirements:
{short_text(state["requirements"], 700)}

Design architecture.

Include:
1. Tech stack
2. High-level architecture
3. Folder structure
4. Data flow
5. Security
6. Deployment plan

Keep it short.
"""
    return {"architecture": call_llm(prompt)}


def frontend_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Frontend Developer Agent.

Project idea:
{state["project_idea"]}

Architecture:
{short_text(state["architecture"], 700)}

Plan frontend.

Include:
1. Pages/routes
2. Components
3. UI layout
4. State management
5. API integration points
6. User flow

Keep it short.
"""
    return {"frontend": call_llm(prompt)}


def backend_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Backend Developer Agent.

Project idea:
{state["project_idea"]}

Frontend plan:
{short_text(state["frontend"], 600)}

Architecture:
{short_text(state["architecture"], 600)}

Plan backend.

Include:
1. API endpoints
2. Request/response examples
3. Authentication
4. Business logic
5. Error handling
6. Folder structure

Keep it short.
"""
    return {"backend": call_llm(prompt)}


def database_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Database Engineer Agent.

Project idea:
{state["project_idea"]}

Backend plan:
{short_text(state["backend"], 700)}

Design database.

Include:
1. Tables
2. Important columns
3. Relationships
4. Primary keys and foreign keys
5. Small SQL example
6. Indexing/security notes

Keep it short.
"""
    return {"database": call_llm(prompt)}


def testing_agent(state: SoftwareTeamState):
    prompt = f"""
You are a QA Testing Agent.

Project idea:
{state["project_idea"]}

Frontend:
{short_text(state["frontend"], 500)}

Backend:
{short_text(state["backend"], 500)}

Database:
{short_text(state["database"], 500)}

Create testing plan.

Include:
1. Unit tests
2. API tests
3. UI tests
4. Database tests
5. Security tests
6. Example test cases

Keep it short.
"""
    return {"testing": call_llm(prompt)}


def documentation_agent(state: SoftwareTeamState):
    prompt = f"""
You are a Documentation Agent.

Create final README-style project blueprint.

Project idea:
{state["project_idea"]}

Supervisor:
{short_text(state["supervisor_notes"], 500)}

Requirements:
{short_text(state["requirements"], 600)}

Architecture:
{short_text(state["architecture"], 600)}

Frontend:
{short_text(state["frontend"], 500)}

Backend:
{short_text(state["backend"], 500)}

Database:
{short_text(state["database"], 500)}

Testing:
{short_text(state["testing"], 400)}

Use this format:

# Project Title

## 1. Project Description

## 2. Main Features

## 3. Tech Stack

## 4. System Architecture

## 5. Frontend Plan

## 6. Backend API Plan

## 7. Database Schema Summary

## 8. Testing Plan

## 9. Deployment Steps

## 10. Resume-Friendly Summary

Keep it clean and medium length.
"""
    final_doc = call_llm(prompt)
    return {
        "documentation": final_doc,
        "final_output": final_doc
    }


def build_graph():
    graph = StateGraph(SoftwareTeamState)

    graph.add_node("supervisor_agent", supervisor_agent)
    graph.add_node("requirement_agent", requirement_agent)
    graph.add_node("architecture_agent", architecture_agent)
    graph.add_node("frontend_agent", frontend_agent)
    graph.add_node("backend_agent", backend_agent)
    graph.add_node("database_agent", database_agent)
    graph.add_node("testing_agent", testing_agent)
    graph.add_node("documentation_agent", documentation_agent)

    graph.add_edge(START, "supervisor_agent")
    graph.add_edge("supervisor_agent", "requirement_agent")
    graph.add_edge("requirement_agent", "architecture_agent")
    graph.add_edge("architecture_agent", "frontend_agent")
    graph.add_edge("frontend_agent", "backend_agent")
    graph.add_edge("backend_agent", "database_agent")
    graph.add_edge("database_agent", "testing_agent")
    graph.add_edge("testing_agent", "documentation_agent")
    graph.add_edge("documentation_agent", END)

    return graph.compile()


def run_software_team(project_idea: str):
    app = build_graph()

    initial_state = {
        "project_idea": project_idea,
        "supervisor_notes": "",
        "requirements": "",
        "architecture": "",
        "frontend": "",
        "backend": "",
        "database": "",
        "testing": "",
        "documentation": "",
        "final_output": ""
    }

    result = app.invoke(initial_state)
    return result