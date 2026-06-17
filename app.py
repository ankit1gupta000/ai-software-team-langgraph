import streamlit as st
from agents import run_software_team
from code_team import run_code_team

st.set_page_config(
    page_title="AI Software Engineering Team",
    page_icon="🤖",
    layout="wide"
)

st.sidebar.title("🤖 AI Software Team")

mode = st.sidebar.radio(
    "Choose Mode:",
    [
        "Project Blueprint Generator",
        "Self-Debugging Code Generator"
    ]
)

st.title("🤖 AI Software Engineering Team using LangGraph")

if mode == "Project Blueprint Generator":
    st.subheader("📄 Project Blueprint Generator")

    sample_prompt = st.sidebar.selectbox(
        "Choose sample blueprint prompt:",
        [
            "Build a school management system with login, student dashboard, teacher dashboard, admin dashboard, attendance, courses, fees, and AI tutor.",
            "Build an AI resume analyzer that checks ATS score, skills, job match, and interview questions.",
            "Build an AI marketing manager that creates strategy, LinkedIn posts, email campaigns, hashtags, and reports.",
            "Build a hospital appointment system with patient login, doctor availability, booking, payments, and reminders.",
            "Build a fake news detection system that checks article credibility, claims, sources, and final verdict."
        ]
    )

    st.write(
        "Enter a software project idea. The AI team will generate requirements, architecture, "
        "frontend plan, backend APIs, database schema, testing plan, and documentation."
    )

    project_idea = st.text_area(
        "Enter your project idea:",
        value=sample_prompt,
        height=150
    )

    generate = st.button("Generate Project Blueprint", type="primary")

    if generate:
        if not project_idea.strip():
            st.warning("Please enter a project idea first.")
        else:
            try:
                with st.spinner("AI Software Engineering Team is creating blueprint..."):
                    result = run_software_team(project_idea)

                st.success("Project blueprint generated successfully!")

                final_report = result["final_output"]

                st.subheader("📄 Final Project Blueprint")
                st.markdown(final_report)

                st.download_button(
                    label="Download Blueprint as Markdown",
                    data=final_report,
                    file_name="project_blueprint.md",
                    mime="text/markdown"
                )

                st.divider()

                st.subheader("🧠 Agent Outputs")

                with st.expander("Supervisor Agent Output"):
                    st.markdown(result["supervisor_notes"])

                with st.expander("Requirement Agent Output"):
                    st.markdown(result["requirements"])

                with st.expander("Architecture Agent Output"):
                    st.markdown(result["architecture"])

                with st.expander("Frontend Agent Output"):
                    st.markdown(result["frontend"])

                with st.expander("Backend Agent Output"):
                    st.markdown(result["backend"])

                with st.expander("Database Agent Output"):
                    st.markdown(result["database"])

                with st.expander("Testing Agent Output"):
                    st.markdown(result["testing"])

            except Exception as e:
                st.error("Something went wrong while generating the blueprint.")
                st.code(str(e))
                st.info("Try using a shorter project idea or wait for Groq token limit to reset.")


elif mode == "Self-Debugging Code Generator":
    st.subheader("🛠️ Self-Debugging Code Generator")

    st.write(
        "Enter a Python coding task. The LangGraph agent team will plan, write code, "
        "run it, debug errors automatically, and show the final working code."
    )

    sample_code_prompt = st.sidebar.selectbox(
        "Choose sample coding prompt:",
        [
            "Create a Python program that uses sample student names and marks, calculates average marks, finds the topper, and prints a summary.",
            "Create a Python calculator program that performs addition, subtraction, multiplication, and division using sample numbers.",
            "Create a Python todo list program using a list of sample tasks. It should add, complete, and display tasks.",
            "Create a Python program that analyzes sample sales data and prints total sales, average sales, and best product.",
            "Create a Python program that manages a simple library with sample books, borrowers, and available status."
        ]
    )

    user_task = st.text_area(
        "Enter coding task:",
        value=sample_code_prompt,
        height=150
    )

    run_button = st.button("Generate, Run and Debug Code", type="primary")

    if run_button:
        if not user_task.strip():
            st.warning("Please enter a coding task first.")
        else:
            try:
                with st.spinner("Agents are planning, coding, running, and debugging..."):
                    result = run_code_team(user_task)

                if result["status"] == "success":
                    st.success("Code generated and executed successfully!")
                else:
                    st.error("Code generation failed after debugging attempts.")

                st.subheader("📌 Final Report")
                st.markdown(result["final_report"])

                st.download_button(
                    label="Download Final Code",
                    data=result["code"],
                    file_name="generated_app.py",
                    mime="text/x-python"
                )

                st.download_button(
                    label="Download Final Report",
                    data=result["final_report"],
                    file_name="code_generation_report.md",
                    mime="text/markdown"
                )

                st.divider()

                st.subheader("🧠 Agent Workflow Outputs")

                with st.expander("Planner Agent Output"):
                    st.markdown(result["plan"])

                with st.expander("Final Code"):
                    st.code(result["code"], language="python")

                with st.expander("Program Output"):
                    st.code(result["output"], language="text")

                with st.expander("Debug History - Errors and Fixes", expanded=True):
                    for item in result["debug_history"]:
                        st.markdown(item)

                with st.expander("Error Output"):
                    st.code(result["error"], language="text")

                with st.expander("Reviewer Agent Output"):
                    st.markdown(result["review"])

                st.info(f"Total attempts used: {result['attempts']}")

            except Exception as e:
                st.error("Something went wrong in the self-debugging workflow.")
                st.code(str(e))
                st.info("Try using a simpler coding task or wait for Groq token limit to reset.")