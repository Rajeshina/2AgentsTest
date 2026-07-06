# 2AgentsTest: The Comedian and Critic

This repository is a sandbox for testing and comparing three popular Agentic AI frameworks: **LangChain (LangGraph)**, **AutoGen (ag2)**, and **CrewAI**.

In all three implementations, we build the same simple 2-agent scenario:
1. **The Comedian Agent:** Writes a short, funny joke based on a given topic.
2. **The Critic Agent:** Reads the joke, provides constructive feedback, and gives it a rating out of 10.

All agents are powered by Google's **Gemini 2.5 Flash** model.

## Setup Instructions

This project uses `uv` for lightning-fast dependency management.

1. **Set your API Key:**
   Create a `.env` file in the root directory and add your Google Gemini API key:
   ```bash
   GEMINI_API_KEY="your_api_key_here"
   ```
   *(Note: The `.env` file is excluded from version control via `.gitignore` to keep your keys safe).*

## Running the Examples

### 1. AutoGen (ag2)
AutoGen operates like a chatroom. We define two `ConversableAgent`s and set a `max_turns` limit so they don't chat back and forth forever.
**To run:**
```bash
uv run Autogen/main.py
```

### 2. LangChain (LangGraph)
LangGraph manages state via a graph. We define a dictionary (State) containing the topic, joke, and critique, and pass it sequentially between the Comedian Node and Critic Node.
**To run:**
```bash
uv run Langchain/main.py
```

### 3. CrewAI
CrewAI treats agents like employees in an assembly line. We define two Agents, two Tasks, and group them in a Crew with a sequential process.
*Note: Due to a strict OS/architecture dependency issue with `lancedb` in `uv`'s lockfile resolution, `crewai` was installed directly into the virtual environment using `uv pip install crewai` rather than added to `pyproject.toml`.*
**To run:**
You must use the virtual environment's python directly (do NOT use `uv run` as it will try to uninstall it):
```bash
.venv/bin/python Crewai/main.py
```
