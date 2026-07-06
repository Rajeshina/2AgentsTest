import os
from dotenv import load_dotenv
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# Define our state
class GraphState(TypedDict):
    topic: str
    joke: str
    critique: str

# Initialize the LLM
# This relies on GOOGLE_API_KEY being set in the environment by load_dotenv(), 
# or we can pass GEMINI_API_KEY if we map it.
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

# We use Gemini 1.5 Flash
try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
except Exception as e:
    print(f"Error initializing LLM (Did you set GEMINI_API_KEY?): {e}")
    exit(1)


# Define our nodes (Agents)
def comedian_node(state: GraphState) -> GraphState:
    print("-> Comedian is writing a joke...")
    prompt = f"You are a comedian. Write a short joke about: {state['topic']}"
    response = llm.invoke(prompt)
    return {"joke": response.content}

def critic_node(state: GraphState) -> GraphState:
    print("-> Critic is reviewing the joke...")
    prompt = f"You are a comedy critic. Review this joke and rate it out of 10:\n\n{state['joke']}"
    response = llm.invoke(prompt)
    return {"critique": response.content}

# Build the graph
workflow = StateGraph(GraphState)

workflow.add_node("comedian", comedian_node)
workflow.add_node("critic", critic_node)

workflow.add_edge(START, "comedian")
workflow.add_edge("comedian", "critic")
workflow.add_edge("critic", END)

app = workflow.compile()

if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("Please set GEMINI_API_KEY in your .env file.")
        exit(1)
        
    initial_state = {"topic": "Artificial Intelligence Agents", "joke": "", "critique": ""}
    print("Starting LangGraph...")
    result = app.invoke(initial_state)
    
    print("========================================")
    print("FINAL STATE FROM LANGGRAPH:")
    print("Topic:", result["topic"])
    print("\nJoke:", result["joke"])
    print("\nCritique:", result["critique"])
    print("========================================")
