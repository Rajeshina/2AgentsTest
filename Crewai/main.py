import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process

# Load environment variables
load_dotenv()

# We set the LLM model to use Gemini via litellm which CrewAI uses under the hood
os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

# Define the Comedian Agent
comedian = Agent(
    role="Stand-up Comedian",
    goal="Write the funniest possible joke about a given topic.",
    backstory="You are a veteran stand-up comedian known for witty observations.",
    verbose=True,
    allow_delegation=False,
    llm="gemini/gemini-2.5-flash"
)

# Define the Critic Agent
critic = Agent(
    role="Comedy Critic",
    goal="Review jokes and provide constructive feedback and a rating out of 10.",
    backstory="You are a tough but fair comedy critic for a major newspaper. You appreciate clever humor.",
    verbose=True,
    allow_delegation=False,
    llm="gemini/gemini-2.5-flash"
)

# Define the Tasks
write_joke = Task(
    description="Write a short, funny joke about the following topic: {topic}",
    expected_output="A single funny joke.",
    agent=comedian
)

review_joke = Task(
    description="Review the joke produced by the comedian. Provide a short critique and a rating out of 10.",
    expected_output="A critique and a rating out of 10.",
    agent=critic
)

# Create the Crew
crew = Crew(
    agents=[comedian, critic],
    tasks=[write_joke, review_joke],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    result = crew.kickoff(inputs={'topic': 'Artificial Intelligence Agents'})
    print("========================================")
    print("FINAL RESULT FROM CREWAI:")
    print(result)
    print("========================================")
