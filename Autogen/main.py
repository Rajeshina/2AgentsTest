import os
from dotenv import load_dotenv
from autogen import ConversableAgent

load_dotenv()

# Configure the LLM for Gemini
llm_config = {
    "config_list": [
        {
            "model": "gemini-2.5-flash",
            "api_key": os.getenv("GEMINI_API_KEY"),
            "api_type": "google"
        }
    ]
}

# Define the Comedian Agent
comedian = ConversableAgent(
    name="Comedian",
    system_message="You are a veteran stand-up comedian. When given a topic, you write a short, funny joke. Only respond with the joke.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

# Define the Critic Agent
critic = ConversableAgent(
    name="Critic",
    system_message="You are a comedy critic. You review jokes. When someone tells you a joke, you give a short critique and a rating out of 10.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

if __name__ == "__main__":
    # Start the conversation
    # The critic asks for a joke, the comedian replies, and the critic reviews it.
    chat_result = critic.initiate_chat(
        comedian,
        message="Tell me a joke about Artificial Intelligence Agents.",
        max_turns=2 # Turn 1: Comedian replies with joke, Turn 2: Critic replies with review
    )
    print("========================================")
    print("CHAT HISTORY FROM AUTOGEN:")
    for msg in chat_result.chat_history:
        print(f"--- {msg.get('name', 'User')} ---\n{msg.get('content', '')}\n")
    print("========================================")
