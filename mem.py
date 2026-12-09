from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
from mem0 import Memory
import os

client = OpenAI()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO_CONNECTION_URI=os.getenv("NEO_CONNECTION_URI")
NEO_USERNAME=os.getenv("NEO_USERNAME")
NEO_PASSWORD=os.getenv("NEO_PASSWORD")

config = {
    "version": "v1.1",
    "embedder": {
        "provider": "openai",
        "config": {
            "api_key": OPENAI_API_KEY,
            "model": "text-embedding-3-small",
        },
    },
    "llm": {
        "provider": "openai",
        "config": {
            "api_key": OPENAI_API_KEY,
            "model": "gpt-4.1-mini",
            "temperature": 0.1,
        },
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": NEO_CONNECTION_URI,
            "username": NEO_USERNAME,
            "password": NEO_PASSWORD,
            "database": os.getenv("NEO_DATABASE"),
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 1536,
        },
    },
}

mem_client = Memory.from_config(config)
while True:
    user_query = input("Ask something >")
    search_memory = mem_client.search(query=user_query, user_id= "yash")

    memories = [
        f"ID: {mem.get("id")}, Memory: {mem.get("memory")}" for mem in search_memory.get("results")
    ]
    SYSTEM_PROMPT=f"""
    Here is the context about the user
    {memories}
    """
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]
    )

    ai_response = response.choices[0].message.content

    print(f"AI response is {ai_response}")

    mem_client.add(
        user_id="yash",
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("Memory has been saved in mem_client")