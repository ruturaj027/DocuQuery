
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq, APIStatusError

# Load .env from the project folder
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

print("API key exists:", bool(api_key))
print("Model:", model)

if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Check your .env file."
    )

client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Reply with Hello"}
        ],
        max_completion_tokens=100
    )
    print("SUCCESS:", response.choices[0].message.content)

except APIStatusError as error:
    print("STATUS:", error.status_code)
    print("ERROR:", error.response.text)
    raise
