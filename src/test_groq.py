import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
try:
    response = client.chat.completions.create(
        messages=[{'role': 'user', 'content': 'Output valid JSON with key "hello" and value "world"'}],
        model='qwen/qwen3.8-27b',
        response_format={'type': 'json_object'}
    )
    print("SUCCESS qwen/qwen3.8-27b:", response.choices[0].message.content)
except Exception as e:
    print("ERROR qwen/qwen3.8-27b:", str(e))

try:
    response = client.chat.completions.create(
        messages=[{'role': 'user', 'content': 'Output valid JSON with key "hello" and value "world"'}],
        model='allam-2-7b',
        response_format={'type': 'json_object'}
    )
    print("SUCCESS allam-2-7b:", response.choices[0].message.content)
except Exception as e:
    print("ERROR allam-2-7b:", str(e))
