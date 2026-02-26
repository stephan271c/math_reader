import os, requests, json
from dotenv import load_dotenv

load_dotenv()
system_prompt_content = 'You are GLM, an AI assistant created by Z AI.'
user_prompt_content = 'which one is bigger, 9.11 or 9.9? think carefully.'
invoke_url = 'https://integrate.api.nvidia.com/v1/chat/completions'
headers = {
  'Authorization': f'Bearer {os.environ.get("NVIDIA_API_KEY")}',
  'Accept': 'application/json'
}
payload = {
  'model': 'z-ai/glm5',
  'messages': [
        {'role': 'system', 'content': system_prompt_content},
        {'role': 'user', 'content': user_prompt_content},
  ],
  'max_tokens': 16384,
  'temperature': 1.00,
  'top_p': 1.00,
  'stream': False,
  'chat_template_kwargs': {'enable_thinking': True, 'clear_thinking': False},
}
res = requests.post(invoke_url, headers=headers, json=payload)
print(f"Status code: {res.status_code}")
if res.status_code != 200:
    print(f"Response text: {res.text}")
else:
    print(json.dumps(res.json(), indent=2))
