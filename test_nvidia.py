import os, requests, json
from dotenv import load_dotenv

load_dotenv()
system_prompt_content = 'You are Kimi, an AI assistant created by Moonshot AI.'
user_prompt_content = 'which one is bigger, 9.11 or 9.9? think carefully.'
invoke_url = 'https://integrate.api.nvidia.com/v1/chat/completions'
headers = {
  'Authorization': f'Bearer {os.environ.get("NVIDIA_API_KEY")}',
  'Accept': 'application/json'
}
payload = {
  'model': 'moonshotai/kimi-k2.5',
  'messages': [
        {'role': 'system', 'content': system_prompt_content},
        {'role': 'user', 'content': [{'type': 'text', 'text': user_prompt_content}]},
  ],
  'max_tokens': 1000,
  'temperature': 1.00,
  'top_p': 1.00,
  'stream': False,
  'chat_template_kwargs': {'thinking':True},
}
res = requests.post(invoke_url, headers=headers, json=payload)
print(json.dumps(res.json(), indent=2))
