import json
import re
from typing import Any

def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def print_json_sample(path: str, items: int = 5) -> None:
    """Print a sample of JSON data"""
    data = load_json(path)
    if isinstance(data, list):
        sample = data[:items]
    else:
        sample = data
    print(json.dumps(sample, indent=2))
    
def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = s.lower()
    s = s.replace('\n', ' ')
    s = re.sub(r"\s+", " ", s)
    s = s.strip()
    return s

print_json_sample("sample-chat-conversation-01.json", items=2)