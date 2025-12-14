import json
import re
import argparse
from datetime import datetime
from typing import Dict, Any
from difflib import SequenceMatcher

TOKEN_CHAR_RATIO = 4.0
PRICE_PER_1K_TOKENS_USD = 0.003
PARTIAL_SIM_THRESHOLD = 0.5
FUZZY_SIM_THRESHOLD = 0.75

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

def token_estimate_from_text(s: str) -> int:
    return max(1, int(len(s) / TOKEN_CHAR_RATIO))

def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def save_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def evaluate_chatbot_responses(chat_path: str, context_path: str) -> Dict:
    chat_data = load_json(chat_path)
    context_data = load_json(context_path)
    
    turns = chat_data.get("conversation_turns", [])
    vectors = context_data.get("data", {}).get("vector_data", [])
    
    results = {
        "chat_id": chat_data.get("chat_id"),
        "total_turns": len(turns),
        "total_vectors": len(vectors),
        "analysis": []
    }
    
    for turn in turns:
        if turn.get("role") == "AI/Chatbot":
            message = normalize_text(turn.get("message", ""))
            tokens = token_estimate_from_text(turn.get("message", ""))
            
            best_match = {"id": None, "similarity": 0, "source": None, "text_excerpt": ""}
            for vector in vectors:
                vector_text = normalize_text(vector.get("text", ""))
                sim_score = similarity(message, vector_text)
                if sim_score > best_match["similarity"]:
                    best_match = {
                        "id": vector.get("id"),
                        "similarity": round(sim_score, 3),
                        "source": vector.get("source_url"),
                        "text_excerpt": vector.get("text", "")[:200] + "..."
                    }
            
            results["analysis"].append({
                "turn": turn.get("turn"),
                "message_length": len(turn.get("message", "")),
                "estimated_tokens": tokens,
                "best_matching_vector": best_match
            })
    
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deterministic RAG-based LLM evaluation pipeline")
    p.add_argument("--chat", default="chat.json", help="Path to chat.json")
    p.add_argument("--context", default="context_vectors.json", help="Path to context_vectors.json")
    p.add_argument("--out", default="evaluation_report.json", help="Output report path")
    return p


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    
    print("Evaluating chatbot responses...")
    report = evaluate_chatbot_responses(args.chat, args.context)
    
    save_json(report, args.out)
    print(f"\nEvaluation Report:")
    print(f"Chat ID: {report['chat_id']}")
    print(f"Total Turns: {report['total_turns']}")
    print(f"Total Context Vectors: {report['total_vectors']}")
    print(f"\nAnalysis of {len(report['analysis'])} AI responses:")
    
    for item in report['analysis']:
        print(f"\nTurn {item['turn']}:")
        print(f"  Message Length: {item['message_length']} chars")
        print(f"  Estimated Tokens: {item['estimated_tokens']}")
        match = item['best_matching_vector']
        print(f"  Best Match (Vector ID {match['id']}): {match['similarity']} similarity")
        print(f"  Source: {match['source']}")
    
    print(f"\nReport saved to: {args.out}")


if __name__ == "__main__":
    main()