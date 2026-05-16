import requests
from typing import List, Optional


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    def embed(self, texts: List[str], model: str = "mxbai-embed-large") -> List[List[float]]:
        """Call Ollama embed endpoint. Returns list of vectors."""
        url = f"{self.base_url}/api/embed"
        payload = {"model": model, "input": texts}
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Ollama's embed response typically contains 'embeddings'
        if "embeddings" in data:
            return data["embeddings"]
        # fallback if different key
        return data

    def generate(self, prompt: str, model: str = "llama3.2", max_tokens: int = 512, temperature: float = 0.0) -> str:
        """Call Ollama generate endpoint and return text output."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns a structured streaming format; try to extract text
        if isinstance(data, dict) and "result" in data:
            return data["result"]
        # If array of chunks
        if isinstance(data, list):
            # join text fields
            parts = []
            for item in data:
                if isinstance(item, dict) and "content" in item:
                    parts.append(item["content"])
            return "".join(parts)
        return str(data)
