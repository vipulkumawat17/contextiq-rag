"""Write the answer with an LLM, using ONLY the chunks we found ("grounded").

How grounding and citations work:
1. build_context() numbers the chunks [1], [2], [3], [4] and puts each
   chunk's source and section next to its number.
2. SYSTEM_PROMPT tells the model: use only these passages, put [n] after
   every sentence, and if the answer isn't there, reply with NO_ANSWER.
3. After the model answers, strip_invalid_citations() removes any [n] that
   doesn't exist (say [7] when there are only 4 passages), and
   extract_citations() lists which passages were actually used.

LLM_PROVIDER=gemini (default, same GEMINI_API_KEY as embeddings) or groq.
"""
import re
import time

from .config import Settings

NO_ANSWER = "I cannot answer this based on the provided text."

SYSTEM_PROMPT = f"""You are a careful assistant that answers ONLY from the numbered context passages.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- After every sentence that uses a passage, cite it inline as [n], where n is the passage number. Cite several like [1][3].
- Never cite a number that is not in the context.
- If the context does not contain the answer, reply with exactly: "{NO_ANSWER}"
- If the context answers only part of the question, answer that part and say what is missing.
- Be concise: at most 6 sentences unless the question asks for a list."""

CITATION = re.compile(r"\[(\d+)\]")


def build_context(passages: list[dict]) -> str:
    """Number the passages so the model can cite them:

    [1] (source: Northwind Software Refund Policy > Processing time)
    Once a refund is approved, ...
    """
    blocks = []
    for i, p in enumerate(passages, 1):
        head = f"[{i}] (source: {p.get('title') or p.get('source')}"
        if p.get("section"):
            head += f" > {p['section']}"
        blocks.append(f"{head})\n{p['text']}")
    return "\n\n---\n\n".join(blocks)


def extract_citations(answer: str, n_passages: int) -> list[int]:
    """Which passage numbers the answer cites, such as [1, 3]."""
    nums = {int(m) for m in CITATION.findall(answer)}
    return sorted(n for n in nums if 1 <= n <= n_passages)


def strip_invalid_citations(answer: str, n_passages: int) -> str:
    """Remove made-up citations like [9] when there are only 4 passages."""
    def keep(m: re.Match) -> str:
        return m.group(0) if 1 <= int(m.group(2)) <= n_passages else ""

    # (\s*) also removes the space before a bad citation, so "days [9]." becomes "days."
    return re.sub(r"(\s*)\[(\d+)\]", keep, answer).strip()


def is_no_answer(answer: str) -> bool:
    """True if the model used the fallback sentence (with or without the final dot)."""
    return NO_ANSWER.rstrip(".").lower() in answer.lower()

def with_retry(call, tries: int = 4, wait: float = 2.0):
    """Run call(); if the server is busy (429/500/503), wait and try again.

    Waits 2 s, 4 s, 8 s between tries. Any other error is raised at once.
    """
    for attempt in range(1, tries + 1):
        try:
            return call()
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if code not in (429, 500, 503) or attempt == tries:
                raise
            print(f"  (LLM busy: {code}. Retry {attempt}/{tries - 1} in {wait:.0f} s)")
            time.sleep(wait)
            wait *= 2



class Generator:
    def __init__(self, s: Settings):
        self.provider = s.llm_provider
        self.model = s.llm_model
        self.temperature = s.llm_temperature
        self.max_tokens = s.llm_max_tokens
        if self.provider == "gemini":
            from google import genai

            if not s.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in backend/.env")
            self.client = genai.Client(api_key=s.gemini_api_key)
        elif self.provider == "groq":
            from groq import Groq

            if not s.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set in backend/.env")
                self.client = Groq(api_key=s.groq_api_key)
        elif self.provider == "cohere":
            import cohere
    
            if not s.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is not set in backend/.env")
            self.client = cohere.ClientV2(api_key=s.cohere_api_key)
        else:
            raise ValueError(f"Unknown LLM_PROVIDER={self.provider!r}. Use gemini, groq or cohere.")
    def generate(self, question: str, passages: list[dict]) -> dict:
        """Returns {"answer", "prompt_tokens", "completion_tokens"}."""
        user_msg = f"Context:\n\n{build_context(passages)}\n\nQuestion: {question}"
        if self.provider == "gemini":
            return self._gemini(user_msg)
        if self.provider == "cohere":
            return self._cohere(user_msg)
        return self._groq(user_msg)

    def _gemini(self, user_msg: str) -> dict:
        from google.genai import types

        # No max_output_tokens here: Gemini's "thinking" tokens count against
        # it, and a tight cap can give an empty answer. The prompt keeps it short.
        resp = with_retry(lambda: self.client.models.generate_content(
            model=self.model,
            contents=user_msg,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=self.temperature),
        ))

        u = resp.usage_metadata
        # Thinking tokens are billed as output tokens, so we count them too.
        completion = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return {
            "answer": (resp.text or "").strip(),
            "prompt_tokens": getattr(u, "prompt_token_count", 0) or 0,
            "completion_tokens": completion,
        }

    def _groq(self, user_msg: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        )
        u = resp.usage
        return {
            "answer": (resp.choices[0].message.content or "").strip(),
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
        }

    
    def _cohere(self, user_msg: str) -> dict:
        resp = with_retry(lambda: self.client.chat(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        ))
        text = "".join(getattr(part, "text", "") or "" for part in (resp.message.content or []))
        tokens = resp.usage.tokens if resp.usage else None
        return {
            "answer": text.strip(),
            "prompt_tokens": int(getattr(tokens, "input_tokens", 0) or 0),
            "completion_tokens": int(getattr(tokens, "output_tokens", 0) or 0),
        }