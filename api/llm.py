import os

# The LLM backend is chosen at runtime so the same API can run with a local
# model, a hosted API, or no model at all. This is what lets the service
# deploy cheaply in the cloud while still supporting the full local model.
BACKEND = os.getenv("LLM_BACKEND", "mock").lower()
MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")


def _prompt(question, context):
    return (
        "You are a strategic intelligence advisor to the CEO of BMW Group.\n\n"
        f"Context from the intelligence database:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely and specifically, using only the context above."
    )


def answer(question, context):
    if BACKEND == "ollama":
        return _ollama(question, context)
    if BACKEND == "openai":
        return _openai(question, context)
    return _mock(question, context)


def _mock(question, context):
    # No model configured: return the most relevant retrieved text directly.
    # Keeps the service working in CI and on a small cloud container.
    snippet = context.strip()
    if len(snippet) > 900:
        snippet = snippet[:900].rsplit(" ", 1)[0] + " ..."
    return "Based on the retrieved evidence:\n\n" + snippet


def _ollama(question, context):
    import ollama
    r = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": _prompt(question, context)}],
        options={"temperature": 0.3},
    )
    return r["message"]["content"]


def _openai(question, context):
    from openai import OpenAI
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    r = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": _prompt(question, context)}],
        temperature=0.3,
    )
    return r.choices[0].message.content
