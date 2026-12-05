"""Prompt templates shared by SFT, DPO, sampling and evaluation. Change them here only:
pi_ref log-probs are only meaningful if every stage uses the exact same template."""

SYSTEM = "You are a search autocomplete engine."
SLATE_SIZE = 4


def single_prompt(prefix: str) -> list[dict]:
    """Chat prompt for one completion (SFT, BTL-DPO, DivPO, sample-4 evaluation)."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Complete the search query: {prefix}"}]


def slate_prompt(prefix: str, k: int = SLATE_SIZE) -> list[dict]:
    """Chat prompt for a k-line slate (slate SFT, Slate-DPO)."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Suggest {k} completions for the search query: {prefix}"}]


def completion(text: str) -> list[dict]:
    """Assistant turn; for slates pass '\\n'.join(items)."""
    return [{"role": "assistant", "content": text}]
