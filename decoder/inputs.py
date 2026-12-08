"""
Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Turns dataset rows into decoder input IDs:
 
    Criterion:\n <criterion> \n\nResponse:\n <completion> \n\nConversation:\n <conversation>
 
truncated to max_len. Mirrors encoder/inputs.py so the RQ4 encoder-vs-decoder
comparison differs in the model, not in the formatting:
  - same three variants ("full", "last_turn", "no_criterion")
  - same truncation rule: keep the criterion and completion whole, keep the
    LATEST conversation tokens, and only cut the completion's end if there is
    no room for any conversation at all
 
A decoder has no [CLS]/[SEP], so short text markers separate the three parts.
"""
 
from __future__ import annotations
 
import pandas as pd
 
from encoder.inputs import VARIANTS, last_user_turn   # one shared implementation
 
MAX_LEN = 1024   # GPT-2's context window (n_positions)
 
MARKERS = ("Criterion:\n", "\n\nResponse:\n", "\n\nConversation:\n")
 
 
def pack(
    crit: list[int],
    comp: list[int],
    conv: list[int],
    marks: tuple[list[int], list[int], list[int]],
    max_len: int = MAX_LEN,
) -> list[int]:
    """criterion + completion + conversation, truncated to max_len."""
    m_crit, m_comp, m_conv = marks
    head = (m_crit + crit if crit else []) + m_comp
 
    room = max_len - len(head) - len(comp) - len(m_conv)
 
    if room >= len(conv):
        return head + comp + m_conv + conv             # fits whole
    if room > 0:
        return head + comp + m_conv + conv[-room:]     # keep the latest turns
    return (head + comp[: max(0, max_len - len(head))])[:max_len]         # no room: drop conversation
 
 
def _tokenize_unique(col: pd.Series, tok) -> list[list[int]]:
    """Tokenize each distinct string once (criteria and completions repeat)."""
    unique = col.unique().tolist()
    ids = tok(unique, add_special_tokens=False)["input_ids"]
    lookup = dict(zip(unique, ids))
    return [lookup[s] for s in col]
 
 
def encode_frame(df: pd.DataFrame, tok, variant: str = "full",
                 max_len: int = MAX_LEN) -> list[list[int]]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
 
    marks = tuple(tok(m, add_special_tokens=False)["input_ids"] for m in MARKERS)
 
    conv_text = df.conversation
    if variant == "last_turn":
        conv_text = conv_text.map(last_user_turn)
 
    comp = _tokenize_unique(df.completion, tok)
    conv = _tokenize_unique(conv_text, tok)
    crit = ([[] for _ in range(len(df))] if variant == "no_criterion"
            else _tokenize_unique(df.criterion, tok))
 
    return [pack(c, m, v, marks, max_len) for c, m, v in zip(crit, comp, conv)]
 
 
if __name__ == "__main__":
    from transformers import AutoTokenizer
    from data.load import load_split
 
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**9          # silence the long-sequence warning
    train, _, _ = load_split("standard")
 
    for variant in VARIANTS:
        ids = encode_frame(train, tok, variant)
        lens = pd.Series(map(len, ids))
        print(f"{variant:<13} max {lens.max():>5}  at cap {100 * (lens == MAX_LEN).mean():5.2f}%")
        assert lens.max() <= MAX_LEN
 
    print("\n" + tok.decode(encode_frame(train.head(1), tok)[0])[:600])
 