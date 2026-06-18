import re


def find_token_pos(tokenizer, sentence: str, word: str) -> int | None:
    """Returns the first token index of word in the tokenized sentence.

    Uses word boundary matching to avoid substring false matches
    (e.g., "happy" matching inside "happiness").
    Tokenization is full-string to stay consistent with scorer batching.
    """
    lower = sentence.lower()
    pattern = r"(?<!\w)" + re.escape(word.lower()) + r"(?!\w)"
    match = re.search(pattern, lower)
    if match is None:
        return None
    char_start = match.start()

    encoded = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=True)
    for i, (start, end) in enumerate(encoded["offset_mapping"]):
        if start <= char_start < end:
            return i
    return None

