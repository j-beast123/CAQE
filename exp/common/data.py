import re
from collections import defaultdict

import numpy as np
import pandas as pd


FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "is", "it", "its", "itself", "me", "my", "of", "on",
    "or", "our", "ours", "she", "so", "than", "that", "the", "their", "them",
    "there", "they", "this", "those", "to", "us", "was", "we", "were", "what",
    "when", "which", "who", "whom", "why", "will", "with", "you", "your",
    "yours",
}


def load_coinco(path: str) -> list[dict]:
    """Parses CoInCo txt file into entries."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" | ")
            if len(parts) != 3:
                continue

            target_pos, sentence, subs_str = parts
            target_word, pos = target_pos.rsplit(".", 1)

            # substitutes can be multi-word (e.g. "stock owner::1"), so match on ::count boundaries
            substitutes = {
                m.group(1): int(m.group(2))
                for m in re.finditer(r"(.+?)::(\d+)(?:\s|$)", subs_str)
            }

            entries.append({
                "target": target_word,
                "pos": pos,
                "sentence": sentence,
                "substitutes": substitutes,
            })
    return entries


def load_stories(path: str) -> list[tuple[int, int, str]]:
    """Parses all_stories.tok into (story_id, zone, word) tuples."""
    tokens = []
    with open(path) as f:
        for line_idx, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if line_idx == 0 and parts[:3] == ["word", "zone", "item"]:
                continue
            word, zone, story_id = parts[0], int(parts[1]), int(parts[2])
            tokens.append((story_id, zone, word))
    return tokens


def load_rts(path: str) -> list[tuple[str, int, int, float]]:
    """Parses processed_RTs.tsv into (worker_id, story_id, zone, rt) tuples."""
    rows = []
    with open(path) as f:
        header = f.readline().strip().split("\t")
        worker_idx = header.index("WorkerId")
        item_idx = header.index("item")
        zone_idx = header.index("zone")
        rt_idx = header.index("RT")
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) <= max(worker_idx, item_idx, zone_idx, rt_idx):
                continue
            try:
                worker_id = parts[worker_idx]
                story_id = int(parts[item_idx])
                zone = int(parts[zone_idx])
                rt = float(parts[rt_idx])
            except ValueError:
                continue
            rows.append((worker_id, story_id, zone, rt))
    return rows


def build_sentence_meta(tokens: list[tuple[int, int, str]]) -> list[dict]:
    """Groups Natural Stories tokens into sentence metadata."""
    sentences = []
    cur_words: list[str] = []
    cur_zones: list[tuple[int, int]] = []
    prev_story_id: int | None = None

    def flush():
        if cur_words:
            num_tokens = len(cur_words)
            punct_count = sum(_is_punctuation_token(word) for word in cur_words)
            func_count = sum(_is_function_word(word) for word in cur_words)
            sentences.append({
                "sentence_id": len(sentences),
                "story_id": cur_zones[0][0],
                "sentence": " ".join(cur_words),
                "num_tokens": num_tokens,
                "zones": list(cur_zones),
                "x_punct": punct_count / num_tokens,
                "x_func": func_count / num_tokens,
            })
            cur_words.clear()
            cur_zones.clear()

    for story_id, zone, word in tokens:
        if story_id != prev_story_id and cur_words:
            flush()
        prev_story_id = story_id

        cur_words.append(word)
        cur_zones.append((story_id, zone))

        if word.rstrip("\"'").endswith((".", "?", "!")):
            flush()

    flush()
    _add_story_boundary_flags(sentences)
    return sentences


def _add_story_boundary_flags(sentences: list[dict]) -> None:
    story_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, meta in enumerate(sentences):
        story_to_indices[meta["story_id"]].append(idx)

    for indices in story_to_indices.values():
        first_idx = indices[0]
        last_idx = indices[-1]
        for idx in indices:
            sentences[idx]["x_sos"] = 1.0 if idx == first_idx else 0.0
            sentences[idx]["x_eos"] = 1.0 if idx == last_idx else 0.0


def _normalize_word(word: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", word.lower())


def _is_function_word(word: str) -> bool:
    normalized = _normalize_word(word)
    return normalized in FUNCTION_WORDS if normalized else False


def _is_punctuation_token(word: str) -> bool:
    stripped = word.strip()
    if not stripped:
        return False
    return bool(re.search(r"[.!?,;:]", stripped))


def build_dataframe(
    sentence_meta: list[dict],
    rts_raw: list[tuple[str, int, int, float]],
    min_rt: float = 50.0,
    max_rt: float = 3000.0,
) -> pd.DataFrame:
    """Builds per-(subject, sentence) RT rows with sentence-level covariates."""
    zone_rt: dict[tuple[int, int], dict[str, float]] = defaultdict(dict)
    for worker_id, story_id, zone, rt in rts_raw:
        if rt < min_rt or rt > max_rt:
            continue
        zone_rt[(story_id, zone)][worker_id] = rt

    rows = []
    for meta in sentence_meta:
        zones = meta["zones"]
        if not zones:
            continue

        worker_sets = [set(zone_rt.get(z, {}).keys()) for z in zones]
        complete_workers = set.intersection(*worker_sets)

        for worker_id in complete_workers:
            total_rt = sum(zone_rt[z][worker_id] for z in zones)
            rows.append({
                "subject": worker_id,
                "sentence_id": meta["sentence_id"],
                "story_id": meta["story_id"],
                "rt": total_rt,
                "num_tokens": meta["num_tokens"],
                "x_punct": meta["x_punct"],
                "x_func": meta["x_func"],
                "x_sos": meta["x_sos"],
                "x_eos": meta["x_eos"],
            })

    return pd.DataFrame(rows)


def filter_rt_outliers(df: pd.DataFrame, min_rt: float = 50.0, max_rt: float = 3000.0) -> pd.DataFrame:
    """Applies a conservative post-aggregation sanity check on per-word RT."""
    min_total = df["num_tokens"] * min_rt
    max_total = df["num_tokens"] * max_rt
    keep = (df["rt"] >= min_total) & (df["rt"] <= max_total)
    return df.loc[keep].reset_index(drop=True)


def add_rt_response_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Adds per-word RT and its log transform used as the dependent variable."""
    result = df.copy()
    result["rt_per_word"] = result["rt"] / result["num_tokens"]
    result["log_rt_per_word"] = np.log(result["rt_per_word"])
    return result
