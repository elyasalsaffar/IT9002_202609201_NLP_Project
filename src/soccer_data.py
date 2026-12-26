"""
Data loading, cleaning and windowing for the SoccerNet-Echoes event-classification task.

Shared by the Task 1, Task 2 and LLM notebooks so every model sees the same text and split.

Sources
-------
* Commentary : SoccerNet-Echoes (Whisper v2 ASR), https://github.com/SoccerNet/sn-echoes
* Event labels: SoccerNet-v2 action-spotting annotations (Labels-v2.json),
                https://www.soccer-net.org/data  (downloaded with the `SoccerNet` pip package)
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter

import pandas as pd

# --------------------------------------------------------------------------------------
# Label scheme
# --------------------------------------------------------------------------------------
# SoccerNet label  ->  project class.  None = excluded (see notebook for the evidence).
LABEL_MAP = {
    "Goal": "Goal",
    "Shots on target": "Shot",
    "Shots off target": "Shot",
    "Foul": "Foul",
    "Yellow card": "Card",
    "Red card": "Card",
    "Yellow->red card": "Card",
    "Corner": "Corner",
    "Substitution": "Substitution",
    "Offside": "Offside",
    "Direct free-kick": "Free-kick",
    # routine restarts that commentators rarely verbalise -> excluded
    "Ball out of play": None,
    "Throw-in": None,
    "Clearance": None,
    "Indirect free-kick": None,
    "Kick-off": None,
    # too rare in the English subset (48 events) -> excluded
    "Penalty": None,
}
CLASSES = ["Goal", "Shot", "Foul", "Card", "Corner", "Substitution", "Offside", "Free-kick"]

# --------------------------------------------------------------------------------------
# Game discovery
# --------------------------------------------------------------------------------------
def list_games(root: str) -> list[str]:
    """Relative game paths 'league/season/game' found under a Whisper version folder."""
    return sorted(os.path.relpath(p, root) for p in glob.glob(f"{root}/*/*/*") if os.path.isdir(p))


def english_labelled_games(echoes_dir: str, labels_dir: str, version: str = "whisper_v2") -> list[str]:
    """Games whose original commentary is English (= no `_en` translation exists) and that have labels."""
    asr = set(list_games(f"{echoes_dir}/{version}"))
    translated = set(list_games(f"{echoes_dir}/{version}_en"))
    labelled = {os.path.relpath(os.path.dirname(p), labels_dir)
                for p in glob.glob(f"{labels_dir}/*/*/*/Labels-v2.json")}
    return sorted((asr - translated) & labelled)


def translated_labelled_games(echoes_dir: str, labels_dir: str, version: str = "whisper_v2") -> list[str]:
    translated = set(list_games(f"{echoes_dir}/{version}_en"))
    labelled = {os.path.relpath(os.path.dirname(p), labels_dir)
                for p in glob.glob(f"{labels_dir}/*/*/*/Labels-v2.json")}
    return sorted(translated & labelled)


def load_segments(echoes_dir: str, version: str, game: str, half: int) -> list[tuple[float, float, str]]:
    p = f"{echoes_dir}/{version}/{game}/{half}_asr.json"
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        segs = json.load(f)["segments"]
    return [(float(s), float(e), str(t)) for s, e, t in segs.values()]


def load_events(labels_dir: str, game: str) -> list[dict]:
    with open(f"{labels_dir}/{game}/Labels-v2.json", encoding="utf-8") as f:
        ann = json.load(f)["annotations"]
    return [{"half": int(a["gameTime"][0]), "time": int(a["position"]) / 1000.0,
             "soccernet_label": a["label"], "team": a.get("team", ""),
             "visibility": a.get("visibility", "")} for a in ann]


# --------------------------------------------------------------------------------------
# ASR cleaning (segment level)
# --------------------------------------------------------------------------------------
MIN_SEGMENTS_PER_HALF = 100   # fewer => no commentary on this broadcast half
MAX_REPEATS_PER_HALF = 3      # identical segment text seen >= this many times in one half => hallucination
_NON_LATIN = re.compile(r"[^\x00-\x7FÀ-ɏ‘-”…]")


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def collapse_loops(text: str, max_rep: int = 2) -> str:
    """Collapse n-gram repetition loops ('go on, go on, go on, ...') to at most `max_rep` copies."""
    words = text.split()
    changed = True
    while changed:
        changed = False
        for n in range(1, 9):
            i = 0
            out = []
            while i < len(words):
                gram = words[i:i + n]
                j = i + n
                reps = 1
                while words[j:j + n] == gram and len(gram) == n:
                    reps += 1
                    j += n
                if reps > max_rep:
                    out.extend(gram * max_rep)
                    i = j
                    changed = True
                else:
                    out.append(words[i])
                    i += 1
            words = out
    return " ".join(words)


def clean_half(segs: list[tuple[float, float, str]], stats: Counter | None = None
               ) -> list[tuple[float, float, str]]:
    """Remove Whisper artefacts from one half. Returns [] if the half has no usable commentary."""
    stats = stats if stats is not None else Counter()
    stats["segments_in"] += len(segs)
    if len(segs) < MIN_SEGMENTS_PER_HALF:
        stats["dropped_no_commentary"] += len(segs)
        return []
    freq = Counter(_norm(t) for _, _, t in segs)
    out, prev = [], None
    for s, e, t in segs:
        n = _norm(t)
        if not n:
            stats["dropped_empty"] += 1
            continue
        if n == prev:
            stats["dropped_consecutive_duplicate"] += 1
            continue
        prev = n
        if freq[n] >= MAX_REPEATS_PER_HALF:
            stats["dropped_repeated_hallucination"] += 1
            continue
        if len(_NON_LATIN.findall(t)) > 0.3 * max(len(t), 1):
            stats["dropped_non_latin"] += 1
            continue
        t2 = collapse_loops(t.strip())
        if t2 != t.strip():
            stats["collapsed_loops"] += 1
        out.append((s, e, t2))
    # a half that is still mostly junk after filtering is dropped entirely
    if len(out) < MIN_SEGMENTS_PER_HALF:
        stats["dropped_half_after_cleaning"] += len(out)
        return []
    stats["segments_out"] += len(out)
    return out


# --------------------------------------------------------------------------------------
# Event-centred windows
# --------------------------------------------------------------------------------------
def window_text(segs, t: float, before: float, after: float) -> str:
    """Concatenate segments that overlap [t-before, t+after]."""
    lo, hi = t - before, t + after
    return " ".join(x for s, e, x in segs if e >= lo and s <= hi).strip()


def build_samples(games, echoes_dir, labels_dir, version="whisper_v2", before=10.0, after=15.0,
                  clean=True, label_map=LABEL_MAP, stats: Counter | None = None) -> pd.DataFrame:
    """One row per kept SoccerNet event: the commentary in a window around it + its class."""
    stats = stats if stats is not None else Counter()
    rows = []
    for g in games:
        events = load_events(labels_dir, g)
        for half in (1, 2):
            raw = load_segments(echoes_dir, version, g, half)
            segs = clean_half(raw, stats) if clean else (raw if len(raw) >= MIN_SEGMENTS_PER_HALF else [])
            if not segs:
                continue
            for ev in events:
                if ev["half"] != half:
                    continue
                cls = label_map.get(ev["soccernet_label"])
                if cls is None:
                    continue
                text = window_text(segs, ev["time"], before, after)
                if not text:
                    stats["events_empty_window"] += 1
                    continue
                rows.append({"game": g, "league": g.split("/")[0], "half": half,
                             "time": ev["time"], "soccernet_label": ev["soccernet_label"],
                             "label": cls, "team": ev["team"], "visibility": ev["visibility"],
                             "text": text})
    return pd.DataFrame(rows)


def official_split(games: list[str]) -> dict[str, str]:
    """Map each game to SoccerNet's official train/valid/test split (match-level, no leakage)."""
    from SoccerNet.utils import getListGames
    lookup = {}
    for s, name in [("train", "train"), ("valid", "val"), ("test", "test")]:
        for g in getListGames(s):
            lookup[g] = name
    return {g: lookup.get(g, "unknown") for g in games}
