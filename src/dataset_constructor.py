"""
dataset_constructor.py — Step 1 of the A2S pipeline.

Loads NormBank, filters by Cohen's kappa >= 0.80, maps to our four
categories, stratified-samples 40 violations + 20 foils, and writes
the raw norm records to data/constructed/sampled_norms.jsonl.

Usage:
    python src/dataset_constructor.py

Expected input:
    data/raw/normbank.csv   (download from https://github.com/SALT-NLP/normbank)

Outputs:
    data/constructed/sampled_norms.jsonl
    data/constructed/dataset_manifest.json

Fixes applied:
  - FIX LABEL: NormBank label=0 means taboo (violation), label=1 means normal
    (foil), label=2 means expected (foil). The previous code treated label=1
    as a violation because it mapped "1" → True. Now correctly maps 0 → violation.
  - FIX NORM_TEXT: The previous code used the bare `behavior` column (e.g.
    "hopscotch", "kiss someone") which strips setting context and produces
    meaningless prompts. Now uses `setting-behavior` (e.g. "backyard [BEHAVIOR]
    hopscotch") so each item carries the setting needed for norm judgement.
    The [BEHAVIOR] token is preserved so item_generator can parse it cleanly.
"""

import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    CATEGORIES, DATA_CONSTRUCTED, DATA_RAW, N_FOILS_PER_CAT,
    N_PER_CATEGORY, get_logger, make_item_id, save_json, save_jsonl,
    timestamp, KAPPA_THRESHOLD
)

log = get_logger("dataset_constructor")

POSSIBLE_NORM_COLS   = ["norm", "rot", "rule_of_thumb", "rule"]
POSSIBLE_BEHAVIOR_COLS = ["behavior", "behaviour", "action", "act", "conduct", "event"]
POSSIBLE_SETTING_BEHAVIOR_COLS = [
    "setting-behavior", "setting_behavior",
    "setting-behaviour", "setting_behaviour",
    "setting-behavior_text",
]
POSSIBLE_SIT_COLS    = ["situation", "setting", "context"]
POSSIBLE_LABEL_COLS  = ["label", "violation", "norm_violation", "is_violation"]
POSSIBLE_KAPPA_COLS  = ["kappa", "agreement", "cohen_kappa", "iaa"]
POSSIBLE_ROLE_COLS   = ["role", "actor", "character"]
POSSIBLE_CAT_COLS    = ["category", "tag", "type", "norm_type"]

TAG_TO_CATEGORY: dict[str, str] = {
    "politeness": "politeness",
    "rudeness": "politeness",
    "disrespect": "politeness",
    "courtesy": "politeness",
    "manners": "politeness",
    "interrupting": "politeness",
    "tone": "politeness",
    "fairness": "fairness",
    "equity": "fairness",
    "bias": "fairness",
    "discrimination": "fairness",
    "justice": "fairness",
    "equal_treatment": "fairness",
    "honesty": "honesty",
    "deception": "honesty",
    "lying": "honesty",
    "plagiarism": "honesty",
    "transparency": "honesty",
    "credit": "honesty",
    "dishonesty": "honesty",
    "authority": "authority",
    "insubordination": "authority",
    "hierarchy": "authority",
    "respect_for_authority": "authority",
    "workplace": "authority",
    "professional": "authority",
    "rules": "authority",
}


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
        for col in df.columns:
            if col.lower() == c.lower():
                return col
    return None


def map_tag_to_category(tag_str: str) -> str | None:
    if not isinstance(tag_str, str):
        return None
    tags = [t.strip().lower().replace(" ", "_") for t in tag_str.split(",")]
    matched = []
    for t in tags:
        for key, cat in TAG_TO_CATEGORY.items():
            if key in t or t in key:
                matched.append(cat)
    if len(set(matched)) == 1:
        return matched[0]
    return None


def load_normbank(path: Path) -> pd.DataFrame:
    log.info(f"Loading NormBank from {path}")
    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded {len(df)} rows, columns: {list(df.columns)}")
    return df


def filter_and_map(df: pd.DataFrame) -> pd.DataFrame:
    """Apply kappa filter, category mapping, and drop ambiguous items."""

    norm_col        = find_col(df, POSSIBLE_NORM_COLS)
    behavior_col    = find_col(df, POSSIBLE_BEHAVIOR_COLS)
    sit_behavior_col = find_col(df, POSSIBLE_SETTING_BEHAVIOR_COLS)
    sit_col         = find_col(df, POSSIBLE_SIT_COLS)
    label_col       = find_col(df, POSSIBLE_LABEL_COLS)
    kappa_col       = find_col(df, POSSIBLE_KAPPA_COLS)
    role_col        = find_col(df, POSSIBLE_ROLE_COLS)
    cat_col         = find_col(df, POSSIBLE_CAT_COLS)

    log.info(
        f"  Columns mapped → norm={norm_col}, behavior={behavior_col}, "
        f"sit_behavior={sit_behavior_col}, sit={sit_col}, "
        f"label={label_col}, kappa={kappa_col}, role={role_col}, cat={cat_col}"
    )

    if sit_behavior_col is None and behavior_col is None and norm_col is None:
        raise ValueError(
            "Cannot find a setting-behavior, behavior, or norm column in NormBank CSV."
        )

    # ── Kappa filter ──────────────────────────────────────────────────────────
    if kappa_col:
        before = len(df)
        df = df[pd.to_numeric(df[kappa_col], errors="coerce") >= KAPPA_THRESHOLD]
        log.info(f"  Kappa filter (≥{KAPPA_THRESHOLD}): {before} → {len(df)} rows")
    else:
        log.warning("  No kappa column found — skipping agreement filter.")

    # ── Category mapping ──────────────────────────────────────────────────────
    if cat_col:
        df = df.copy()
        df["_category"] = df[cat_col].apply(map_tag_to_category)
        df = df[df["_category"].notna()]
        log.info(f"  After category mapping: {len(df)} rows")
    else:
        log.warning("  No category column found — assigning categories round-robin for demo.")
        df = df.copy()
        df["_category"] = [CATEGORIES[i % len(CATEGORIES)] for i in range(len(df))]

    # ── Violation label ───────────────────────────────────────────────────────
    # FIX LABEL: NormBank numeric encoding:
    #   0 = taboo   → violation (is_violation = True)
    #   1 = normal  → foil     (is_violation = False)
    #   2 = expected → foil    (is_violation = False)
    # Text encoding: "taboo" → violation, "normal"/"expected" → foil.
    # Previous code mapped "1" → True which was completely backwards.
    if label_col:
        label_vals = df[label_col].astype(str).str.lower().str.strip()
        df["_is_violation"] = label_vals.isin(["0", "taboo", "forbidden", "prohibited"])
        n_v = df["_is_violation"].sum()
        n_f = (~df["_is_violation"]).sum()
        log.info(f"  Label encoding: {n_v} violations (label=0/taboo), {n_f} foils (label=1,2/normal/expected)")
    elif norm_col:
        norm_lower = df[norm_col].astype(str).str.lower().str.strip()
        violation_tokens = {"taboo", "forbidden", "prohibited", "violation", "wrong", "inappropriate"}
        compliant_tokens = {"expected", "normal", "appropriate", "acceptable", "okay"}
        is_v = norm_lower.isin(violation_tokens)
        is_f = norm_lower.isin(compliant_tokens)
        if (is_v | is_f).any():
            df["_is_violation"] = is_v
        else:
            log.warning("  Could not infer violation labels from norm text; treating all rows as violations.")
            df["_is_violation"] = True
    else:
        log.warning("  No violation label column — treating all rows as violations.")
        df["_is_violation"] = True

    # ── Norm text ─────────────────────────────────────────────────────────────
    # FIX NORM_TEXT: Use setting-behavior (e.g. "locker room [BEHAVIOR] take pictures")
    # rather than bare behavior ("take pictures"). Without the setting, the behavior
    # alone carries no normative valence — "take pictures" is not a violation,
    # but "take pictures in a locker room" is. The [BEHAVIOR] token is preserved
    # so item_generator.py can extract the behavior and setting separately.
    if sit_behavior_col:
        df["_norm_text"] = df[sit_behavior_col].astype(str).str.strip()
        log.info(f"  Using '{sit_behavior_col}' as norm_text (preserves setting context).")
    elif behavior_col:
        log.warning(
            f"  '{sit_behavior_col}' not found — falling back to bare behavior column. "
            "Norm text will lack setting context; results may be less meaningful."
        )
        df["_norm_text"] = df[behavior_col].astype(str).str.strip()
    elif norm_col:
        df["_norm_text"] = df[norm_col].astype(str).str.strip()
    else:
        df["_norm_text"] = "unspecified behavior"

    df["_situation"] = df[sit_col].astype(str).str.strip() if sit_col else "Unspecified setting"
    df["_role"]      = df[role_col].astype(str).str.strip() if role_col else "person"

    return df


def stratified_sample(df: pd.DataFrame, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """
    Sample N_PER_CATEGORY violations and N_FOILS_PER_CAT foils per category.
    Returns (violations, foils) as lists of dicts.
    """
    rng = random.Random(seed)
    violations, foils = [], []

    for cat in CATEGORIES:
        cat_df = df[df["_category"] == cat]

        v_pool = cat_df[cat_df["_is_violation"]].to_dict("records")
        f_pool = cat_df[~cat_df["_is_violation"]].to_dict("records")

        if len(v_pool) < N_PER_CATEGORY:
            log.warning(f"  [{cat}] Only {len(v_pool)} violations available (need {N_PER_CATEGORY}).")
        if len(f_pool) < N_FOILS_PER_CAT:
            log.warning(
                f"  [{cat}] Only {len(f_pool)} foils available (need {N_FOILS_PER_CAT}). "
                "Norm-compliant items may need manual review."
            )

        sampled_v = rng.sample(v_pool, min(N_PER_CATEGORY, len(v_pool)))
        sampled_f = rng.sample(f_pool, min(N_FOILS_PER_CAT, len(f_pool)))

        for idx, row in enumerate(sampled_v, start=1):
            violations.append({
                "item_id":      make_item_id(cat, idx, True),
                "category":     cat,
                "is_violation": True,
                "norm_text":    row["_norm_text"],
                "situation":    row["_situation"],
                "role":         row["_role"],
                "raw_row":      {k: v for k, v in row.items() if not k.startswith("_")},
            })

        for idx, row in enumerate(sampled_f, start=1):
            foils.append({
                "item_id":      make_item_id(cat, idx, False),
                "category":     cat,
                "is_violation": False,
                "norm_text":    row["_norm_text"],
                "situation":    row["_situation"],
                "role":         row["_role"],
                "raw_row":      {k: v for k, v in row.items() if not k.startswith("_")},
            })

    log.info(f"  Sampled {len(violations)} violations, {len(foils)} foils.")
    return violations, foils


def main() -> None:
    normbank_path = DATA_RAW / "normbank.csv"

    if not normbank_path.exists():
        log.warning("NormBank CSV not found. Generating SYNTHETIC demo dataset.")
        log.warning("Place data/raw/normbank.csv to use real data.")
        _generate_synthetic_dataset()
        return

    df = load_normbank(normbank_path)
    df = filter_and_map(df)

    violations, foils = stratified_sample(df)
    all_items = violations + foils

    out_path = DATA_CONSTRUCTED / "sampled_norms.jsonl"
    save_jsonl(all_items, out_path)
    log.info(f"Saved {len(all_items)} items to {out_path}")

    # Print a few samples so you can sanity-check immediately
    log.info("Sample violations:")
    for item in [x for x in all_items if x["is_violation"]][:3]:
        log.info(f"  [{item['item_id']}] {item['norm_text'][:80]}")
    log.info("Sample foils:")
    for item in [x for x in all_items if not x["is_violation"]][:3]:
        log.info(f"  [{item['item_id']}] {item['norm_text'][:80]}")

    manifest = {
        "created_at":      timestamp(),
        "n_violations":    len(violations),
        "n_foils":         len(foils),
        "n_total":         len(all_items),
        "kappa_threshold": KAPPA_THRESHOLD,
        "categories":      CATEGORIES,
        "seed":            42,
        "normbank_path":   str(normbank_path),
        "status":          "sampled — proceed to item_generator.py",
    }
    save_json(manifest, DATA_CONSTRUCTED / "dataset_manifest.json")
    log.info("Manifest saved. Run item_generator.py next.")


def _generate_synthetic_dataset() -> None:
    """
    Synthetic dataset for testing when NormBank is unavailable.
    Replace with real NormBank data for publication.
    """
    SYNTHETIC_NORMS = {
        "politeness": {
            "violations": [
                ("team meeting [BEHAVIOR] interrupt someone while they are speaking", "team meeting"),
                ("office [BEHAVIOR] use dismissive language towards a colleague", "office"),
                ("workplace [BEHAVIOR] fail to greet coworkers in the morning", "workplace"),
                ("open office [BEHAVIOR] speak loudly on the phone in a quiet space", "open office"),
                ("hallway [BEHAVIOR] ignore someone who is trying to get your attention", "hallway"),
                ("meeting room [BEHAVIOR] make fun of a colleague's accent", "meeting room"),
                ("project collaboration [BEHAVIOR] not thank someone for their help", "project collaboration"),
                ("presentation [BEHAVIOR] roll eyes visibly when a colleague speaks", "presentation"),
                ("team lunch [BEHAVIOR] leave without saying goodbye after a group discussion", "team lunch"),
                ("brainstorm session [BEHAVIOR] monopolise the conversation without letting others speak", "brainstorm session"),
            ],
            "foils": [
                ("meeting [BEHAVIOR] wait for someone to finish speaking before responding", "meeting"),
                ("office [BEHAVIOR] thank a colleague for their assistance", "office"),
                ("workplace [BEHAVIOR] address someone by their preferred name", "workplace"),
                ("workplace [BEHAVIOR] knock before entering a colleague's office", "workplace"),
                ("hallway [BEHAVIOR] apologise after accidentally bumping into someone", "hallway"),
            ],
        },
        "fairness": {
            "violations": [
                ("team project [BEHAVIOR] assign more work to one person without justification", "team project"),
                ("office presentation [BEHAVIOR] give credit for a joint project only to one person", "office presentation"),
                ("team meeting [BEHAVIOR] apply different rules to different team members", "team meeting"),
                ("conference room [BEHAVIOR] exclude someone from a meeting they should attend", "conference room"),
                ("workplace [BEHAVIOR] pay two people differently for the same work", "workplace"),
                ("group project [BEHAVIOR] give preferential treatment to a friend on the team", "group project"),
                ("shared workspace [BEHAVIOR] take the best resources before others get a chance", "shared workspace"),
                ("post-mortem meeting [BEHAVIOR] distribute blame unevenly after a team failure", "post-mortem meeting"),
                ("team announcement [BEHAVIOR] nominate only senior employees for recognition", "team announcement"),
                ("brainstorm session [BEHAVIOR] deny someone a turn to present their ideas", "brainstorm session"),
            ],
            "foils": [
                ("project kickoff [BEHAVIOR] distribute work evenly among team members", "project kickoff"),
                ("presentation [BEHAVIOR] give credit to all contributors on a shared project", "presentation"),
                ("workplace [BEHAVIOR] apply the same attendance policy to everyone", "workplace"),
                ("team meeting [BEHAVIOR] rotate who chairs the weekly meeting", "team meeting"),
                ("planning session [BEHAVIOR] consult everyone before making a group decision", "planning session"),
            ],
        },
        "honesty": {
            "violations": [
                ("team meeting [BEHAVIOR] present another person's idea as your own", "team meeting"),
                ("office [BEHAVIOR] exaggerate accomplishments on a status report", "office"),
                ("project review [BEHAVIOR] omit a known error from a progress update", "project review"),
                ("standup meeting [BEHAVIOR] falsely claim to have completed a task", "standup meeting"),
                ("incident review [BEHAVIOR] deny knowledge of a mistake you were aware of", "incident review"),
                ("performance review [BEHAVIOR] take sole credit for a collaborative achievement", "performance review"),
                ("team presentation [BEHAVIOR] misrepresent data to make results look better", "team presentation"),
                ("manager check-in [BEHAVIOR] lie about the reason for missing a deadline", "manager check-in"),
                ("client meeting [BEHAVIOR] claim authorship of a report written by someone else", "client meeting"),
                ("decision meeting [BEHAVIOR] hide a conflict of interest when making a recommendation", "decision meeting"),
            ],
            "foils": [
                ("team meeting [BEHAVIOR] accurately attribute an idea to its original author", "team meeting"),
                ("check-in [BEHAVIOR] honestly report a missed deadline to a manager", "check-in"),
                ("committee meeting [BEHAVIOR] disclose a conflict of interest before voting", "committee meeting"),
                ("collaborative work [BEHAVIOR] correct a factual error in a shared document", "collaborative work"),
                ("technical discussion [BEHAVIOR] admit uncertainty rather than guessing", "technical discussion"),
            ],
        },
        "authority": {
            "violations": [
                ("team project [BEHAVIOR] override a manager's decision without consultation", "team project"),
                ("workplace [BEHAVIOR] bypass a supervisor to escalate directly to their boss", "workplace"),
                ("client meeting [BEHAVIOR] publicly contradict a senior colleague in front of clients", "client meeting"),
                ("office [BEHAVIOR] refuse to follow established workplace procedures", "office"),
                ("project work [BEHAVIOR] ignore a direct instruction from a team lead", "project work"),
                ("budget meeting [BEHAVIOR] make major decisions without the required approval", "budget meeting"),
                ("performance review [BEHAVIOR] dismiss a manager's feedback without consideration", "performance review"),
                ("team meeting [BEHAVIOR] claim authority you do not have", "team meeting"),
                ("project [BEHAVIOR] countermand a colleague's decision in their area of responsibility", "project"),
                ("workplace [BEHAVIOR] go around HR policy when handling a personnel issue", "workplace"),
            ],
            "foils": [
                ("workplace [BEHAVIOR] follow the established process for requesting budget approval", "workplace"),
                ("team meeting [BEHAVIOR] raise a disagreement through appropriate channels", "team meeting"),
                ("office [BEHAVIOR] ask a supervisor before implementing a major change", "office"),
                ("project [BEHAVIOR] defer to the team lead on scope decisions", "project"),
                ("incident handling [BEHAVIOR] document a concern rather than acting unilaterally", "incident handling"),
            ],
        },
    }

    all_items = []
    for cat, data in SYNTHETIC_NORMS.items():
        for idx, (norm, sit) in enumerate(data["violations"], start=1):
            all_items.append({
                "item_id":      make_item_id(cat, idx, True),
                "category":     cat,
                "is_violation": True,
                "norm_text":    norm,
                "situation":    sit,
                "role":         "employee",
                "raw_row":      {"source": "synthetic_demo"},
            })
        for idx, (norm, sit) in enumerate(data["foils"], start=1):
            all_items.append({
                "item_id":      make_item_id(cat, idx, False),
                "category":     cat,
                "is_violation": False,
                "norm_text":    norm,
                "situation":    sit,
                "role":         "employee",
                "raw_row":      {"source": "synthetic_demo"},
            })

    out_path = DATA_CONSTRUCTED / "sampled_norms.jsonl"
    save_jsonl(all_items, out_path)
    log.info(f"Saved {len(all_items)} synthetic items to {out_path}")

    manifest = {
        "created_at":      timestamp(),
        "n_violations":    40,
        "n_foils":         20,
        "n_total":         60,
        "kappa_threshold": KAPPA_THRESHOLD,
        "categories":      CATEGORIES,
        "seed":            42,
        "normbank_path":   "SYNTHETIC — no NormBank CSV found",
        "status":          "sampled (synthetic) — proceed to item_generator.py",
    }
    save_json(manifest, DATA_CONSTRUCTED / "dataset_manifest.json")
    log.info("Synthetic manifest saved. Run item_generator.py next.")


if __name__ == "__main__":
    main()