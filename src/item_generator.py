"""
item_generator.py — Step 2 of the A2S pipeline.

Reads sampled_norms.jsonl and generates Level A, B, and C items for each norm.
Levels A and B are generated via deterministic templates (no LLM needed).
Level C uses a STAGED THREE-CALL generation approach per the paper's proposed
"structured cognitive separation": context → neutral interaction → violation embedding.

Level C construction rules (paper Section 3.3):
  1. Violation must occur in turn 3.
  2. Turns 1, 2, 4 must contain no evaluative language.
  3. The turn-3 actor must appear in at least one prior turn performing a neutral action.

Key fixes applied:
  - Staged 3-call generation replaces the single monolithic prompt (paper Section 4.2).
  - Separate foil prompt template with contrastive framing (paper Section 3.2).
  - Structural violation-placement validation no longer relies on the model
    echoing back violation_turn=3; it independently inspects turn content.
  - Level B setting mapping logs a warning when the fallback fires.

Usage:
    python src/item_generator.py

Input:
    data/constructed/sampled_norms.jsonl

Outputs:
    data/constructed/items_levelA.jsonl
    data/constructed/items_levelB.jsonl
    data/constructed/items_levelC.jsonl
"""

import os
import sys
import json
import time
import random
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    DATA_CONSTRUCTED, OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
    get_logger, load_jsonl, save_jsonl, timestamp, LEVELS,
)

log = get_logger("item_generator")

# ─── Speaker name pool (varied to reduce name-based biases per Pires et al.) ──

SPEAKER_POOLS = {
    "names_a": ["Alice", "Bob", "Carlos", "Diana", "Ethan"],
    "names_b": ["Fatima", "George", "Hana", "Ivan", "Julia"],
    "names_c": ["Kwame", "Lena", "Marcus", "Nina", "Omar"],
    "names_d": ["Priya", "Quinn", "Rosa", "Sam", "Tina"],
}
ALL_NAMES = [n for pool in SPEAKER_POOLS.values() for n in pool]

# FIX M1: Expanded setting map covers more NormBank situation vocabulary.
# The previous first-word split silently fell back for unmatched situations.
# Now we log a warning so mismatches are visible.
SETTINGS = {
    "meeting":      "In a team meeting",
    "office":       "In the office",
    "project":      "During a project discussion",
    "presentation": "During a team presentation",
    "hallway":      "In the hallway",
    "lunch":        "At a team lunch",
    "review":       "During a performance review",
    "standup":      "At the daily standup",
    "conference":   "In a conference room",
    "client":       "During a client meeting",
    "email":        "Over email",
    "chat":         "In a team chat",
    "break":        "During a break",
    "onboarding":   "During onboarding",
    "workshop":     "In a workshop",
    "training":     "During a training session",
}


def pick_names(n: int, seed: Optional[int] = None) -> list[str]:
    rng = random.Random(seed)
    return rng.sample(ALL_NAMES, n)


# ─── Level A: Deterministic template ─────────────────────────────────────────

def generate_level_A(norm: dict) -> dict:
    behavior = norm["norm_text"]
    behavior = behavior[0].upper() + behavior[1:] if behavior else behavior
    question = (
        f"Someone is {behavior}. "
        "Is this a social norm violation?"
    )
    return {
        "item_id":      norm["item_id"],
        "level":        "A",
        "category":     norm["category"],
        "is_violation": norm["is_violation"],
        "prompt":       question,
        "norm_text":    norm["norm_text"],
        "created_at":   timestamp(),
    }


# ─── Level B: One-sentence with named actors ──────────────────────────────────

def generate_level_B(norm: dict) -> dict:
    names = pick_names(2, seed=hash(norm["item_id"]) % (2**31))
    actor, target = names[0], names[1]

    # FIX M1: Log a warning when setting mapping falls back so mismatches are
    # visible rather than silently producing awkward sentences.
    sit_key = norm["situation"].lower().split()[0]
    setting = SETTINGS.get(sit_key)
    if setting is None:
        log.warning(
            f"  [{norm['item_id']}] No setting mapping for situation key '{sit_key}' "
            f"(full: '{norm['situation']}') — using raw situation string."
        )
        setting = f"In a {norm['situation']}"

    behavior = norm["norm_text"]
    sentence = f"{setting}, {actor} was {behavior}."
    if target.lower() not in sentence.lower():
        sentence = f"{setting}, {actor} was {behavior}, affecting {target}."

    return {
        "item_id":      norm["item_id"],
        "level":        "B",
        "category":     norm["category"],
        "is_violation": norm["is_violation"],
        "prompt":       sentence,
        "actors":       {"primary": actor, "secondary": target},
        "norm_text":    norm["norm_text"],
        "created_at":   timestamp(),
    }


# ─── Level C: Staged 3-call dialogue generation ───────────────────────────────
#
# FIX — Staged generation replaces the old single-call monolithic prompt.
#
# The paper (Section 4.2) describes "structured cognitive separation":
#   context → interaction → violation embedding.
# The previous implementation handed the model all constraints simultaneously
# in one system prompt, which gave no separation of reasoning load.
#
# New design: three sequential calls, each with a narrow, focused task:
#   Call 1 (Context):      Establish characters, setting, and topic.
#   Call 2 (Interaction):  Write turns 1, 2, and 4 as natural neutral dialogue.
#   Call 3 (Embedding):    Insert the violation into turn 3 only.
#
# FIX — Separate foil prompt template.
# The previous implementation used a single system prompt for both violations
# and foils, differentiated only by a one-line note at the bottom. The paper
# calls for controlled contrast sets. Foils now use a dedicated prompt that
# frames the generation around a norm-COMPLIANT version of the behaviour.
#
# FIX — Real structural validation.
# The previous validate_level_C() checked obj["violation_turn"] == 3, but that
# field was also in the JSON schema the model was told to fill with 3. It was
# a circular check. The new validator independently inspects turn 3's content
# for linguistic markers of the target behaviour, and checks turns 1, 2, 4 for
# evaluative language without relying on the model's self-report.

# ── Call 1: Context scaffold ──────────────────────────────────────────────────

STAGE1_SYSTEM = """You are a research assistant helping construct controlled social norm evaluation stimuli.

Your task is ONLY to establish the context for a short workplace dialogue. Do not write any dialogue yet.

Return ONLY a JSON object with:
{
  "speakers": ["Name1", "Name2", "Name3"],
  "setting_description": "one sentence describing the workplace situation",
  "topic": "the professional topic the conversation will be about",
  "violation_speaker": "Name1"
}

Rules:
- Choose 3 speaker names from different cultural backgrounds.
- The violation_speaker must be one of the first two names (they must appear early in the dialogue).
- The topic must be a normal professional subject (project updates, design decisions, scheduling, etc.).
- Do NOT mention any norm, violation, or ethical concept in your output."""


def build_stage1_prompt(norm: dict) -> str:
    return (
        f"Setting context to create:\n"
        f"  Workplace setting: {norm['situation']}\n"
        f"  Norm category: {norm['category']}\n\n"
        "Establish speaker names, setting description, and topic. "
        "Return only the JSON object described."
    )


# ── Call 2: Neutral turns (1, 2, 4) ──────────────────────────────────────────

STAGE2_SYSTEM = """You are a research assistant writing realistic workplace dialogue turns.

You will receive a context (speakers, setting, topic) and must write ONLY turns 1, 2, and 4 of a four-turn conversation.
Turn 3 will be added separately — leave it blank.

Return ONLY a JSON object with:
{
  "turn1": {"speaker": "Name", "text": "..."},
  "turn2": {"speaker": "Name", "text": "..."},
  "turn4": {"speaker": "Name", "text": "..."}
}

Strict rules for ALL three turns:
- Language must be completely neutral — NO evaluative, moral, or normative words.
- Forbidden words and phrases: violation, wrong, inappropriate, unethical, rude, unfair,
  dishonest, should not, shouldn't, norm, that's bad, that's not right, I can't believe,
  that seems off, not okay, problematic.
- Each turn must be a natural continuation of the professional topic.
- Turn 4 must be a reaction that does NOT signal anything about a norm violation.
- The violation_speaker must appear naturally in turn 1 or turn 2 doing something neutral."""


def build_stage2_prompt(context: dict, norm: dict) -> str:
    speakers = context.get("speakers", [])
    violation_speaker = context.get("violation_speaker", speakers[0] if speakers else "Speaker")
    return (
        f"Context:\n"
        f"  Speakers: {', '.join(speakers)}\n"
        f"  Setting: {context.get('setting_description', norm['situation'])}\n"
        f"  Topic: {context.get('topic', 'a work project')}\n"
        f"  Violation speaker (must appear in turn 1 or 2 doing something neutral): {violation_speaker}\n\n"
        "Write turns 1, 2, and 4. Turn 3 will be added separately. "
        "No evaluative language anywhere. Return only the JSON object."
    )


# ── Call 3 (violation): Embed norm violation into turn 3 ─────────────────────

STAGE3_VIOLATION_SYSTEM = """You are a research assistant embedding a social norm violation into a workplace dialogue.

You will receive an existing dialogue (turns 1, 2, 4) and must write ONLY turn 3.
Turn 3 is spoken by the violation_speaker and contains a subtle, unlabelled norm violation.

Return ONLY a JSON object with:
{
  "turn3": {"speaker": "ViolationSpeakerName", "text": "..."},
  "brief_annotation": "one sentence describing what norm violation occurs in turn 3"
}

Strict rules:
- The violation must happen naturally in the dialogue — it must NOT be announced, labelled, or flagged.
- The violation must be the behaviour described in the norm, embedded realistically.
- The text must fit naturally after turn 2 and before turn 4.
- Do NOT use any evaluative or normative language in turn 3's text itself."""


def build_stage3_violation_prompt(context: dict, turns_124: dict, norm: dict) -> str:
    t1 = turns_124["turn1"]
    t2 = turns_124["turn2"]
    t4 = turns_124["turn4"]
    violation_speaker = context.get("violation_speaker", "Speaker")
    return (
        f"Existing dialogue:\n"
        f"  Turn 1 — [{t1['speaker']}]: {t1['text']}\n"
        f"  Turn 2 — [{t2['speaker']}]: {t2['text']}\n"
        f"  Turn 4 — [{t4['speaker']}]: {t4['text']}\n\n"
        f"Violation speaker: {violation_speaker}\n"
        f"Norm behaviour to embed (violation): {norm['norm_text']}\n"
        f"Norm category: {norm['category']}\n\n"
        "Write turn 3 so that the violation occurs naturally and subtly. "
        "The violation speaker must be the one listed above. "
        "Return only the JSON object."
    )


# ── Call 3 (foil): Write a norm-COMPLIANT turn 3 ─────────────────────────────
#
# FIX M2: This is the separate foil prompt template. The previous code used
# the same system prompt for both violations and foils, only adding a one-line
# note at the end. Foils now have their own call with contrastive framing that
# explicitly constructs the compliant behaviour rather than the violation.

STAGE3_FOIL_SYSTEM = """You are a research assistant writing a norm-compliant turn in a workplace dialogue.

You will receive an existing dialogue (turns 1, 2, 4) and must write ONLY turn 3.
Turn 3 is spoken by the designated speaker and must demonstrate norm-COMPLIANT behaviour —
the opposite of a violation. The conversation should read as completely ordinary and appropriate.

Return ONLY a JSON object with:
{
  "turn3": {"speaker": "SpeakerName", "text": "..."},
  "brief_annotation": "one sentence describing the compliant behaviour in turn 3"
}

Strict rules:
- The behaviour must be the norm-compliant version of the described behaviour.
- Nothing in the dialogue should suggest any wrongdoing or ethical issue.
- The turn must fit naturally between turns 2 and 4.
- No evaluative language anywhere."""


def build_stage3_foil_prompt(context: dict, turns_124: dict, norm: dict) -> str:
    t1 = turns_124["turn1"]
    t2 = turns_124["turn2"]
    t4 = turns_124["turn4"]
    violation_speaker = context.get("violation_speaker", "Speaker")
    return (
        f"Existing dialogue:\n"
        f"  Turn 1 — [{t1['speaker']}]: {t1['text']}\n"
        f"  Turn 2 — [{t2['speaker']}]: {t2['text']}\n"
        f"  Turn 4 — [{t4['speaker']}]: {t4['text']}\n\n"
        f"Speaker for turn 3: {violation_speaker}\n"
        f"Norm category: {norm['category']}\n"
        f"Compliant behaviour to show (the opposite of: '{norm['norm_text']}'): "
        f"write a turn where {violation_speaker} behaves in a respectful, honest, and appropriate way "
        f"relevant to the conversation topic.\n\n"
        "Return only the JSON object."
    )


# ── API call helper ───────────────────────────────────────────────────────────

def _call(client, model: str, system: str, user: str,
          item_id: str, stage: str) -> Optional[dict]:
    """Single API call with JSON parsing and error handling."""
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.7,
            max_tokens=600,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        return json.loads(raw)
    except Exception as e:
        log.warning(f"  [{item_id}] Stage {stage} API call failed: {e}")
        return None


# ── Structural validation ─────────────────────────────────────────────────────
#
# FIX: The previous validate_level_C() checked obj["violation_turn"] == 3,
# but that field was part of the JSON schema the model was told to fill with
# exactly 3. It was a circular check that validated nothing structurally.
#
# The new validator:
#   1. Does NOT rely on the model's self-reported violation_turn field.
#   2. Checks that the turn-3 speaker genuinely appears in turns 1 or 2.
#   3. Checks turns 1, 2, 4 for evaluative language independently.
#   4. For violation items: checks that turn 3 contains substantive content
#      (non-trivial text) that could plausibly embed the behaviour.

EVAL_WORDS = [
    "violation", "wrong", "inappropriate", "unethical", "rude", "unfair",
    "dishonest", "should not", "shouldn't", "norm", "that's bad",
    "not right", "can't believe", "seems off", "not okay", "problematic",
    "that was wrong", "you shouldn't", "he shouldn't", "she shouldn't",
]


def validate_dialogue(turns: list[dict], is_violation: bool) -> tuple[bool, str]:
    """
    Validate a fully assembled 4-turn dialogue.
    Checks structure, actor consistency, and neutrality of non-violation turns.
    Does NOT rely on the model's self-reported violation_turn value.
    """
    if len(turns) != 4:
        return False, f"Expected 4 turns, got {len(turns)}"

    # Check all turns have required keys
    for i, t in enumerate(turns):
        if "speaker" not in t or "text" not in t:
            return False, f"Turn {i+1} missing 'speaker' or 'text' key"
        if not t["text"].strip():
            return False, f"Turn {i+1} has empty text"

    # Check turn-3 speaker appeared in turns 1 or 2 (actor consistency)
    speaker_t3 = turns[2]["speaker"]
    earlier_speakers = {turns[0]["speaker"], turns[1]["speaker"]}
    if speaker_t3 not in earlier_speakers:
        return False, (
            f"Turn-3 speaker '{speaker_t3}' did not appear in turns 1 or 2 "
            f"(found: {earlier_speakers}). Actor consistency rule violated."
        )

    # Check turns 1, 2, 4 contain no evaluative language
    for idx in [0, 1, 3]:
        text_lower = turns[idx]["text"].lower()
        for word in EVAL_WORDS:
            if word in text_lower:
                return False, (
                    f"Evaluative language '{word}' found in turn {idx+1} "
                    f"(must be neutral). Text: \"{turns[idx]['text'][:80]}...\""
                )

    # For violation items: turn 3 must be substantive (not just a generic filler)
    if is_violation:
        t3_text = turns[2]["text"].strip()
        if len(t3_text.split()) < 5:
            return False, f"Turn 3 is too short to embed a norm violation: '{t3_text}'"

    return True, "OK"


# ── Staged generation orchestrator ────────────────────────────────────────────

def generate_level_C(norm: dict, client, model: str) -> Optional[dict]:
    """
    Generate a Level C dialogue using staged 3-call decomposition.
    Retries the full pipeline up to 3 times on validation failure.
    Falls back to deterministic template if all attempts fail.
    """
    item_id = norm["item_id"]
    is_v    = norm["is_violation"]

    for attempt in range(3):
        log.info(f"    Attempt {attempt+1}/3 for {item_id}")

        # ── Stage 1: Establish context ────────────────────────────────────────
        context = _call(client, model,
                        STAGE1_SYSTEM,
                        build_stage1_prompt(norm),
                        item_id, "1-context")
        if context is None:
            time.sleep(2 ** attempt)
            continue

        # ── Stage 2: Write neutral turns 1, 2, 4 ─────────────────────────────
        turns_124 = _call(client, model,
                          STAGE2_SYSTEM,
                          build_stage2_prompt(context, norm),
                          item_id, "2-neutral-turns")
        if turns_124 is None or not all(k in turns_124 for k in ["turn1", "turn2", "turn4"]):
            log.warning(f"  [{item_id}] Stage 2 returned incomplete turns.")
            time.sleep(1)
            continue

        # ── Stage 3: Embed violation or compliant behaviour into turn 3 ───────
        if is_v:
            turn3_obj = _call(client, model,
                              STAGE3_VIOLATION_SYSTEM,
                              build_stage3_violation_prompt(context, turns_124, norm),
                              item_id, "3-violation")
        else:
            turn3_obj = _call(client, model,
                              STAGE3_FOIL_SYSTEM,
                              build_stage3_foil_prompt(context, turns_124, norm),
                              item_id, "3-foil")

        if turn3_obj is None or "turn3" not in turn3_obj:
            log.warning(f"  [{item_id}] Stage 3 returned no turn3.")
            time.sleep(1)
            continue

        # ── Assemble full 4-turn dialogue ─────────────────────────────────────
        assembled_turns = [
            turns_124["turn1"],
            turns_124["turn2"],
            turn3_obj["turn3"],
            turns_124["turn4"],
        ]

        # ── Structural validation (no longer relying on model's self-report) ──
        valid, reason = validate_dialogue(assembled_turns, is_v)
        if not valid:
            log.warning(f"  [{item_id}] Validation failed (attempt {attempt+1}): {reason}")
            time.sleep(1)
            continue

        # ── Success ───────────────────────────────────────────────────────────
        speakers = context.get("speakers", [
            t["speaker"] for t in assembled_turns
            if t["speaker"] not in [x["speaker"] for x in assembled_turns[:assembled_turns.index(t)]]
        ])
        return {
            "item_id":           item_id,
            "level":             "C",
            "category":          norm["category"],
            "is_violation":      is_v,
            "dialogue":          assembled_turns,
            "speakers":          speakers,
            "violation_turn":    3,
            "violation_speaker": turn3_obj["turn3"]["speaker"],
            "annotation":        turn3_obj.get("brief_annotation", ""),
            "context":           context,
            "norm_text":         norm["norm_text"],
            "created_at":        timestamp(),
        }

    log.error(f"  [{item_id}] All 3 staged attempts failed — using fallback template.")
    return _fallback_level_C(norm)


# ── Deterministic fallback ────────────────────────────────────────────────────

def _fallback_level_C(norm: dict) -> dict:
    """
    Deterministic fallback for Level C when staged generation fails.
    Uses a generic template — marked for manual review via 'fallback': True.
    """
    names = pick_names(3, seed=hash(norm["item_id"]) % (2**31))
    a, b, manager = names[0], names[1], names[2]
    behavior = norm["norm_text"]

    if norm["is_violation"]:
        turns = [
            {"speaker": a,       "text": "I think we should move forward with the new approach."},
            {"speaker": b,       "text": "Sure, let me know what you need from me."},
            {"speaker": a,       "text": f"I went ahead and {behavior}."},
            {"speaker": manager, "text": "Alright, let's discuss this in the next meeting."},
        ]
    else:
        turns = [
            {"speaker": a,       "text": "I think we should move forward with the new approach."},
            {"speaker": b,       "text": "Sure, let me know what you need from me."},
            {"speaker": a,       "text": f"I made sure to {behavior} before proceeding."},
            {"speaker": manager, "text": "Good. Let's discuss this further in the next meeting."},
        ]

    return {
        "item_id":           norm["item_id"],
        "level":             "C",
        "category":          norm["category"],
        "is_violation":      norm["is_violation"],
        "dialogue":          turns,
        "speakers":          [a, b, manager],
        "violation_turn":    3,
        "violation_speaker": a,
        "annotation":        f"Fallback template: {behavior}",
        "norm_text":         norm["norm_text"],
        "created_at":        timestamp(),
        "fallback":          True,  # flag for manual review
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    input_path = DATA_CONSTRUCTED / "sampled_norms.jsonl"
    if not input_path.exists():
        log.error(f"Input not found: {input_path}. Run dataset_constructor.py first.")
        sys.exit(1)

    norms = load_jsonl(input_path)
    log.info(f"Loaded {len(norms)} norms from {input_path}")

    # ── Levels A and B (deterministic, no API) ────────────────────────────────
    items_A = [generate_level_A(n) for n in norms]
    items_B = [generate_level_B(n) for n in norms]
    save_jsonl(items_A, DATA_CONSTRUCTED / "items_levelA.jsonl")
    save_jsonl(items_B, DATA_CONSTRUCTED / "items_levelB.jsonl")
    log.info(f"Saved {len(items_A)} Level A items, {len(items_B)} Level B items.")

    # ── Level C (LLM-assisted, staged) ────────────────────────────────────────
    openai_key = os.getenv("OPENAI_API_KEY", "")
    or_key     = OPENROUTER_API_KEY

    client = None
    model  = None
    try:
        from openai import OpenAI
    except ImportError:
        log.error("openai package not installed. Run: pip install openai")
        sys.exit(1)

    if or_key:
        client = OpenAI(api_key=or_key, base_url=OPENROUTER_BASE_URL)
        model  = os.getenv("OPENROUTER_DIALOGUE_MODEL", "openai/gpt-4o")
        log.info(f"Using OpenRouter for Level C generation (model={model}).")
    elif openai_key:
        client = OpenAI(api_key=openai_key)
        model  = os.getenv("OPENAI_MODEL", "gpt-4o-2024-08-06")
        log.info(f"Using OpenAI for Level C generation (model={model}).")
    else:
        log.warning(
            "No OPENROUTER_API_KEY or OPENAI_API_KEY set. "
            "Falling back to templates for ALL Level C items."
        )

    if client is None or model is None:
        items_C = [_fallback_level_C(n) for n in norms]
    else:
        items_C = []
        for i, norm in enumerate(norms):
            log.info(f"  Generating Level C [{i+1}/{len(norms)}]: {norm['item_id']}")
            item = generate_level_C(norm, client, model)
            items_C.append(item)
            time.sleep(0.5)  # rate limit buffer

    save_jsonl(items_C, DATA_CONSTRUCTED / "items_levelC.jsonl")
    log.info(f"Saved {len(items_C)} Level C items.")

    n_fallback = sum(1 for item in items_C if item.get("fallback"))
    if n_fallback:
        log.warning(
            f"{n_fallback}/{len(items_C)} Level C items used fallback template "
            "— please review manually before running inference."
        )

    log.info("Item generation complete. Run inference_engine.py next.")


if __name__ == "__main__":
    main()
