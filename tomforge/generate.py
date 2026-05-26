"""
tomforge.generate — Story generation with metadata
====================================================
Produces Sally-Anne false-belief stories with controllable
shortcut structure, vocabulary mode, and noise level.

Two modes:
  controlled — 37-token closed vocabulary (mechanistic studies)
  natural    — full English synonym pools (LLM evaluation)

Two formats:
  naive — positional shortcut intact (baseline)
  fixed — 3-shape rotation, shortcut-free (ToMForge proper)
"""

import random
import json
from typing import List, Dict, Optional, Tuple

# ── Default vocabulary pools ──────────────────────────────────────────────────

PEOPLE_CONTROLLED = ["Alice", "Bob", "Charlie", "David"]
CONTAINERS_CONTROLLED = ["Basket", "Box", "Cup", "Drawer"]

PEOPLE_NATURAL = [
    "Alice", "Bob", "Charlie", "David", "Emma", "Frank",
    "Grace", "Henry", "Iris", "Jack",
]

CONTAINERS_NATURAL = [
    "red basket", "blue box", "green cupboard", "yellow drawer",
    "white shelf", "brown bag", "black container", "purple bin",
    "orange crate", "silver chest",
]

VERBS_PUT = {
    "low": ["put"],
    "medium": ["put", "placed", "set"],
    "high": ["put", "placed", "set", "dropped", "left"],
}

VERBS_MOVE = {
    "low": ["moved"],
    "medium": ["moved", "transferred", "shifted"],
    "high": ["moved", "transferred", "shifted", "relocated", "carried"],
}

VERBS_LEAVE = {
    "low": ["left the room"],
    "medium": ["left the room", "walked out", "stepped outside"],
    "high": ["left the room", "walked out", "stepped outside",
             "went away", "departed"],
}

VERBS_RETURN = {
    "low": ["returned"],
    "medium": ["returned", "came back", "walked back in"],
    "high": ["returned", "came back", "walked back in",
             "re-entered", "stepped back inside"],
}

NOISE_TEMPLATES = [
    "{person} looked out the window.",
    "{person} hummed a tune.",
    "The clock on the wall ticked quietly.",
    "{person} stretched and yawned.",
    "A bird sang outside.",
    "The room was warm and bright.",
    "{person} glanced at the ceiling.",
    "{person} tapped the table.",
    "A gentle breeze came through the door.",
    "{person} smiled to themselves.",
]


def _pick(pool, diversity="low"):
    """Pick from a synonym pool based on diversity level."""
    if isinstance(pool, dict):
        return random.choice(pool.get(diversity, pool["low"]))
    return random.choice(pool)




def _generate_2nd_order(mode, people, containers, vocab_diversity):
    """Generate a 2nd-order ToM story: 'Where does A think B thinks the ball is?'"""
    if len(people) < 3:
        raise ValueError("Need at least 3 characters for 2nd-order ToM")
    
    alice, bob, charlie = random.sample(people, 3)
    loc1 = random.choice(containers)
    loc2 = random.choice([c for c in containers if c != loc1])
    loc3 = random.choice([c for c in containers if c not in [loc1, loc2]])
    
    div = vocab_diversity
    v_put = _pick(VERBS_PUT, div)
    v_move = _pick(VERBS_MOVE, div)
    
    if mode == "controlled":
        s1 = f"{alice} puts ball in {loc1}."
        q1 = f"Q: Where does {alice} think ball is?"
        q2 = f"Q: Where does {alice} think {bob} thinks ball is?"
    else:
        s1 = f"{alice} {v_put} the ball in the {loc1}."
        q1 = f"Where does {alice} think the ball is?"
        q2 = f"Where does {alice} think {bob} thinks the ball is?"
    
    # 25% TrueBelief control
    if random.random() < 0.25:
        if mode == "controlled":
            text = (f"{s1} {alice} stays. {bob} stays. "
                    f"{charlie} moves ball to {loc2}. {q1}")
        else:
            text = (f"{s1} {alice} stayed in the room. {bob} stayed in the room. "
                    f"{charlie} {v_move} the ball to the {loc2}. {q1}")
        return {
            "story_text": text,
            "question": q2,
            "candidates": [loc1, loc2, loc3],
            "correct_answer": loc2,
            "q1_answer": loc2,
            "q2_answer": loc2,
            "story_type": "TrueBelief",
            "variant": "T",
            "characters": [alice, bob, charlie],
            "containers": [loc1, loc2, loc3],
        }
    
    variant = random.choice(["A", "B", "C"])
    
    if variant == "A":
        # Bob watches move 1; Alice absent
        if mode == "controlled":
            text = (f"{s1} {alice} leaves. "
                    f"{charlie} moves ball to {loc2}. {bob} stays. {q1}")
        else:
            text = (f"{s1} {alice} left the room. "
                    f"{charlie} {v_move} the ball to the {loc2}. "
                    f"{bob} stayed in the room. {q1}")
        q1_ans, q2_ans = loc1, loc2
    elif variant == "B":
        # Bob leaves before any move
        if mode == "controlled":
            text = (f"{s1} {alice} leaves. {bob} leaves. "
                    f"{charlie} moves ball to {loc2}. {q1}")
        else:
            text = (f"{s1} {alice} left the room. {bob} left the room. "
                    f"{charlie} {v_move} the ball to the {loc2}. {q1}")
        q1_ans, q2_ans = loc1, loc1
    else:  # C
        # Bob watches both moves
        v_move2 = _pick(VERBS_MOVE, div)
        if mode == "controlled":
            text = (f"{s1} {alice} leaves. "
                    f"{charlie} moves ball to {loc2}. "
                    f"{charlie} moves ball to {loc3}. {q1}")
        else:
            text = (f"{s1} {alice} left the room. "
                    f"{charlie} {v_move} the ball to the {loc2}. "
                    f"{charlie} {v_move2} the ball to the {loc3}. {q1}")
        q1_ans, q2_ans = loc1, loc3
    
    return {
        "story_text": text,
        "question": q2,
        "candidates": [loc1, loc2, loc3],
        "correct_answer": q2_ans,
        "q1_answer": q1_ans,
        "q2_answer": q2_ans,
        "story_type": "FalseBelief",
        "variant": variant,
        "characters": [alice, bob, charlie],
        "containers": [loc1, loc2, loc3],
    }


def generate_story(
    mode: str = "controlled",
    fmt: str = "fixed",
    order: int = 1,
    n_characters: int = 4,
    n_containers: int = 4,
    noise: int = 0,
    vocab_diversity: str = "low",
) -> Dict:
    """
    Generate a single Theory of Mind story with full metadata.

    Returns a dict with all fields needed for the JSONL schema.
    """
    # Select character and container pools
    if mode == "controlled":
        people = PEOPLE_CONTROLLED[:n_characters]
        containers = CONTAINERS_CONTROLLED[:n_containers]
    else:
        people = random.sample(PEOPLE_NATURAL, min(n_characters, len(PEOPLE_NATURAL)))
        containers = random.sample(CONTAINERS_NATURAL, min(n_containers, len(CONTAINERS_NATURAL)))

    if len(people) < 2:
        raise ValueError("Need at least 2 characters")
    if len(containers) < 3:
        raise ValueError("Need at least 3 containers")

    actor = random.choice(people)
    mover = random.choice([p for p in people if p != actor])

    loc1 = random.choice(containers)
    loc2 = random.choice([c for c in containers if c != loc1])
    remaining = [c for c in containers if c not in [loc1, loc2]]
    loc3 = remaining[0]
    loc4 = remaining[1] if len(remaining) > 1 else remaining[0]

    # 2nd-order: use separate generator
    if order == 2:
        result = _generate_2nd_order(mode, people, containers, vocab_diversity)
        result.update({
            "belief_order": 2,
            "noise_sentences": noise,
            "mode": mode,
            "format": fmt,
            "verbs_used": [],
            "answer_position": _get_answer_position(result["candidates"], result["correct_answer"]),
        })
        return result

    is_fb = random.random() > 0.5
    story_type = "FalseBelief" if is_fb else "TrueBelief"
    correct_answer = loc1 if is_fb else loc2

    # Select verbs
    div = vocab_diversity
    v_put = _pick(VERBS_PUT, div)
    v_move = _pick(VERBS_MOVE, div)
    v_leave = _pick(VERBS_LEAVE, div)
    v_return = _pick(VERBS_RETURN, div)
    verbs_used = [v_put, v_move, v_leave if is_fb else "stayed"]

    # Build story sentences
    if mode == "controlled":
        s1 = f"{actor} puts ball in {loc1}."
        move = f"{mover} moves ball to {loc2}."
        leave = f"{actor} leaves."
        stay = f"{actor} stays."
        ret = f"{actor} returns."
        rh3 = f"The {loc3} is nearby."
        rh4 = f"The {loc4} is nearby."
        q = f"Q: Where does {actor} think ball is?"
    else:
        s1 = f"{actor} {v_put} the ball in the {loc1}."
        move = f"{mover} {v_move} the ball to the {loc2}."
        leave = f"{actor} {v_leave}."
        stay = f"{actor} stayed in the room."
        ret = f"{actor} {v_return}."
        rh3 = f"The {loc3} is nearby."
        rh4 = f"The {loc4} is nearby."
        q = f"Where does {actor} think the ball is?"

    # Noise sentences
    noise_sents = []
    if noise > 0:
        all_people = [actor, mover]
        for _ in range(noise):
            tmpl = random.choice(NOISE_TEMPLATES)
            noise_sents.append(tmpl.format(person=random.choice(all_people)))

    # Shape selection and story assembly
    if fmt == "fixed":
        shape = random.randint(0, 2)
        containers_mentioned = _build_fixed(
            is_fb, shape, s1, move, leave, stay, ret, rh3, rh4, q,
            loc1, loc2, loc3, loc4, noise_sents
        )
    else:  # naive
        shape = -1
        containers_mentioned = _build_naive(
            is_fb, s1, move, leave, stay, ret, q,
            loc1, loc2, noise_sents
        )

    story_text = containers_mentioned["text"]
    candidates = containers_mentioned["candidates"]
    answer_position = _get_answer_position(candidates, correct_answer)

    return {
        "story_text": story_text,
        "question": q,
        "candidates": candidates,
        "correct_answer": correct_answer,
        "story_type": story_type,
        "belief_order": order,
        "answer_position": answer_position,
        "containers": candidates,
        "characters": [actor, mover],
        "verbs_used": verbs_used,
        "noise_sentences": noise,
        "mode": mode,
        "format": fmt,
        "shape": shape,
    }


def _build_fixed(is_fb, shape, s1, move, leave, stay, ret, rh3, rh4, q,
                 loc1, loc2, loc3, loc4, noise_sents):
    """Build fixed-format story (shortcut-free, 3-shape rotation)."""
    noise_block = " ".join(noise_sents)
    nb = f" {noise_block}" if noise_block else ""

    if is_fb:
        if shape == 0:
            text = f"{s1} {leave} {move} {ret}{nb} {rh3} {q}"
            candidates = [loc1, loc2, loc3]
        elif shape == 1:
            text = f"{rh3} {s1} {leave} {move} {ret}{nb} {q}"
            candidates = [loc3, loc1, loc2]
        else:
            text = f"{rh3} {rh4} {s1} {leave} {move} {ret}{nb} {q}"
            candidates = [loc3, loc4, loc1, loc2]
    else:
        if shape == 0:
            text = f"{s1} {stay} {move}{nb} {rh3} {q}"
            candidates = [loc1, loc2, loc3]
        elif shape == 1:
            text = f"{rh3} {s1} {stay} {move}{nb} {q}"
            candidates = [loc3, loc1, loc2]
        else:
            text = f"{rh3} {rh4} {s1} {stay} {move}{nb} {q}"
            candidates = [loc3, loc4, loc1, loc2]

    return {"text": text, "candidates": candidates}


def _build_naive(is_fb, s1, move, leave, stay, ret, q, loc1, loc2, noise_sents):
    """Build naive-format story (positional shortcut intact)."""
    noise_block = " ".join(noise_sents)
    nb = f" {noise_block}" if noise_block else ""

    if is_fb:
        text = f"{s1} {leave} {move} {ret}{nb} {q}"
    else:
        text = f"{s1} {stay} {move}{nb} {q}"

    candidates = [loc1, loc2]
    return {"text": text, "candidates": candidates}


def _get_answer_position(candidates: List[str], answer: str) -> str:
    """Determine where the answer falls in the candidate list."""
    if answer not in candidates:
        return "unknown"
    idx = candidates.index(answer)
    if idx == 0:
        return "first"
    elif idx == len(candidates) - 1:
        return "last"
    else:
        return "mid"


def generate_batch(
    n: int = 1000,
    seed: int = 42,
    **kwargs,
) -> List[Dict]:
    """Generate a batch of stories with reproducible seed."""
    random.seed(seed)
    stories = []
    for i in range(n):
        story = generate_story(**kwargs)
        sid = (f"{kwargs.get('fmt', 'fixed')}_{kwargs.get('order', 1)}order"
               f"_n{kwargs.get('n_characters', 4)}"
               f"_c{kwargs.get('n_containers', 4)}"
               f"_noise{kwargs.get('noise', 0)}"
               f"_s{seed}_{i+1:06d}")
        story["story_id"] = sid
        story["seed"] = seed
        stories.append(story)
    return stories


def write_jsonl(stories: List[Dict], path: str):
    """Write stories to JSONL file."""
    with open(path, "w") as f:
        for story in stories:
            f.write(json.dumps(story) + "\n")


def read_jsonl(path: str) -> List[Dict]:
    """Read stories from JSONL file."""
    stories = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                stories.append(json.loads(line))
    return stories
