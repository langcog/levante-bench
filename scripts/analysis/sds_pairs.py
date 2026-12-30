#!/usr/bin/env python3
"""Pair matching from same-different selection, run on models as children do it.

The model sees 3 to 5 cards and picks two that are the same. It is then told
which pairs it has chosen and asked for two that are the same in a different
way, for as many steps as children get (2, 3 or 4). Each board is repeated with
the cards in new random orders.

The children's game cannot accept one card twice. `--distinct` gives models the
same limit: once the first letter is written, it cannot be written again as the
second. Without it, one card twice counts as wrong. (Asking again instead does
not work: InternVL3.5 4B and Gemma 4 E4B mostly repeat the same card.)

Run from the repo root:
  python scripts/analysis/sds_pairs.py run --model internvl35 --size 4B
  python scripts/analysis/sds_pairs.py run --model internvl35 --size 4B --distinct
  python scripts/analysis/sds_pairs.py run --model internvl35 --size 4B --prompt clear
  python scripts/analysis/sds_pairs.py run --model internvl35 --size 4B --prompt norepeat
  python scripts/analysis/sds_pairs.py run --model ministral --size 8B --distinct --prompt notidentical
  python scripts/analysis/sds_pairs.py run --model gemma4 --size E4B-it --distinct --prompt game --chat --chat-no-restate
  python scripts/analysis/sds_pairs.py compare

`run` needs a GPU and data/assets, and writes
results/analysis/sds_pairs_<model>-<size>.csv after every board. `compare`
needs those files and the children's trials, and adds a picker that chooses
pairs at random. A pair is right if the cards share a feature that varies on
the board and the pair was not already chosen.
"""

from __future__ import annotations

import argparse
import re
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from sds_children import FEATURES, OUT_DIR, REPO_ROOT, load_children, shared

LETTERS = "ABCDE"
STEPS = {3: 2, 4: 3, 5: 4}  # cards on the board -> pairs to find
ANSWER = (
    'Respond only with a JSON object: {"cards": ["<letter>", "<letter>"], "reason": "<short reason>"}. '
    "Use two different letters."
)
CLEAR_ANSWER = (
    'Respond only with a JSON object: {"cards": ["<letter>", "<letter>"], "reason": "<short reason>"}. '
    "The two letters must be different cards, such as A and C. Never name the same card twice."
)
# Based on the children's en-US script (production, December 2026), with two changes:
# - Four cards: the item bank's "make three matches"; the recorded line says "find two cards that are the same".
# - Later turns: "in a different way", as in the older item bank; the current script says "in a new way".
GAME_INTRO = "This is the matching game. In this game, you're going to choose sets of cards that match in some way."
GAME_JOB = {
    3: "Now you're going to see three cards, and your job is to make two matches.",
    4: "Now you're going to see four cards, and your job is to make three matches.",
    5: "Now you're going to see five cards, and your job is to make four matches.",
}
GAME_FIRST = "Choose two cards that are the same in one way to make a match."
GAME_LATER = "Choose two cards that are the same in a different way to make a match."


def bank_boards(version: str = "v1") -> list[tuple[str, ...]]:
    folder = REPO_ROOT / "data" / "assets" / version / "corpus" / "same-different-selection"
    bank = pd.read_csv(folder / "same-different-selection-item-bank.csv")
    bank = bank[bank["trial_type"].isin(["2-match", "3-match", "4-match"])]
    return list(dict.fromkeys(tuple(sorted(c.strip() for c in r.split(","))) for r in bank["response_alternatives"]))


def make_prompt(n_cards: int, chosen: list[str], prompt: str = "default") -> str:
    cards = "; ".join(f"{LETTERS[i]}: <image{i + 1}>" for i in range(n_cards))
    if prompt == "game":
        intro = f"{GAME_INTRO} {GAME_JOB[n_cards]}\n\n{cards}\n"
        if not chosen:
            return f"{intro}{GAME_FIRST}\n\n{ANSWER}"
        return f"{intro}You already chose: {'; '.join(chosen)}.\n{GAME_LATER}\n\n{ANSWER}"
    if prompt == "norepeat":
        if not chosen:
            return f"Here are {n_cards} cards. {cards}\nChoose two cards that are the same.\n\n{ANSWER}"
        return (
            f"Here are {n_cards} cards. {cards}\nYou already chose: {'; '.join(chosen)}.\n"
            "Do not choose a pair you already chose. A and B is the same pair as B and A.\n"
            f"Choose two cards that are the same in a different way.\n\n{ANSWER}"
        )
    if prompt == "clear":
        if not chosen:
            return (
                f"Here are {n_cards} cards. {cards}\n"
                "Pick two different cards that are the same. Name them by letter.\n\n"
                f"{CLEAR_ANSWER}"
            )
        forbidden = "; ".join(chosen)
        return (
            f"Here are {n_cards} cards. {cards}\n"
            f"You already chose these pairs: {forbidden}.\n"
            "A and B is the same pair as B and A. Do not choose a pair you already chose.\n"
            "Pick two different cards that are the same in a different way.\n\n"
            f"{CLEAR_ANSWER}"
        )
    note = " The cards do not have to be identical." if prompt == "notidentical" else ""
    ask = "Choose two cards that are the same in some way." if prompt == "someway" else "Choose two cards that are the same."
    if not chosen:
        return f"Here are {n_cards} cards. {cards}\n{ask}{note}\n\n{ANSWER}"
    return (
        f"Here are {n_cards} cards. {cards}\nYou already chose: {'; '.join(chosen)}.\n"
        f"Choose two cards that are the same in a different way.{note}\n\n{ANSWER}"
    )


def make_chat_prompt(n_cards: int, step: int, restate_cards: bool = True, prompt: str = "default") -> str:
    """Later chat turns do not restate the earlier choice.

    If restate_cards is false, later turns also omit the card list and images.
    The "game" prompt introduces the game on the first turn only.
    """
    if step == 1:
        ask = "Choose two cards that are the same in some way." if prompt == "someway" else "Choose two cards that are the same."
    else:
        ask = "Choose two cards that are the same in a different way."
    if prompt == "game":
        ask = GAME_FIRST if step == 1 else GAME_LATER
    if step > 1 and not restate_cards:
        return f"{ask}\n\n{ANSWER}"
    cards = "; ".join(f"{LETTERS[i]}: <image{i + 1}>" for i in range(n_cards))
    if prompt == "game":
        intro = f"{GAME_INTRO} {GAME_JOB[n_cards]}\n\n" if step == 1 else ""
        return f"{intro}{cards}\n{ask}\n\n{ANSWER}"
    return f"Here are {n_cards} cards. {cards}\n{ask}\n\n{ANSWER}"


def parse_pair(text: str, n_cards: int) -> tuple[int, int] | None:
    text = text.rsplit("</think>", 1)[-1]
    found = re.findall(r'"cards"\s*:\s*\[\s*"?([A-E])"?\s*,\s*"?([A-E])"?\s*\]', text)
    found = found or re.findall(r"\b([A-E])\b\W*(?:,|and|&)\W*\b([A-E])\b", text)
    if not found:
        return None
    a, b = sorted(LETTERS.index(x) for x in found[-1])
    return (a, b) if a != b and b < n_cards else None


def block_same_card(model) -> None:
    """Make every later generate() call unable to name one card twice."""
    import torch

    processor = getattr(model, "processor", None)
    options = (getattr(processor, "tokenizer", None), getattr(model, "tokenizer", None), processor)
    tokenizer = next(t for t in options if hasattr(t, "__len__"))  # Ministral's inner tokenizer has no length
    starts: dict[str, list[int]] = {x: [] for x in LETTERS}
    for i in range(len(tokenizer)):
        text = tokenizer.decode([i]).lstrip(' "\n')
        if text[:1] in starts and not text[1:2].isalpha():
            starts[text[0]].append(i)

    def block(input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        for row, ids in enumerate(input_ids[:, -12:]):
            first = re.search(r'\[\s*"?([A-E])"?\s*,\s*"?$', tokenizer.decode(ids))
            if first:
                scores[row, starts[first[1]]] = -float("inf")
        return scores

    model.model.generate = partial(model.model.generate, logits_processor=[block])


def cmd_run(args: argparse.Namespace) -> None:
    from levante_bench.runtime.api import load_model
    from levante_bench.runtime.modeling import resolve_model_config
    from levante_bench.tasks.image_index import build_image_index

    images = build_image_index(REPO_ROOT / "data" / "assets" / args.version / "visual" / "same-different-selection")
    boards = bank_boards(args.version)
    if args.max_boards:
        boards = boards[:: max(1, len(boards) // args.max_boards)][: args.max_boards]
    overrides = {"size": args.size}
    if args.thinking_budget is not None:
        overrides["thinking_budget"] = args.thinking_budget
    if args.max_new_tokens is not None:
        overrides["max_new_tokens"] = args.max_new_tokens
    if getattr(args, "dtype", None):
        overrides["dtype"] = args.dtype
    if getattr(args, "attn_implementation", None):
        overrides["attn_implementation"] = args.attn_implementation
    max_new_tokens = int(resolve_model_config(args.model, overrides).get("max_new_tokens", 1024))
    model = load_model(args.model, model_overrides=overrides, device=args.device)
    if args.distinct:
        block_same_card(model)
    extra = (f"-{args.prompt}" if args.prompt != "default" else "") + ("-distinct" if args.distinct else "")
    extra += "-chat" if getattr(args, "chat", False) else ""
    extra += "-norestate" if getattr(args, "chat_no_restate", False) else ""
    extra += f"-think{args.thinking_budget}" if args.thinking_budget is not None else ""
    extra += f"-max{args.max_new_tokens}" if args.max_new_tokens is not None else ""
    if getattr(args, "chat", False) and not hasattr(model, "generate_chat"):
        raise SystemExit(f"{args.model} has no generate_chat()")
    if getattr(args, "chat", False) and args.prompt not in ("default", "game", "someway"):
        raise SystemExit("--chat is only wired for the default, game, and someway prompts")
    if getattr(args, "chat_no_restate", False) and not getattr(args, "chat", False):
        raise SystemExit("--chat-no-restate requires --chat")
    tag = f"{args.model}-{args.size}{extra}{'_test' if args.max_boards else ''}"
    out = Path(args.output) if getattr(args, "output", None) else OUT_DIR / f"sds_pairs_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    done: dict[str, int] = {}
    if getattr(args, "resume", False) and out.exists():
        saved = pd.read_csv(out)
        if set(saved["model"]) != {f"{args.model}-{args.size}{extra}"}:
            raise SystemExit(f"{out} is from a different run; not resuming")
        rows = saved.to_dict("records")
        done = saved["board"].value_counts().to_dict()
        print(f"resuming with {len(done)} finished boards", flush=True)
    for n, board in enumerate(boards, 1):
        # Draw every board's orders, finished or not, so a resumed run shows the same ones.
        orders = [[board[i] for i in rng.permutation(len(board))] for _ in range(args.orders)]
        if "|".join(board) in done:
            seen = [r["cards"] for r in rows if r["board"] == "|".join(board)]
            if seen != ["|".join(cards) for cards in orders for _ in range(STEPS[len(board)])]:
                raise SystemExit(f"{out} has different card orders; not resuming")
            continue
        for order, cards in enumerate(orders):
            image_paths = [str(images[c]) for c in cards]
            chosen: list[str] = []
            chat_turns: list[dict] = []
            for step in range(1, STEPS[len(board)] + 1):
                if getattr(args, "chat", False):
                    restate = not getattr(args, "chat_no_restate", False) or step == 1
                    prompt_text = make_chat_prompt(len(cards), step, restate_cards=restate, prompt=args.prompt)
                    chat_turns.append({
                        "role": "user",
                        "prompt_text": prompt_text,
                        "image_paths": image_paths if restate else [],
                    })
                    raw = model.parse_response(model.generate_chat(chat_turns, max_new_tokens))
                    chat_turns.append({"role": "assistant", "text": raw})
                else:
                    raw = model.parse_response(model.generate(
                        make_prompt(len(cards), chosen, args.prompt), image_paths, max_new_tokens,
                    ))
                pair = parse_pair(raw, len(cards))
                rows.append({
                    "model": f"{args.model}-{args.size}{extra}",
                    "board": "|".join(board), "order": order, "step": step,
                    "cards": "|".join(cards), "pair": "|".join(sorted(cards[i] for i in pair)) if pair else None,
                    "letters": "".join(LETTERS[i] for i in pair) if pair else None, "raw": raw[-300:],
                    # API models only; blank for local models.
                    "thought_tokens": model.last_usage.get("thoughtsTokenCount", 0) if hasattr(model, "last_usage") else None,
                })
                # No valid pair (unreadable, or one card twice) counts as wrong and is not added to the reminder.
                if pair:
                    chosen.append(f"{LETTERS[pair[0]]} and {LETTERS[pair[1]]}")
        # Replace in one step, so stopping mid-write cannot leave half a file.
        partial_csv = out.with_name(out.name + ".tmp")
        pd.DataFrame(rows).to_csv(partial_csv, index=False)
        partial_csv.replace(out)
        print(f"board {n}/{len(boards)}", flush=True)
    df = pd.DataFrame(rows)
    print(f"answers with two different cards: {df['pair'].notna().mean():.0%} of {len(df)}\nwrote {out}")


def score(d: pd.DataFrame) -> pd.DataFrame:
    """Add shared features and right/wrong to rows with who, seq, step, board, pair."""
    d = d.sort_values(["who", "seq", "step"]).copy()
    d["shared"] = [shared(p, b) if p else () for p, b in zip(d["pair"], d["board"])]
    d["repeat"] = d.duplicated(["who", "seq", "pair"]) & (d["pair"].map(len) == 2)
    d["right"] = (d["shared"].map(len) > 0) & ~d["repeat"]
    return d


def random_picker(boards: list[tuple[str, ...]], rng: np.random.Generator, n: int = 500) -> pd.DataFrame:
    rows = []
    for board in boards:
        pairs = list(combinations(board, 2))
        for i in range(n):
            for step in range(1, STEPS[len(board)] + 1):
                rows.append(("random", f"{'|'.join(board)}#{i}", step, board, pairs[rng.integers(len(pairs))]))
    return pd.DataFrame(rows, columns=["who", "seq", "step", "board", "pair"])


def first_pair_shares(d: pd.DataFrame, min_n: int) -> dict[tuple, np.ndarray]:
    """Per board, how first choices split over the pairs that match."""
    out = {}
    for board, g in d[(d["step"] == 1) & d["right"]].groupby("board"):
        valid = [p for p in combinations(board, 2) if shared(p, board)]
        counts = g["pair"].value_counts().reindex(valid).fillna(0).to_numpy(float)
        if counts.sum() >= min_n:
            out[board] = counts / counts.sum()
    return out


def pair_r(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    x = np.concatenate([v - v.mean() for v in a])
    y = np.concatenate([v - v.mean() for v in b])
    den = np.sqrt((x**2).sum() * (y**2).sum())
    return float((x * y).sum() / den) if den else np.nan


def cmd_compare(args: argparse.Namespace) -> None:
    files = [f for f in sorted(OUT_DIR.glob("sds_pairs_*.csv")) if not re.search(r"_(test|accuracy|boards|first|agreement)$", f.stem)]
    if not files:
        raise SystemExit("No results found. Run the 'run' command first.")
    rng = np.random.default_rng(args.seed)
    models = pd.concat([pd.read_csv(f) for f in files])
    models["who"] = models["model"]
    models["seq"] = models["board"] + "#" + models["order"].astype(str)
    models["board"] = models["board"].map(lambda s: tuple(s.split("|")))
    models["pair"] = models["pair"].map(lambda s: tuple(s.split("|")) if isinstance(s, str) else ())
    boards = sorted(set(models["board"]))
    _, kids = load_children()
    kids = kids[kids["board"].isin(set(boards))].copy()
    kids["who"] = "children"
    kids["seq"] = kids["run_id"].astype(str) + "#" + kids["board"].map("|".join)
    kids["step"] = kids["item_uid"].str[-1].astype(int)
    cols = ["who", "seq", "step", "board", "pair"]
    d = score(pd.concat([kids[cols], models[cols], random_picker(boards, rng)]))
    d["n_cards"] = d["board"].map(len)

    accuracy = d.groupby(["who", "n_cards", "step"]).agg(
        answers=("right", "size"), right=("right", "mean"), repeated=("repeat", "mean"),
        no_pair=("pair", lambda s: (s.map(len) == 0).mean()),
    ).reset_index()

    by_board = d.assign(board=d["board"].map("|".join)).groupby(["who", "board", "step"]).agg(
        answers=("right", "size"), right=("right", "mean"), repeated=("repeat", "mean"),
    ).reset_index()

    first = d[(d["step"] == 1) & (d["shared"].map(len) == 1)].copy()
    first["feature"] = first["shared"].str[0]
    first["offered"] = first["board"].map(lambda b: {f for p in combinations(b, 2) for f in shared(p, b)})
    rows = []
    for (who, feature) in [(w, f) for w in d["who"].unique() for f in FEATURES]:
        f = first[(first["who"] == who) & first["offered"].map(lambda o, x=feature: x in o)]
        # Average within a board first, so every board counts the same for everyone.
        if len(f):
            rows.append({
                "who": who, "feature": feature, "boards": f["board"].nunique(), "choices": len(f),
                "chosen_first": (f["feature"] == feature).groupby(f["board"]).mean().mean(),
            })
    first_table = pd.DataFrame(rows)

    kid_shares = first_pair_shares(d[d["who"] == "children"], 20)
    rows = []
    for who in models["who"].unique():
        mine = first_pair_shares(d[d["who"] == who], 3)
        both = [b for b in mine if b in kid_shares]
        if len(both) < 8:
            continue
        a, k = [mine[b] for b in both], [kid_shares[b] for b in both]
        r = pair_r(a, k)
        boot = [pair_r([a[i] for i in s], [k[i] for i in s]) for s in rng.integers(0, len(both), (args.n_boot, len(both)))]
        null = np.array([pair_r(a, [rng.permutation(v) for v in k]) for _ in range(args.n_boot)])
        rows.append({
            "model": who, "boards": len(both), "r": r, "r_lo": np.nanquantile(boot, 0.025),
            "r_hi": np.nanquantile(boot, 0.975), "r_p": (1 + (null >= r - 1e-12).sum()) / (args.n_boot + 1),
        })
    agreement = pd.DataFrame(rows)

    for name, table in [("accuracy", accuracy), ("boards", by_board), ("first", first_table), ("agreement", agreement)]:
        table.to_csv(OUT_DIR / f"sds_pairs_{name}.csv", index=False)
    # Full chat runs kept under a _test name, so they stay out of the tables above.
    chat_files = sorted(OUT_DIR.glob("sds_pairs_*-chat*_test.csv"))
    if chat_files:
        chat = pd.concat([pd.read_csv(f) for f in chat_files])
        chat["who"] = chat["model"]
        chat["seq"] = chat["board"] + "#" + chat["order"].astype(str)
        chat["board"] = chat["board"].map(lambda s: tuple(s.split("|")))
        chat["pair"] = chat["pair"].map(lambda s: tuple(s.split("|")) if isinstance(s, str) else ())
        chat = score(chat[cols])
        chat.assign(board=chat["board"].map("|".join)).groupby(["who", "board", "step"]).agg(
            answers=("right", "size"), right=("right", "mean"), repeated=("repeat", "mean"),
        ).reset_index().to_csv(OUT_DIR / "sds_pairs_chat_boards.csv", index=False)
    print("Right at each step\n", accuracy.pivot_table(index=["n_cards", "step"], columns="who", values="right").round(2).to_string())
    print("\nFeature matched on first, when on offer\n", first_table.pivot(index="feature", columns="who", values="chosen_first").reindex(FEATURES).round(2).to_string())
    print("\nSame first pair as children (0 = no relation)\n", agreement.round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--size", required=True)
    r.add_argument("--version", default="v1")
    r.add_argument("--device", default="auto")
    r.add_argument("--orders", type=int, default=2, help="Random card orders per board (10 in runs up to 2026-12-28)")
    r.add_argument("--max-boards", type=int, help="For a quick test")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--prompt", choices=("default", "clear", "norepeat", "notidentical", "game", "someway"), default="default")
    r.add_argument("--chat", action="store_true", help="Keep earlier SDS turns in the chat instead of restarting")
    r.add_argument("--chat-no-restate", action="store_true", help="On later chat turns, do not show or restate the cards")
    r.add_argument("--distinct", action="store_true", help="Block one card twice, as the children's game does")
    r.add_argument("--thinking-budget", type=int, help="Override the model config; added to the file name")
    r.add_argument("--max-new-tokens", type=int, help="Override the model config; added to the file name")
    r.add_argument("--dtype", help="Override the model config dtype")
    r.add_argument("--attn-implementation", dest="attn_implementation", help="Override attention implementation")
    r.add_argument("--output", type=Path, help="Write this CSV instead of the default analysis path")
    r.add_argument("--resume", action="store_true", help="Keep the boards already in the output CSV and run the rest")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_compare)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
