"""Pre-written lines for everything the bot says while playing chess (user, 2026-12-12: not generated on the fly).

The skill assembles a complete message from these lines and the move facts (`compose`), so every message is right
and readable with no model at all. The model's only job is flair: it may rephrase lightly and add one short aside
in its own voice, and the result is checked against the draft (see `accept_flair`); if the model drops a fact,
the draft is posted as is.

Variety without generation: each key has several lines, drawn from a shuffle bag (a line comes back only after all
the others for that key were used), the bag is remembered across games with the same opponent, and ordinary
comments are skipped at random so the bot does not narrate every move.

Slots: {move} our move, {x} a move it warns about, {their} their move, {better} their better move, {piece} {square} hunted piece,
{attacker} {target} {tsq} a threat, {opening} {idea}, {n} pieces taken, {name} opponent's name."""
import random
import re

LINES = {
    # the game
    "start_white": ["Right, {name}, let's play. I'll take white. {move} to start.",
                    "Game on, {name}! I'm white, so I'll begin: {move}.",
                    "You're on, {name}. White for me, and I open with {move}."],
    "start_black": ["Right, {name}, let's play. I'll take black. Your move.",
                    "Game on, {name}! You're white, so after you.",
                    "You're on, {name}. I've got black; show me what you've got."],
    "win": ["And that's mate. Good game, {name}!", "Checkmate. Thanks for the game, {name}; rematch whenever you like.",
            "That's the game! Well played up to the end, {name}."],
    "loss": ["Checkmate... you got me, {name}. Well played!", "Ouch. Mate. Fair and square, {name}; I want a rematch.",
             "You've done it, {name}. Good game!"],
    "draw": ["It's a draw. A hard-fought one, {name}.", "Nobody can win this now: draw. Good game, {name}."],
    "resigned": ["You resign? Good game, {name}. You fought well.", "Resignation accepted. Thanks for the game, {name}!"],

    # their move
    "their_best": ["{their}, the right move.", "{their}. Solid. I'd have played that too.", "{their}, good, you saw it."],
    "their_good": ["{their}, fair enough.", "{their}. Reasonable.", "{their}, okay, I see what you're doing.",
                   "{their}. Sensible.", "{their}, alright."],
    "their_inaccuracy": ["{their}? Hmm, {better} was a bit stronger.", "{their}, not the most precise; {better} was better.",
                         "{their}. I'd have gone {better}, but alright."],
    "their_mistake": ["{their}? That's a mistake. {better} was the move.", "Ooh, {their}. You'll regret that; {better} was needed.",
                      "{their}? I was hoping you'd play that. {better} was safer."],
    "their_blunder": ["{their}?? Oh no. That's a real blunder.", "{their}?? Did you mean that? {better} was the move.",
                      "{their}... thank you very much!"],
    "fell_into_trap": ["You walked right into my trap!", "And there's the trap I set. Gotcha!",
                       "That's exactly what I was hoping for. Trap sprung!"],

    # threats and defences
    "threat_check": ["Check from your {attacker}, so", "Your {attacker} gives check, so"],
    "threat_mate": ["You were threatening mate, so", "I saw the mate threat, so"],
    "threat_attack": ["Your {attacker} was eyeing my {target} on {tsq}, so", "I noticed your {attacker} going after my {target}, so",
                      "My {target} was in trouble from your {attacker}, so"],
    "def_takes": ["I'll just take the {attacker}: {move}.", "{move}, removing your {attacker}.", "{move}. Bye bye, {attacker}."],
    "def_moves": ["my {target} steps aside: {move}.", "{move}, my {target} gets out of the way.", "{move}; my {target} isn't staying there."],
    "def_defends": ["{move}, and my {target} is protected.", "{move} defends it.", "{move}. Covered."],
    "def_blocks": ["{move} blocks it.", "{move}, putting something in the way.", "I block with {move}."],
    "def_steps": ["{move}, the king steps away.", "my king walks: {move}."],
    "def_castles": ["{move}: king to safety.", "time to castle: {move}."],
    "def_counter": ["I answer with a counter-attack: {move}!", "{move}. Two can play at that game.", "{move}! Your turn to worry."],

    # our move
    "move_plain": ["I play {move}.", "{move}.", "My move: {move}.", "I'll go {move}.", "{move}, your turn.",
                   "Let's try {move}.", "{move}. Over to you.", "Hmm... {move}."],
    "move_pawn": ["{move}, another pawn forward. You know me.", "{move}. Pawns first, always.",
                  "{move}: my pawns are coming.", "{move}, pushing pawns like I promised."],
    "move_book": ["{move}, keeping to the {opening}.", "{move}, straight out of the {opening}.", "{move}: textbook {opening}."],
    "move_develop": ["{move}, getting my pieces out.", "{move}, developing.", "{move}; time to bring the pieces into play."],
    "move_castle": ["{move}. King safe, rook active.", "{move}, castling.", "{move}: tucking the king away."],
    "move_centre": ["{move}, taking the centre.", "{move}, claiming the middle of the board."],
    "move_trap": ["{move}. Careful now...", "{move}. Take your time with the next one.", "{move}, and I'd think twice before grabbing anything."],
    "tac_fork": ["{move}: a fork!", "{move} forks two of your pieces.", "{move}, hitting two things at once."],
    "tac_pin": ["{move}, pinning your {pinned}.", "{move}; your {pinned} can't move now.", "{move}: that {pinned} is stuck."],
    "tac_disc": ["{move}, with a discovered attack!", "{move} uncovers an attack.", "{move}. Look what just opened up."],
    "tac_double": ["{move}: double check!", "{move}, double check. Only the king can move."],
    "tac_sac": ["{move}! Yes, I'm giving you the {sac}. Take it if you dare.", "{move}, a sacrifice. Your move.",
                "{move}. The {sac} is a gift... or is it?"],
    "tac_mate": ["{move}#. Checkmate!", "{move}, and that's mate."],
    "take": ["{move}, taking your {taken}.", "{move}, and your {taken} is mine.", "{move}. Thank you for the {taken}."],

    # "don't play X" (user, 2026-12-12): X is their best reply, second best, or a random move (bluff); the
    # opponent cannot tell which, so all three use the same lines. After a trap, X is the bait.
    "warn": ["Whatever you do, don't play {x}.", "I really wouldn't play {x} if I were you.", "{x} would be a mistake. Just saying.",
             "Don't even think about {x}.", "If you play {x}, you'll regret it.", "Careful: {x} loses. Probably.",
             "A friendly tip: stay away from {x}.", "I'm hoping you don't see {x}... wait, forget I said that."],
    "warn_bait": ["Please don't play {x}.", "Go on, {x}. I dare you.", "Whatever you do, don't play {x}. Definitely not.",
                  "{x} looks tempting, doesn't it?", "I'd hate it if you played {x}. Really."],
    "warn_ignored_best": ["{their} anyway! Brave, and annoyingly correct.", "You played {their} anyway. Fine, it was actually good.",
                          "{their}, ignoring my advice. Good call, sadly.", "So you didn't trust me about {their}. Smart."],
    "warn_ignored_second": ["{their} despite my warning. Not bad, actually.", "{their}! You don't scare easily.",
                            "You went {their} anyway. It's playable, I'll give you that."],
    "warn_ignored_random": ["{their} anyway. Honestly, I was bluffing.", "You called my bluff with {their}.",
                            "{their}! Fine, it wasn't really a mistake. I just wanted to see what you'd do."],
    "warn_heeded_best": ["You stayed away from {x}. Good for me: that was your best move.",
                         "No {x}? Thank you. That was the one I was worried about."],
    "warn_heeded_random": ["No {x}, then. It was fine, by the way; I was bluffing.", "You listened about {x}. It was harmless. Ha!"],

    # the hunt
    "hunt_new": ["I've got my eye on your {piece}.", "Your {piece} on {square} looks lonely. I'm coming for it.",
                 "Mark my words: that {piece} is mine.", "Your {piece} won't last long."],
    "hunt_on": ["Still coming for that {piece}.", "Your {piece} still isn't safe.", "Don't forget about your {piece}...",
                "Tick tock for your {piece}."],
    "hunt_got": ["Told you I'd get the {piece}!", "And there's the {piece} I promised.", "{piece} collected, as announced.",
                 "Called it: the {piece} is mine."],
    "hunt_lost": ["Fine, your {piece} got away. For now.", "Okay, the {piece} escaped. I'll find something else.",
                  "Your {piece} lives to fight another day."],
    "taken_count": ["That's {n} pieces I've taken.", "{n} pieces in my pocket now.", "Count them: {n}."],

    # openings (first time a name is reached)
    "opening": ["We're in the {opening}: {idea}", "{opening}! {idea}", "Ah, the {opening}. {idea}"],
    "out_of_book": ["We're out of the opening book now; this is where it gets interesting.",
                    "That's the end of theory. Now we actually have to think."],
}


SAN_START = re.compile(r"(?:[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|O-O(?:-O)?)\b")


def pick(key, rng, used, **slots):
    """One line for a key from a shuffle bag: every line of the key is used once before any comes back, and the
    last one is never first in the next round. used: {key: [indices used this round]} (kept in the game)."""
    opts = LINES[key]
    bag = used.get(key)
    bag = [bag] if isinstance(bag, int) else list(bag or [])   # older games stored only the last index
    free = [i for i in range(len(opts)) if i not in bag]
    if not free:
        bag = bag[-1:]
        free = [i for i in range(len(opts)) if i not in bag] or [0]
    i = rng.choice(free)
    used[key] = bag + [i]
    return opts[i].format(**slots)


def compose(facts, game, rng=None):
    """A complete chat message from one chess_move / chess_new_game result. game: the saved game dict (keeps
    'said' state). Returns the draft text."""
    rng = rng or random.Random(f"{game['game_id']}:{len(game['uci'])}")
    used = game.setdefault("said", {})
    name = game.get("opponent") or "friend"
    parts = []
    res = facts.get("result")
    om, bm = facts.get("opponent_move"), facts.get("bot_move")
    if facts.get("kind") == "new_game":
        if game["bot_colour"] == "white" and bm:
            return pick("start_white", rng, used, name=name, move=bm["move"])
        return pick("start_black", rng, used, name=name)
    if om:
        q = om["quality"]
        better = om.get("better_was") or "something else"
        if q in ("best", "good") and rng.random() < 0.5:
            pass   # a human does not comment on every ordinary move
        else:
            parts.append(pick(f"their_{q}", rng, used, their=om["move"], better=better))
        if om.get("fell_into_trap"):
            parts.append(pick("fell_into_trap", rng, used))
        w = om.get("warning")
        if w and w["kind"] != "trap":   # a sprung bait is already "fell_into_trap"
            if w["played"]:
                parts.append(pick(f"warn_ignored_{w['kind']}", rng, used, their=om["move"]))
            elif w["kind"] in ("best", "random") and rng.random() < 0.35:   # owning up, now and then
                parts.append(pick(f"warn_heeded_{w['kind']}", rng, used, x=w["move"]))
    if bm:
        mv, reasons = bm["move"], bm.get("style_reasons") or []
        said_move = False
        th = bm.get("threat_parts")
        defence = next((r for r in reasons if r.startswith(("takes the attacking", "takes the checking", "moves the",
                                                            "defends the", "blocks the", "steps out", "castles to",
                                                            "counter-attacks"))), None)
        if th and defence:
            lead = pick(f"threat_{th['kind']}", rng, used, attacker=th["attacker"], target=th["target"], tsq=th["tsq"])
            key = ("def_takes" if defence.startswith("takes") else "def_moves" if defence.startswith("moves")
                   else "def_defends" if defence.startswith("defends") else "def_blocks" if defence.startswith("blocks")
                   else "def_steps" if defence.startswith("steps") else "def_castles" if defence.startswith("castles")
                   else "def_counter")
            parts.append(lead + " " + pick(key, rng, used, move=mv, attacker=th["attacker"], target=th["target"]))
            said_move = True
        tac = next((r for r in reasons if r.split(":")[0].split(" ")[0] in ("checkmate", "fork", "pin", "discovered", "double")
                    or r.endswith("sacrifice")), None)
        if not said_move and tac:
            if tac == "checkmate":
                parts.append(pick("tac_mate", rng, used, move=mv.rstrip("#")))
            elif tac.startswith("fork"):
                parts.append(pick("tac_fork", rng, used, move=mv))
            elif tac.startswith("pin"):
                parts.append(pick("tac_pin", rng, used, move=mv, pinned=tac.split("the ")[-1]))
            elif tac.startswith("discovered"):
                parts.append(pick("tac_disc", rng, used, move=mv))
            elif tac.startswith("double"):
                parts.append(pick("tac_double", rng, used, move=mv))
            else:
                parts.append(pick("tac_sac", rng, used, move=mv, sac=tac.split(" ")[0]))
            said_move = True
        if not said_move and bm.get("taken"):
            parts.append(pick("take", rng, used, move=mv, taken=bm["taken"]))
            said_move = True
        if not said_move:
            book = next((r[6:] for r in reasons if r.startswith("book: ")), None)
            key = ("move_trap" if "sets a trap" in reasons and rng.random() < 0.5 else
                   "move_book" if book else "move_castle" if "castles" in reasons else
                   "move_pawn" if "pawn move (style)" in reasons else "move_develop" if "develops a piece" in reasons
                   else "move_centre" if "takes the centre" in reasons else "move_plain")
            parts.append(pick(key, rng, used, move=mv, opening=book or ""))
            if key == "move_book":
                game["last_opening"] = book   # already named in this message
        plan = bm.get("plan")
        if plan:
            key = {"new": "hunt_new", "hunting": "hunt_on", "captured": "hunt_got", "gave_up": "hunt_lost"}[plan["status"]]
            if key != "hunt_on" or rng.random() < 0.4:   # don't nag every move
                parts.append(pick(key, rng, used, piece=plan["target"], square=plan["square"]))
            if plan["status"] == "captured" and plan.get("pieces_taken_so_far", 0) >= 3:
                parts.append(pick("taken_count", rng, used, n=plan["pieces_taken_so_far"]))
    w = (bm or {}).get("warning")
    if w and not res:
        parts.append(pick("warn_bait" if w["kind"] == "trap" else "warn", rng, used, x=w["move"]))
    op = facts.get("opening")
    if op and op.get("name") and op["name"] != game.get("last_opening") and op.get("in_book"):
        game["last_opening"] = op["name"]
        if len(parts) < 4:
            parts.append(pick("opening", rng, used, opening=op["name"], idea=op["idea"]))
    elif op and not op.get("in_book") and game.get("last_opening") and not game.get("out_of_book_said"):
        game["out_of_book_said"] = True
        if len(parts) < 3:
            parts.append(pick("out_of_book", rng, used))
    if res:
        key = ("win" if res == "bot wins" else "loss" if res == "opponent wins" else "resigned" if "resign" in res else "draw")
        parts.append(pick(key, rng, used, name=name))
    # capitalise sentence starts, but never a move (c5 must stay c5)
    return " ".join(p if not p or re.match(r"[a-hKQRBNO]", p) and SAN_START.match(p) else p[0].upper() + p[1:] for p in parts)


def accept_flair(draft, flair, moves, max_extra_words=25):
    """The model's version is used only if it keeps every move named in the draft, stays short, and adds no new
    moves (no invented chess). Otherwise the draft is posted unchanged."""
    if not flair or len(flair.split()) > len(draft.split()) + max_extra_words:
        return False
    san = re.compile(r"\b(?:[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|O-O(?:-O)?)\b")
    in_draft, in_flair = set(san.findall(draft)), set(san.findall(flair))
    return all(m.rstrip("+#") in {x.rstrip("+#") for x in in_flair} for m in moves) and in_flair <= in_draft | set(moves)
