"""Contracts of the chess skill for the runtime: four script tools over chess_skill.py. They play the bot's own
games only; no tool analyses an outside position, so the skill cannot be used to cheat in someone else's game.

Origin community (written by us after the entity asked for it), permission games.play, which a person grants
with Policy.grant(). The skill only changes its own game files; posting moves and commentary to Discord is the
model's separate post_message call, so the community-facing action keeps its own permission."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from runtime import script_tool  # noqa: E402

SCRIPT = str(HERE / "chess_skill.py")
GID = {"type": "string", "pattern": r"^g\d{1,9}$", "description": "game id from chess_new_game"}
STYLE = {"type": "string", "description": "how the bot plays", "enum": ["pawns_and_traps", "trappy", "pawn_storm", "balanced"], "default": "pawns_and_traps"}


def obj(props, req):
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


def chess_tools(timeout_s=30.0, env=None):
    common = dict(tier="community", permissions=("games.play",), timeout_s=timeout_s, env=env, tags=("chess", "game", "play"))
    return [
        script_tool("chess_new_game", ["python3", SCRIPT, "new_game"],
                    description="Start a chess game against a member. You play in a style: pawns_and_traps "
                    "(pushes pawns and sets traps but still plays to win), trappy, pawn_storm or balanced. If the bot "
                    "is white it moves first.",
                    params=obj({"opponent": {"description": "the opponent's display name", "type": "string", "minLength": 1, "maxLength": 60},
                                "bot_colour": {"description": "colour the bot plays", "type": "string", "enum": ["white", "black", "random"], "default": "random"},
                                "style": STYLE, "channel": {"description": "channel the game is played in", "type": "string", "maxLength": 32}}, ["opponent"]),
                    returns="{bot_move?, game: {game_id, moves, board, opening, status, ...}}", effect="write",
                    idempotent=False, **common),
        script_tool("chess_move", ["python3", SCRIPT, "move"],
                    description="Play the opponent's move (SAN like Nf3 or e4, or UCI like g1f3); the bot answers. "
                    "Returns facts to comment on: how good the opponent's move was, whether it fell into a trap, the "
                    "bot's move and why (style reasons, traps it sets, expected line), the opening, the board.",
                    params=obj({"game_id": GID, "move": {"description": "the opponent's move in SAN (Nf3) or UCI (g1f3)", "type": "string", "minLength": 2, "maxLength": 8}},
                               ["game_id", "move"]),
                    returns="{opponent_move, bot_move, game, result}", effect="write", idempotent=False, **common),
        script_tool("chess_state", ["python3", SCRIPT, "state"], description="Show a chess game: moves, board, opening, status.",
                    params=obj({"game_id": GID}, ["game_id"]), returns="{game, result}", **common),
        script_tool("chess_resign", ["python3", SCRIPT, "resign"], description="Record that the opponent resigned.",
                    params=obj({"game_id": GID}, ["game_id"]), returns="{game, result}", effect="write", **common),
    ]
