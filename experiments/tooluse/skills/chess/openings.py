"""A small opening book for naming and explaining openings (SAN move sequences from the start position).
The longest matching prefix names the opening; 'idea' is one line the model can use in its commentary."""

OPENINGS = [
    ("King's Pawn Opening", "e4", "White takes the centre and opens lines for the queen and the light bishop."),
    ("Queen's Pawn Opening", "d4", "White takes the centre with the d-pawn, which the queen already protects."),
    ("English Opening", "c4", "A flank opening: White fights for d5 from the side."),
    ("Réti Opening", "Nf3", "A flexible start: the knight controls the centre without committing pawns."),
    ("Open Game", "e4 e5", "Both sides claim the centre with the king's pawn."),
    ("King's Knight Opening", "e4 e5 Nf3", "White attacks the e5 pawn at once."),
    ("Petrov's Defence", "e4 e5 Nf3 Nf6", "Black counter-attacks e4 instead of defending e5: solid and symmetrical."),
    ("Philidor Defence", "e4 e5 Nf3 d6", "Black defends e5 with a pawn: solid but a little passive."),
    ("Italian Game", "e4 e5 Nf3 Nc6 Bc4", "The bishop aims at f7, Black's weakest square."),
    ("Giuoco Piano", "e4 e5 Nf3 Nc6 Bc4 Bc5", "Both bishops eye the weak f-squares; quiet development."),
    ("Two Knights Defence", "e4 e5 Nf3 Nc6 Bc4 Nf6", "Black counter-attacks e4; sharp play follows."),
    ("Fried Liver Attack", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7", "White sacrifices a knight on f7 to drag the king out."),
    ("Blackburne Shilling Gambit", "e4 e5 Nf3 Nc6 Bc4 Nd4", "A trap: if White grabs e5 with the knight, Qg5 hits g2 and the game can end quickly."),
    ("Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5", "The bishop pressures the knight that defends e5."),
    ("Ruy Lopez, Morphy Defence", "e4 e5 Nf3 Nc6 Bb5 a6", "Black asks the bishop at once where it is going."),
    ("Ruy Lopez, Berlin Defence", "e4 e5 Nf3 Nc6 Bb5 Nf6", "The 'Berlin wall': very solid, often heads for an early endgame."),
    ("Scotch Game", "e4 e5 Nf3 Nc6 d4", "White opens the centre immediately."),
    ("Four Knights Game", "e4 e5 Nf3 Nc6 Nc3 Nf6", "All four knights out: classical, symmetrical development."),
    ("Vienna Game", "e4 e5 Nc3", "White prepares f4 with the knight already supporting e4."),
    ("King's Gambit", "e4 e5 f4", "White gives a pawn to open the f-file and take the centre."),
    ("Danish Gambit", "e4 e5 d4 exd4 c3", "White offers pawns for fast development and bishops aimed at the king."),
    ("Sicilian Defence", "e4 c5", "Black fights for d4 from the side: unbalanced, ambitious play."),
    ("Sicilian, Open", "e4 c5 Nf3 d6 d4", "White opens the centre; Black gets the half-open c-file."),
    ("Sicilian, Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "The most famous Sicilian: a6 keeps pieces off b5 and prepares queenside play."),
    ("Sicilian, Dragon", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6", "Black's bishop on g7 breathes fire down the long diagonal."),
    ("Sicilian, Alapin", "e4 c5 c3", "White prepares d4 to build a big centre."),
    ("French Defence", "e4 e6", "Black prepares d5 and accepts a cramped but solid position."),
    ("French, Advance", "e4 e6 d4 d5 e5", "White gains space; Black will attack the pawn chain from its base."),
    ("Caro-Kann Defence", "e4 c6", "Black prepares d5 while keeping the light bishop free."),
    ("Scandinavian Defence", "e4 d5", "Black challenges e4 at once; the queen comes out early."),
    ("Pirc Defence", "e4 d6", "Black lets White build a centre and plans to undermine it."),
    ("Alekhine's Defence", "e4 Nf6", "Black invites White's pawns forward to attack them later."),
    ("Owen's Defence", "e4 b6", "Black fianchettoes the queen's bishop against e4."),
    ("Queen's Gambit", "d4 d5 c4", "White offers the c-pawn to pull Black's centre pawn away."),
    ("Queen's Gambit Accepted", "d4 d5 c4 dxc4", "Black takes the pawn and gives up the centre for free development."),
    ("Queen's Gambit Declined", "d4 d5 c4 e6", "Black keeps the centre pawn: solid and classical."),
    ("Slav Defence", "d4 d5 c4 c6", "Black defends d5 with a pawn and keeps the light bishop free."),
    ("Albin Countergambit", "d4 d5 c4 e5", "A trap-rich gambit: careless play by White can end in Lasker's trap."),
    ("London System", "d4 d5 Bf4", "A set-up opening: bishop to f4, then e3, Nf3, c3."),
    ("London System", "d4 Nf6 Nf3 e6 Bf4", "A set-up opening: bishop to f4, then e3, c3."),
    ("Indian Defence", "d4 Nf6", "Black controls e4 with a piece rather than a pawn."),
    ("King's Indian Defence", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6", "Black lets White take the centre, then strikes back on the kingside."),
    ("Nimzo-Indian Defence", "d4 Nf6 c4 e6 Nc3 Bb4", "Black pins the knight and fights for e4."),
    ("Grünfeld Defence", "d4 Nf6 c4 g6 Nc3 d5", "Black invites a big white centre and attacks it with pieces."),
    ("Dutch Defence", "d4 f5", "Black grabs e4 with a pawn and plans a kingside attack."),
    ("Englund Gambit", "d4 e5", "A trappy gambit: after dxe5 Nc6 Nf3 Qe7 Bf4? Qb4+ wins a piece."),
]

TRAPS = {
    "Blackburne Shilling Gambit": "If the knight takes e5, Qg5 attacks the knight and g2; greed can lead to a quick mate.",
    "Fried Liver Attack": "Black's king is forced into the open; one slip and it is mated.",
    "Englund Gambit": "After dxe5 Nc6 Nf3 Qe7 Bf4? Qb4+ forks the king and the b2 pawn and wins a piece.",
    "Albin Countergambit": "Lasker's trap: after e3? Bb4+ Bd2 dxe3 Bxb4?? exf2+ and the pawn promotes to a knight.",
}


def name(san_moves):
    """(name, idea, trap note or None) of the longest book line the game starts with; None if out of book at once."""
    best = None
    for n, line, idea in OPENINGS:
        ms = line.split()
        if san_moves[:len(ms)] == ms and (best is None or len(ms) > best[0]):
            best = (len(ms), n, idea)
    if not best:
        return None
    return {"name": best[1], "idea": best[2], "book_moves": best[0], "in_book": best[0] == len(san_moves),
            "trap_note": TRAPS.get(best[1])}
