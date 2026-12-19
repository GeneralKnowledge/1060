"""Render results/m2_leaderboards.json as markdown."""
import json
import sys


def main(path, out):
    r = json.load(open(path))
    L = ["# M2 leaderboards (cloud, E1-A frozen as baseline)\n",
         f"Each run: {r['hands_per_run']:,} hands (decks x 6 seat rotations). All numbers are all-in-adjusted "
         "bb/100 with 95% CIs over 6-hand blocks. Paired differences are against E1-A in the same slot on the "
         "same decks.\n",
         "## Population leaderboard (shown, never decisive)\n",
         "The six starting styles at one table, seed 1000.\n",
         "| Agent | bb/100 [95% CI] | VPIP | PFR | fold to bet |", "|---|---|---|---|---|"]
    for a in r["population"]["board"]:
        L.append(f"| {a['agent']} | {a['bb100_adj']:.1f} [{a['ci95'][0]:.1f}, {a['ci95'][1]:.1f}] | "
                 f"{a['vpip']:.2f} | {a['pfr']:.2f} | {a['fold_to_bet']:.2f} |")
    for key, title, note in [
        ("development", "Development leaderboard", "Candidate in slot 0 with the five frozen E1 opponents, seed 1001."),
        ("generalisation", "Generalisation leaderboard (decides promotion)",
         "Candidate in slot 0 at three held-out tables, seeds 500-502. H1: nit, maniac, limper, trapper, "
         "switcher. H2: river bluffer, overbettor, nit, limper, switcher. H3: maniac, trapper, river bluffer, "
         "overbettor, Aggressive (challenge).")]:
        rows = r[key]
        tabs = list(rows[0]["tables"])
        L += [f"\n## {title}\n", note + "\n",
              "| Agent | diff vs E1-A [95% CI] | " + " | ".join(f"{t} bb/100 (diff)" for t in tabs) + " |",
              "|---|---|" + "---|" * len(tabs)]
        for a in rows:
            cells = " | ".join(f"{a['tables'][t]['bb100_adj']:.0f} ({a['tables'][t]['diff_vs_e1a']:+.0f})" for t in tabs)
            L.append(f"| {a['agent']} | {a['diff_vs_e1a']:+.1f} [{a['diff_ci95'][0]:+.1f}, {a['diff_ci95'][1]:+.1f}] | {cells} |")
    L.append(f"\nRun time: {r['minutes']:.0f} min on 4 cloud cores.")
    open(out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
