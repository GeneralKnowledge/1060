"""Render results/sng/baselines.json as Markdown.

    python research/sng_report.py results/sng/baselines.json > results/sng/baselines.md
"""
import json
import sys


def ci(x):
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def main(path):
    d = json.load(open(path))
    print("# SNG baselines (frozen E1-A and SHARINGAN B-local)\n")
    print("Six entrants, 1500 chips, levels every 10 hands, payouts 50/30/20 of 6 buy-ins. Each block = one "
          "tournament played in all six seat rotations on the same cards; 95% intervals over blocks. "
          "Payout return = prize per buy-in (1.000 = break even). Dev seeds only.\n")
    for fname, fam in d["families"].items():
        print(f"## {fname} (seed {fam['seed']}, {fam['blocks']} blocks = {fam['blocks'] * 6} tournaments, "
              f"config {fam['config']})\n")
        for lname, r in fam["runs"].items():
            hpt = r["hands_per_tournament"]
            print(f"### {lname}\n")
            print(f"digest `{r['digest']}`, {hpt['mean']:.1f} hands per tournament (min {hpt['min']}, max "
                  f"{hpt['max']}), {r['seconds']:.0f} s\n")
            print("| Slot | Agent | Win rate | Avg finish | ITM | Payout return | 95% CI | bb/100 | all-in adj bb/100 |")
            print("|---|---|---|---|---|---|---|---|---|")
            for a in r["agents"]:
                print(f"| {a['slot']} | {a['name']} | {a['win_rate']:.3f} | {a['avg_finish']:.2f} | {a['itm_rate']:.3f} "
                      f"| {a['payout_return']:.3f} | [{a['payout_return_ci95'][0]:.3f}, {a['payout_return_ci95'][1]:.3f}] "
                      f"| {a['bb_per_100']:+.1f} | {a['allin_adj_bb_per_100']:+.1f} |")
            print()
            a = r["agents"][0]
            print(f"Slot 0 ({a['name']}) by stage: " + "; ".join(
                f"{st} {v['hands']} hands, {f(v['bb_per_100'], 1)} bb/100, equity {v['equity_per_tournament']:+.3f} "
                f"buy-ins/tournament {ci(v['equity_ci95'])}" for st, v in a["by_stage"].items()) + "\n")
            print(f"Slot 0 by own stack depth: " + "; ".join(
                f"{b} {v['hands']} hands {f(v['bb_per_100'], 1)} bb/100" for b, v in a["by_depth"].items()) + "\n")
        if "team" in fam:
            print("Team payout return (each agent's three copies together; the two add up to 2):\n")
            for k, v in fam["team"].items():
                print(f"- {k}: {v['payout_return']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
            print()
        if "paired_slot0" in fam:
            print("Paired, slot 0 (same seeds, seats and cards):\n")
            print("| Comparison | Payout return diff | 95% CI | Win rate diff | 95% CI | Avg finish diff | 95% CI |")
            print("|---|---|---|---|---|---|---|")
            for k, v in fam["paired_slot0"].items():
                print(f"| {k} | {v['payout_return']['diff']:+.3f} | {ci(v['payout_return']['ci95'])} "
                      f"| {v['win_rate']['diff']:+.3f} | {ci(v['win_rate']['ci95'])} "
                      f"| {v['avg_finish']['diff']:+.2f} | {ci(v['avg_finish']['ci95'])} |")
            print()


if __name__ == "__main__":
    main(sys.argv[1])
