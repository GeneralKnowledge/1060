"""CPU tests for the shared layer and the workloads (no GPU needed).

Tests that need the labs or the (GPL, uncommitted) net skip unless these are set:
  GPULAB_CHESSLAB  chess lab's chesslab directory (nnuec/, e1b/)
  GPULAB_NET       Stockfish 18 small net nn-37f18f62d772.nnue
  GPULAB_POKERLAB  poker lab root (poker/, training/, results/c0_decisions.npz)
"""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gpulab import batching, device, profile, repro, sweep  # noqa: E402
from workloads import poker_hands  # noqa: E402

CL, NET, PL = (os.environ.get(k) for k in ("GPULAB_CHESSLAB", "GPULAB_NET", "GPULAB_POKERLAB"))
need_chess = pytest.mark.skipif(not (CL and NET), reason="GPULAB_CHESSLAB / GPULAB_NET not set")
need_poker = pytest.mark.skipif(not PL, reason="GPULAB_POKERLAB not set")
CPU = torch.device("cpu")


def test_pad_and_tile():
    a = batching.pad_rows([[1, 2], [3]], 4)
    assert a.tolist() == [[1, 2, -1, -1], [3, -1, -1, -1]]
    with pytest.raises(ValueError):
        batching.pad_rows([[1, 2, 3]], 2)
    t = batching.tile([np.arange(3)], 7)[0]
    assert t.tolist() == [0, 1, 2, 0, 1, 2, 0]


def test_staging_roundtrip_cpu():
    x = np.arange(12, dtype=np.int64).reshape(6, 2)
    st = batching.Staging([x], 8, CPU)
    (d,) = st.put([x[:5]])
    assert d.shape == (5, 2) and d.numpy().tolist() == x[:5].tolist()


def test_hash_and_timing():
    a = np.arange(10, dtype=np.int32)
    assert repro.array_hash(a) == repro.array_hash(torch.from_numpy(a))
    assert repro.array_hash(a) != repro.array_hash(a.astype(np.int64))
    t = profile.time_fn(lambda: sum(range(100)), CPU, warmup=1, repeats=3, min_seconds=0.001)
    assert t["median_s"] > 0 and t["p10_s"] <= t["p90_s"]


def test_deterministic_switches():
    device.deterministic(0)
    assert torch.backends.cuda.matmul.allow_tf32 is False
    fp = device.fingerprint(CPU)
    assert "torch" in fp and "cpu" in fp


# ---- poker: seven-card evaluator ---------------------------------------------------------------

def test_card_ids_match_phevaluator():
    from phevaluator.card import Card
    for r, rc in enumerate("23456789TJQKA"):
        for s, sc in enumerate("cdhs"):
            assert Card(rc + sc).id_ == r * 4 + s


def test_hand_key_order_isomorphic_with_phevaluator():
    from phevaluator.evaluator import _EVALUATORS
    ev7 = _EVALUATORS[7]
    h = poker_hands.random_hands(60000, 5)
    k = poker_hands.hand_key(torch.from_numpy(h)).numpy()
    r = np.array([ev7(*map(int, x)) for x in h])
    rec = poker_hands.order_isomorphic(k, r)
    assert rec["tie_mismatches"] == 0 and rec["order_violations"] == 0, rec


def test_hand_key_named_hands():
    c = lambda s: [("23456789TJQKA".index(x[0])) * 4 + "cdhs".index(x[1]) for x in s.split()]
    hands = ["As Ks Qs Js Ts 2c 3d",   # royal flush
             "5h 4h 3h 2h Ah Kc Kd",   # wheel straight flush
             "9c 9d 9h 9s Ac 2d 3h",   # quads
             "Kc Kd Kh 2c 2d 2h 3s",   # full house (double trips)
             "Ac 9c 7c 5c 3c Kd Qh",   # flush
             "Ac 2d 3h 4s 5c Kd Kh",   # wheel straight beats a pair
             "Ac Ad Kc Kd Qc Qd 2h",   # two pair, kicker from the third pair
             ]
        # strictly decreasing strength
    k = poker_hands.hand_key(torch.tensor([c(h) for h in hands])).tolist()
    assert k == sorted(k, reverse=True) and len(set(k)) == len(k)


@need_poker
def test_equity_exact_vs_lab_loop():
    eq = poker_hands.Equity(PL, spots=120, samples=24, seed=4)
    out = eq.build(CPU, "exact")(*[torch.from_numpy(a) for a in eq.inputs]).numpy()
    assert eq.compare("exact", [out], eq.reference(eq.inputs))["pass"]


@need_poker
def test_poker_policy_matches_lab_forward():
    from workloads.poker_policy import PokerPolicy
    wl = PokerPolicy(PL, os.path.join(PL, "training/checkpoints/ppo_s48.npz"), variants=("fp32", "pop16"))
    r = sweep.run(wl, CPU, [16], correctness_items=4096, min_seconds=0.001, repeats=1)
    assert all(v["correctness"]["pass"] for v in r["variants"].values())
    assert wl.golden()["bc_outputs_max_abs_prob"] == 0.0


# ---- chess -------------------------------------------------------------------------------------

def test_exact_path_refuses_unsafe_weights():
    from workloads.chess_nnue import BatchedNNUE, synthetic_tensors
    t = synthetic_tensors(128, 0, n_features=64)
    for s in range(8):
        t[f"s{s}.fc0.w"] = np.full((16, 128), 127, np.int8)
    t["ft.psq"] = np.full((64, 128), 30000, np.int16)
    t["ft.psq"][:] = 32000
    t["ft.psqt"] = np.full((64, 8), 2 ** 22, np.int32)
    with pytest.raises(ValueError):
        BatchedNNUE(t, exact=True)


@need_chess
def test_chess_exact_bit_identical_to_lab_smallnet():
    from workloads.chess_nnue import ChessNNUE
    wl = ChessNNUE(CL, net=NET, positions=1500, variants=("exact", "float32"))
    r = sweep.run(wl, CPU, [8], min_seconds=0.001, repeats=1)
    assert r["variants"]["exact"]["correctness"]["mismatches"] == 0
    assert r["variants"]["float32"]["correctness"]["pass"]


@need_chess
def test_search_dump_matches_engine_and_kernel_emulation(tmp_path):
    dump = os.path.join(HERE, "results", "search_evals_bench_d13.tsv.xz")
    subprocess.run([sys.executable, os.path.join(HERE, "pascal", "export_nnue.py"), "--chesslab", CL, "--net", NET,
                    "--search-dump", dump, "--positions", "3000", "--out", str(tmp_path)], check=True)
    exe = tmp_path / "nnue_emu"
    subprocess.run(["gcc", "-O2", "-Wall", "-o", str(exe), os.path.join(HERE, "pascal", "nnue_emu.c")], check=True)
    r = subprocess.run([str(exe), str(tmp_path / "weights.gnue"), str(tmp_path / "inputs.bin"),
                        str(tmp_path / "expected.bin")], capture_output=True, text=True)
    assert r.returncode == 0 and '"mismatches": 0' in r.stdout, r.stdout


def test_gate_a_sets_committed_and_consistent():
    import json
    sys.path.insert(0, os.path.join(HERE, "pascal"))
    import gnue
    meta = json.load(open(os.path.join(HERE, "results", "sets", "sets.json")))
    for name in ("real", "edge"):
        rec = gnue.read_records(os.path.join(HERE, "results", "sets", f"{name}_inputs.bin.xz"))
        exp = gnue.read_records(os.path.join(HERE, "results", "sets", f"{name}_expected.bin.xz"))
        assert rec.shape == (meta[name]["positions"], 66) and exp.shape == (meta[name]["positions"], 2)
        assert meta[name]["numpy_int64_vs_stockfish_mismatches"] == 0
        assert meta[name]["cpu_emulation_vs_stockfish"]["mismatches"] == 0
        assert set(np.unique(rec[:, 65])) <= set(range(8))


@need_chess
def test_edge_net_is_deterministic_and_matches_committed_sha():
    import json
    sys.path.insert(0, os.path.join(HERE, "pascal"))
    import gnue
    meta = json.load(open(os.path.join(HERE, "results", "sets", "sets.json")))
    _, net = gnue.load_net(CL, NET)
    import hashlib
    assert hashlib.sha256(gnue.gnue_bytes(net.t)).hexdigest() == meta["real"]["gnue_sha256"]
    assert hashlib.sha256(gnue.gnue_bytes(gnue.edge_tensors(net.t))).hexdigest() == meta["edge"]["gnue_sha256"]


def test_compare_reports_failed_gpu_runs_as_not_run(tmp_path):
    """A crashed GPU run leaves an empty or missing result file: the report must still be written."""
    empty = tmp_path / "gpu_empty.json"; empty.write_text("")
    pas = tmp_path / "nnue_empty.json"; pas.write_text("")
    md = tmp_path / "r.md"
    r = subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), "--cpu",
                        os.path.join(HERE, "results", "cpu_cloud4.json"), "--gpu", str(empty), str(tmp_path / "absent.json"),
                        "--pascal", str(pas), "--pascal-edge", str(tmp_path / "absent2.json"),
                        "--search", os.path.join(HERE, "results", "search_probe_cloudcpu.json"), "--md", str(md)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = md.read_text()
    assert "gpu_empty.json" in text and "absent.json" in text and "NOT RUN" in text
    assert "| FAIL |" not in text.split("## Gates")[1]


@need_chess
def test_packed_rows_emulation_matches_stockfish(tmp_path):
    """k_nnue_eval_pk's phases on CPU, reading the regenerated pk-c4 rows (i4 + packed i8 PSQT, column
    scales), reproduce Stockfish's committed outputs, and the regenerated files match the committed sha."""
    import json
    sys.path.insert(0, os.path.join(HERE, "pascal"))
    import gnue
    import gpk
    meta = json.load(open(os.path.join(HERE, "results", "sets", "packed_sets.json")))
    _, net = gnue.load_net(CL, NET)
    deploy, _ = gpk._lab(CL)
    tables, t2 = gpk.make_variant(net.t, "pk-c4", CL)
    g = tmp_path / "w.gnue"; p = tmp_path / "w.gpk"
    assert gnue.write_gnue(t2, str(g)) == meta["pk-c4"]["gnue_sha256"]
    b = gpk.write_gpk(tables, deploy); p.write_bytes(b)
    import hashlib
    assert hashlib.sha256(b).hexdigest() == meta["pk-c4"]["gpk_sha256"]
    rec = gnue.read_records(os.path.join(HERE, "results", "sets", "pk-c4_inputs.bin.xz"))[:3000]
    exp = gnue.read_records(os.path.join(HERE, "results", "sets", "pk-c4_expected.bin.xz"))[:3000]
    gnue.write_records(rec, str(tmp_path / "i.bin")); gnue.write_records(exp, str(tmp_path / "e.bin"))
    exe = tmp_path / "emu"
    subprocess.run(["gcc", "-O2", "-o", str(exe), os.path.join(HERE, "pascal", "nnue_emu.c"), "-lm"], check=True)
    out = subprocess.run([str(exe), str(g), str(tmp_path / "i.bin"), str(tmp_path / "e.bin"), str(p)],
                         capture_output=True, text=True).stdout
    assert '"mismatches": 0' in out and "k_nnue_eval_pk" in out


def test_selfplay_move_generator_perft(tmp_path):
    exe = tmp_path / "perft"
    subprocess.run(["gcc", "-O2", "-o", str(exe), os.path.join(HERE, "pascal", "perft.c")], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count(" OK ") == 6, r.stdout


@need_chess
def test_selfplay_cpu_records_match_committed_baseline(tmp_path):
    """The self-play game records are the cross-backend gate: same seed, same games -> same hash."""
    import json
    sys.path.insert(0, os.path.join(HERE, "pascal"))
    import gnue
    _, net = gnue.load_net(CL, NET)
    g = tmp_path / "w.gnue"; gnue.write_gnue(net.t, str(g))
    exe = tmp_path / "sp"
    subprocess.run(["gcc", "-O3", "-pthread", "-o", str(exe), os.path.join(HERE, "pascal", "selfplay.c"), "-lm"], check=True)
    want = {}
    for line in open(os.path.join(HERE, "results", "selfplay_cpu_cloud4.jsonl")):
        d = json.loads(line); want[(d["games"], d["steps"], d["seed"])] = d["record_hash"]
    for cohorts in ("1", "2"):
        r = subprocess.run([str(exe), str(g), "--", "1", "16", "64"], capture_output=True, text=True, check=True,
                           env=dict(os.environ, STEPS="200", THREADS="2", COHORTS=cohorts))
        for line in r.stdout.splitlines():
            d = json.loads(line)
            assert d["record_hash"] == want[(d["games"], d["steps"], d["seed"])], (cohorts, d)
