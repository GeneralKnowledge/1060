"""Unit tests for the Memory Steward prototype: python3 -m unittest test_memory (from this directory)."""
import unittest

from memstore import Store
from steward import ContextBuilder, Policy, RuleExtractor, Session, Steward, validate


def seg(store, conv, turns):
    for r, t in turns:
        store.append(conv, r, t)
    return store.messages(conv)


class Boom(RuleExtractor):
    def extract(self, segment, known):
        raise RuntimeError("model went away")


class Liar(RuleExtractor):   # an extractor that invents a number and cites a message that is not in the segment
    def extract(self, segment, known):
        return {"items": [{"type": "result", "text": "decode is 99 tok/s", "conditions": "9B", "refs": [segment[0]["seq"]]},
                          {"type": "fact", "text": "the GPU is a GTX 1060", "refs": [999]}], "summary": "s"}


class T(unittest.TestCase):
    def test_archive_is_lossless_and_searchable(self):
        s = Store()
        seg(s, "c", [("user", "The block table bug was at line 404."), ("assistant", "Fixed.")])
        self.assertEqual(s.message("c", 1)["content"], "The block table bug was at line 404.")
        self.assertEqual(s.search_messages("c", "where was the block table bug"), [1])

    def test_failed_step_keeps_previous_version(self):
        s = Store()
        seg(s, "c", [("user", "Never download models."), ("assistant", "OK.")])
        self.assertEqual(Steward(s).step("c", 2), 1)
        s.append("c", "user", "Keep fp16 KV as the default.")
        self.assertIsNone(Steward(s, Boom()).step("c", 3))
        self.assertEqual(s.version("c"), (1, 2))   # still version 1, watermark 2
        self.assertEqual(len(s.items("c")), 1)

    def test_validation_rejects_invented_numbers_and_bad_refs_and_backfills(self):
        s = Store()
        msgs = seg(s, "c", [("user", "You must keep default paths identical."),
                            ("assistant", "Kernel-level gain was 37% but end-to-end only 4.1% on the 9B.")])
        items, rep = validate(Liar().extract(msgs, [])["items"], msgs, [])
        self.assertEqual(rep["rejected_numbers"], 1)
        self.assertEqual(rep["rejected_refs"], 1)
        kinds = sorted(i["type"] for i in items)
        self.assertEqual(kinds, ["constraint", "result"])   # both re-detected verbatim by the safety net
        res = [i for i in items if i["type"] == "result"][0]
        self.assertIn("end-to-end only 4.1%", res["conditions"])

    def test_decision_reversal_supersedes_and_versioned_view(self):
        s = Store()
        st = Steward(s)
        seg(s, "c", [("user", "We'll keep fp16 KV as the default until the quality tests finish."), ("assistant", "OK.")])
        v1 = st.step("c", 2)
        seg(s, "c", [("user", "Switch to 8-bit KV as the default instead of fp16 KV."), ("assistant", "OK.")])
        v2 = st.step("c", 4)
        now = [i["text"] for i in s.items("c") if i["type"] == "decision"]
        then = [i["text"] for i in s.items("c", version=v1) if i["type"] == "decision"]
        self.assertEqual(len(now), 1)
        self.assertIn("8-bit", now[0])
        self.assertIn("fp16", then[0])
        self.assertEqual([i["text"] for i in s.items("c", version=v2) if i["type"] == "decision"], now)

    def test_memory_block_is_deterministic(self):
        s = Store()
        seg(s, "c", [("user", "Never start runs over 30 minutes without asking."), ("assistant", "Decode was 61.4 tok/s on the 9B.")])
        v = Steward(s).step("c", 2)
        b = ContextBuilder(s)
        self.assertEqual(b.memory_block("c", v, 500)[0], b.memory_block("c", v, 500)[0])

    def test_session_prompt_only_grows_between_rebases(self):
        s = Store()
        sess = Session(s, "c", "sys", Policy(2048, reserve_gen=256), Steward(s, segment_tokens=200))
        prev, rebases = None, 0
        for i in range(80):
            sess.add("user", f"Run {i}: never touch the default path. Measured {i + 10} tok/s at step {i} on the 9B with 4 agents.")
            p = sess.prompt(tail_tokens=300)
            ev = sum(e["ev"] == "rebase" for e in sess.events)
            if prev is not None and ev == rebases:   # no rebase this turn: the old prompt is a prefix of the new one
                self.assertEqual(p[:len(prev)], prev)
            rebases = ev
            sess.add("assistant", "Noted, continuing with the next configuration as planned.")
            sess.background(300)
            prev = sess._render(sess.base)
        self.assertGreater(rebases, 1)
        self.assertLessEqual(sum(m["tokens"] for m in s.messages("c")), 10 ** 6)


if __name__ == "__main__":
    unittest.main()
