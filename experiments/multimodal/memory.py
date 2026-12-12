"""Long-term memory between turns: short facts, kept in a JSON file, recalled by word overlap.

After each turn the language model is asked (JSON-schema constrained, which bonsai serve.py enforces) for facts
worth keeping from the exchange: things the user said about themselves, things they asked to remember, and
what was seen in images. Recall puts the facts that share the most words with the new question, plus the newest
few, into the system prompt. No embedding model: one less specialist to schedule, and good enough to test.
"""
import json
import os
import re
import time

STOP = set("a an the and or but if of to in on at for with is are was were be been it this that these those i you "
           "me my your we our he she they them his her their what which who whom how when where why do does did "
           "can could would should will shall may might have has had not no yes so as by from about into than then "
           "there here please tell just also".split())


def words(t):
    return {w for w in re.findall(r"[a-z0-9']+", t.lower()) if w not in STOP and len(w) > 1}


def norm(t):
    return " ".join(re.findall(r"[a-z0-9']+", t.lower()))


EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
    "required": ["facts"],
}

EXTRACT_PROMPT = (
    "You maintain the long-term memory of a voice assistant. From the exchange below, list facts worth "
    "remembering for later conversations: what the user said about themselves, their plans or preferences, "
    "anything they asked to remember, and notable things seen in pictures they showed. Each fact is one short, "
    "self-contained sentence in the third person, starting with \"The user\" when it is about them. Only state what the "
    "exchange actually says; never invent names or details. Do not repeat facts already known. If there is nothing new, return an empty list.\n\n"
    "Already known:\n{known}\n\nExchange:\n{exchange}\n\nAnswer with JSON: {{\"facts\": [...]}}")


class Memory:
    def __init__(self, path, max_facts=200):
        self.path, self.max = path, max_facts
        self.facts = []
        if os.path.exists(path):
            with open(path) as f:
                self.facts = json.load(f)

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.facts, f, indent=1)
        os.replace(tmp, self.path)

    def add(self, text, turn, source="extract"):
        """Explicit requests ("please remember that") are kept word for word up to 4000 characters and are never
        reworded by a later near-duplicate; extracted facts are short sentences (300 characters at most)."""
        text = text.strip()
        if not text or len(text) > (4000 if source == "explicit" else 300):
            return False
        n = norm(text)
        for f in self.facts:
            if norm(f["text"]) == n:
                return False
            if source == "explicit" or f.get("source") == "explicit":
                continue
            a, b = words(f["text"]), words(text)
            if a and b and len(a & b) / len(a | b) > 0.8:   # near-duplicate: keep the newer wording
                f.update(text=text, turn=turn, t=time.time())
                return False
        self.facts.append({"text": text, "turn": turn, "source": source, "t": time.time()})
        self.facts = self.facts[-self.max:]
        return True

    def recall(self, query, k=6, recent=3):
        q = words(query)
        scored = sorted(((len(q & words(f["text"])), i) for i, f in enumerate(self.facts)), reverse=True)
        pick = [i for s, i in scored[:k] if s > 0]
        for i in range(max(0, len(self.facts) - recent), len(self.facts)):
            if i not in pick:
                pick.append(i)
        return [self.facts[i]["text"] for i in sorted(pick)]

    def extract(self, llm, exchange, turn):
        known = "\n".join("- " + f["text"] for f in self.facts[-15:]) or "(nothing yet)"
        msgs = [{"role": "user", "content": EXTRACT_PROMPT.format(known=known, exchange=exchange)}]
        out, tm = llm.chat(msgs, max_tokens=200, response_format={
            "type": "json_schema", "json_schema": {"name": "facts", "schema": EXTRACT_SCHEMA}})
        try:
            facts = json.loads(out).get("facts", [])
        except (ValueError, AttributeError):
            facts = []
        added = [f for f in facts if isinstance(f, str) and self.add(f, turn)]
        self.save()
        return added, tm
