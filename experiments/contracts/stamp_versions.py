"""Keeps VERSIONS.json honest. Each contract's schema file and the fixture set are hashed; a schema whose bytes
changed while its version did not is refused, so every contract change is a deliberate version bump.

  python3 stamp_versions.py          check only (exit 1 on drift), as the tests do
  python3 stamp_versions.py --write  record new hashes; refuses a changed schema unless you bumped its version
                                     (edit "version" in VERSIONS.json and the schema title first)

Versions: MAJOR.MINOR. MINOR = a new optional field consumers may ignore. MAJOR = anything else (a new required
field, a new enum value, a changed meaning). Contracts are versioned independently of any application release."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VF = os.path.join(HERE, "VERSIONS.json")


def file_sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fixtures_sha(folder):
    """sha256 over 'relative/path\\n<bytes>\\n' for every fixture file in sorted path order (the Rust test does the same)."""
    h = hashlib.sha256()
    files = []
    for root, _, fs in os.walk(folder):
        files += [os.path.relpath(os.path.join(root, f), folder).replace(os.sep, "/") for f in fs if f.endswith(".json")]
    for rel in sorted(files):
        h.update(rel.encode() + b"\n")
        with open(os.path.join(folder, rel), "rb") as f:
            h.update(f.read())
        h.update(b"\n")
    return h.hexdigest()


def problems(v):
    out = []
    for name, c in v["contracts"].items():
        p = os.path.join(HERE, "schemas", f"{name}.schema.json")
        with open(p, encoding="utf-8") as f:
            title = json.load(f)["title"]
        if not title.startswith(f"{name}/{c['version']}:"):
            out.append(f"{name}: schema title says {title.split(':')[0]!r}, VERSIONS.json says {name}/{c['version']}")
        if file_sha(p) != c["sha256"]:
            out.append(f"{name}: schema changed without a version bump (or not stamped)")
    if fixtures_sha(os.path.join(HERE, "fixtures")) != v["fixtures_sha256"]:
        out.append("fixtures changed: run make_fixtures.py then stamp_versions.py --write")
    return out


def main():
    with open(VF, encoding="utf-8") as f:
        v = json.load(f)
    if "--write" not in sys.argv:
        p = problems(v)
        print("\n".join(p) if p else "VERSIONS.json matches schemas and fixtures")
        return 1 if p else 0
    for name, c in v["contracts"].items():
        p = os.path.join(HERE, "schemas", f"{name}.schema.json")
        new = file_sha(p)
        if new != c["sha256"]:
            if c.get("stamped_version") == c["version"]:
                sys.exit(f"{name}: schema changed but version is still {c['version']}: bump it first")
            c["sha256"], c["stamped_version"] = new, c["version"]
    v["fixtures_sha256"] = fixtures_sha(os.path.join(HERE, "fixtures"))
    with open(VF, "w", encoding="utf-8") as f:
        json.dump(v, f, indent=1, sort_keys=True)
        f.write("\n")
    print("stamped")


if __name__ == "__main__":
    sys.exit(main())
