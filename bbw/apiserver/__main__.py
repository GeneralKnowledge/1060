"""python -m apiserver serve [--host H --port P] | grant-editor <user_id> | revoke-editor <user_id> | users"""
import argparse

from .app import Settings, create_app
from .store import Store


def main():
    ap = argparse.ArgumentParser(prog="apiserver")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8077)
    for name in ("grant-editor", "revoke-editor"):
        sub.add_parser(name).add_argument("user_id")
    sub.add_parser("users")
    a = ap.parse_args()
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run(create_app(), host=a.host, port=a.port)
        return
    store = Store(Settings().db)
    if a.cmd == "users":
        for u in store.q("SELECT id, display_name, role, created_at FROM users ORDER BY created_at"):
            print(u["id"], u["role"], u["display_name"] or "", u["created_at"])
    else:
        if not store.one("SELECT id FROM users WHERE id=?", a.user_id):
            raise SystemExit(f"no user {a.user_id}")
        store.set_role(a.user_id, "editor" if a.cmd == "grant-editor" else "reader")
        print("ok")


if __name__ == "__main__":
    main()
