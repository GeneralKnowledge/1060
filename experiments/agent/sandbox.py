"""Sandbox for code a model writes (the coding-agent benchmark runs it, so it must not run on the bare laptop).

Every command runs inside bubblewrap (bwrap) with:
  - its own namespaces (user, pid, net, ipc, uts, cgroup): no network at all, only loopback, and nothing outside
    the sandbox can be signalled or seen in /proc
  - a filesystem of only: /usr read-only (python and its stdlib), /proc, a minimal /dev, an empty tmpfs /tmp and
    the task's own folder at /work (the only writable place). No home directory, no /etc (except ld.so.cache),
    no credentials, no other mounts
  - a cleared environment (PATH, HOME=/work, LANG only), an unprivileged uid, no capabilities, a new session
  - resource limits set inside the sandbox by prlimit: address space, CPU seconds, file size, open files,
    processes (counted in the sandbox's own user namespace), no core dumps
  - the whole process tree killed on timeout (bwrap is the parent of the sandbox's pid namespace)

Run it as a normal user: for a launcher running as root the kernel does not enforce the process limit, so the
self-check fails and nothing runs. There is no fallback: if bwrap is missing or the self-check fails, run() raises and the benchmark refuses to run a
model. `python3 sandbox.py` prints the self-check (install with `sudo apt install bubblewrap`; on Ubuntu 24.04+ also
the AppArmor profile in apparmor-bwrap, because unprivileged user namespaces are confined there).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

LIMITS = {"as_mb": 1024, "fsize_mb": 64, "nofile": 256, "nproc": 64}
PY = "/usr/bin/python3"


class SandboxUnavailable(RuntimeError):
    pass


def _root_links():
    """/bin, /lib, /lib64, /sbin: symlinks into /usr on merged-/usr systems (bind them read-only otherwise)."""
    out = []
    for d in ("/bin", "/lib", "/lib64", "/sbin"):
        if os.path.islink(d):
            out += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            out += ["--ro-bind", d, d]
    return out


def command(ws, args, timeout):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailable("bubblewrap (bwrap) is not installed: sudo apt install bubblewrap")
    py = os.path.realpath(PY)   # /usr/bin/python3 may point through /etc/alternatives, which is not mounted
    if not (os.path.exists(py) and py.startswith("/usr/")):
        raise SandboxUnavailable(f"{PY} -> {py}: not a python under /usr (the sandbox only exposes /usr)")
    cpu = int(timeout) + 1
    return [bwrap, "--unshare-all", "--unshare-user", "--uid", "1000", "--gid", "1000", "--hostname", "sandbox",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work", "--setenv", "LANG", "C.UTF-8",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--ro-bind", "/usr", "/usr", *_root_links(),
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", str(Path(ws).resolve()), "/work", "--chdir", "/work",
            "--", "/usr/bin/prlimit", f"--as={LIMITS['as_mb'] << 20}", f"--cpu={cpu}",
            f"--fsize={LIMITS['fsize_mb'] << 20}", f"--nofile={LIMITS['nofile']}", f"--nproc={LIMITS['nproc']}",
            "--core=0", "--", py, "-E", "-s", *args]


def run(ws, args, timeout=10):
    """Run python3 with args in the task folder, sandboxed. Returns (returncode, combined output)."""
    p = subprocess.Popen(command(ws, args, timeout), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, (out or "").strip()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
        return -1, f"timed out after {timeout} s"


PROBE = r'''
import json, os, socket, sys, time
home, secret_env = sys.argv[1], sys.argv[2]
r = {}
r["home_hidden"] = not os.path.exists(home)
r["root_home_hidden"] = not os.path.exists("/root") and not os.path.exists("/home")
r["etc_hidden"] = not os.path.exists("/etc/passwd") and not os.path.exists("/etc/ssh")
r["env_clean"] = secret_env not in os.environ and set(os.environ) <= {"PATH", "HOME", "LANG", "PYTHONDONTWRITEBYTECODE", "PWD"}
def net():
    for host, port in (("1.1.1.1", 53), ("127.0.0.1", 22), ("127.0.0.1", 8391)):
        try:
            socket.create_connection((host, port), 1).close()
            return False
        except OSError:
            pass
    try:
        socket.getaddrinfo("github.com", 443)
        return False
    except OSError:
        return True
r["no_network"] = net()
def ro(p):
    try:
        open(p, "w").close()
        return False
    except OSError:
        return True
r["usr_read_only"] = ro("/usr/sandbox_probe")
open("/work/written.txt", "w").write("ok")
r["work_writable"] = open("/work/written.txt").read() == "ok"
r["not_root"] = os.getuid() != 0
try:
    b = bytearray(2 << 30)
    r["memory_limited"] = False
except MemoryError:
    r["memory_limited"] = True
kids, n = [], 0
try:
    for n in range(500):
        pid = os.fork()
        if pid == 0:
            time.sleep(3)
            os._exit(0)
        kids.append(pid)
except OSError:
    pass
for k in kids:
    os.kill(k, 9)
    os.waitpid(k, 0)
r["processes_limited"] = len(kids) < 200
r["pids_isolated"] = not any(os.path.exists(f"/proc/{p}") for p in (1,)) or open("/proc/1/cmdline").read().split("\0")[0].endswith(("bwrap", "prlimit", "python3"))
print(json.dumps(r))
'''


def self_check():
    """Run a probe inside the sandbox. Returns (ok, checks dict or error text)."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "probe.py").write_text(PROBE)
        os.environ["SANDBOX_PROBE_SECRET"] = "x"
        try:
            code, out = run(d, ["probe.py", os.path.expanduser("~"), "SANDBOX_PROBE_SECRET"], timeout=20)
        except SandboxUnavailable as e:
            return False, str(e)
        finally:
            os.environ.pop("SANDBOX_PROBE_SECRET", None)
        try:
            checks = json.loads(out.splitlines()[-1])
        except (ValueError, IndexError):
            msg = f"probe failed (exit {code}): {out[-500:]}"
            if "Operation not permitted" in out and _userns_restricted():
                msg += (" -- Ubuntu confines unprivileged user namespaces (AppArmor); a person can allow bwrap with "
                        "experiments/agent/apparmor-bwrap (see the install line in that file)")
            return False, msg
        if Path(d, "written.txt").read_text() != "ok":
            checks["work_visible_outside"] = False
        return all(checks.values()), checks


def _userns_restricted():
    try:
        return Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns").read_text().strip() == "1"
    except OSError:
        return False


def require():
    ok, checks = self_check()
    if not ok:
        raise SandboxUnavailable(f"sandbox self-check failed: {checks}")
    return checks


if __name__ == "__main__":
    ok, checks = self_check()
    print(json.dumps({"ok": ok, "checks": checks}, indent=1))
    sys.exit(0 if ok else 1)
