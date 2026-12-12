"""Wire the resident to Entity Activity Scheduling (EAS thread, branch ek8nr5, experiments/eas/activity.py).

The resident decides what it wants (its jobs); EAS's ActivityManager applies its budgets and hands accepted
activities to a scheduler adapter. Here the adapter is the resident's own speaker lane (one request at a time, by
EAS priority then deadline); on the laptop it becomes the scheduler thread's serve.py requests. Cancellation goes
through EAS: Activity.cancel_if = Resident.stale_reason, checked before a request runs and before a post.
"""
import importlib.util


def load_activity_module(path):
    spec = importlib.util.spec_from_file_location("eas_activity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SpeakerLane:
    """Scheduler adapter for ActivityManager: submit / cancel / busy_share / interactive_waiting."""

    def __init__(self, res):
        self.res = res

    def submit(self, a, now):
        # the lane keeps the resident's order (answers > initiatives > background); EAS's class priorities matter
        # once several lanes share the GPU through the scheduler thread's step 3
        self.res.jobs.append(a.meta["job"])

    def cancel(self, a, now=None):
        j = a.meta.get("job")
        if j in self.res.jobs:
            self.res.jobs.remove(j)

    def busy_share(self, now):
        return 1.0 if self.res.inflight else 0.0

    def interactive_waiting(self):
        return any(j.meta.get("activity") is not None and j.meta["activity"].interactive for j in self.res.jobs)


def attach(res, activity_py, **manager_kw):
    mod = load_activity_module(activity_py)
    mgr = mod.ActivityManager(SpeakerLane(res), **manager_kw)
    res.eas = (mod, mgr)
    return mgr
