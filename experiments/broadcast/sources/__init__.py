"""Source adapters: each one reads something real and publishes broadcast events with a ref to it."""
import json
import threading
import urllib.request


class Source(threading.Thread):
    name = "source"
    interval = 2.0

    def __init__(self, hub):
        super().__init__(daemon=True, name=self.name)
        self.hub = hub
        self.stop = threading.Event()
        self.error = None

    def poll(self):           # one round; return nothing
        raise NotImplementedError

    def run(self):
        while not self.stop.is_set():
            try:
                self.poll()
                self.error = None
            except Exception as e:      # noqa: BLE001  a source that is down is simply not shown
                self.error = f"{type(e).__name__}: {e}"
            self.stop.wait(self.interval)


def get_json(url, timeout=5.0, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
