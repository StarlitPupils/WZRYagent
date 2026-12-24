"""One owner thread for the exclusive state socket, never for RemoteMemory."""
import socket
import threading


class PairedStateWorker:
    def __init__(self, paired):
        self.paired = paired
        self.stopping = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='paired-state-capture', daemon=True)

    def _run(self):
        try:
            while not self.stopping.is_set():
                self.paired.capture_burst(8, period_ms=50)
                self.stopping.wait(.001)
        except Exception as error:
            self.error = error
            self.stopping.set()

    def __enter__(self):
        self.thread.start()
        return self

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=45)
        if self.thread.is_alive():
            # Wake a stuck socket read before the containing file handles close.
            try:
                self.paired.client.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.thread.join(timeout=10)
            raise RuntimeError('Paired state worker exceeded shutdown deadline')
        if self.error:
            raise RuntimeError('Paired state worker failed') from self.error

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type:
            try:
                self.stop()
            except RuntimeError:
                pass
        else:
            self.stop()
        return False
