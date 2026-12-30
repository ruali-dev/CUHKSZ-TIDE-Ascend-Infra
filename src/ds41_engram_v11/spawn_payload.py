"""Linux spawn transport for local WorkerProc state. Keep this module stdlib-only."""
from multiprocessing import context, reduction
import os
from time import monotonic_ns


class PayloadProcess(context.SpawnProcess):
    """Leave CPython's bootstrap, sentinels, FD passing and start order intact."""

    transport = "native"
    payload_bytes = 0
    executor_ns = 0
    use_memfd = True

    def run(self):
        # Already inside the individual spawned Worker. No thread in the
        # parent during spawn, and no I/O in __setstate__ or module imports.
        from .weight_io import start_early
        self.early_read = start_early(self._kwargs)
        try:
            return super().run()
        finally:
            if self.early_read is not None:
                self.early_read.stop.set()

    def start(self):
        self.spawn_ns = monotonic_ns()
        try:
            return super().start()
        finally:
            # Popen has passed the fd to the child or failed. Never keep a
            # parent copy around during the several-minute weight load.
            stream = vars(self).pop("_payload_stream", None)
            if stream is not None:
                stream.close()

    def __getstate__(self):
        if not self.use_memfd or context.get_spawning_popen() is None:
            return vars(self)
        try:
            fd = os.memfd_create("ds41-spawn", os.MFD_CLOEXEC)
        except (AttributeError, OSError):
            self.transport = "unavailable"
            return vars(self)
        try:
            stream = os.fdopen(fd, "w+b")
        except BaseException:
            os.close(fd)
            raise
        state = vars(self).copy()
        self._payload_stream = stream
        # Still inside set_spawning_popen. Standard reducers transfer locks,
        # ready/death pipes and shared handles to this same child exactly once.
        reduction.dump(state, stream)
        size = stream.tell()
        stream.seek(0)
        handle = reduction.DupFd(fd)
        self.payload_bytes = size
        self.transport = "memfd"
        return handle, size

    def __setstate__(self, state):
        begin = monotonic_ns()
        if isinstance(state, dict):
            vars(self).update(state)
        else:
            handle, size = state
            with os.fdopen(handle.detach(), "rb") as stream:
                if os.fstat(stream.fileno()).st_size != size:
                    raise RuntimeError("incomplete spawn payload")
                vars(self).update(reduction.ForkingPickler.loads(stream.read()))
            self.transport = "memfd"
            self.payload_bytes = size
        self.restore_ns = begin
        self.restored_ns = monotonic_ns()
