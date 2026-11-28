"""Keep notebook stages together when VS Code is attached to a CPU kernel."""

import atexit
import os
from pathlib import Path
from queue import Empty
import sys
import tempfile
from time import monotonic


GPU_KERNEL = "oa-clahe-research-gpu"


class _GpuSession:
    def __init__(self, project):
        from jupyter_client import KernelManager
        from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel

        try:
            KernelSpecManager().get_kernel_spec(GPU_KERNEL)
        except NoSuchKernel:
            raise RuntimeError(f"Kernel Jupyter {GPU_KERNEL} belum terdaftar. Lihat README.md.") from None

        self.temporary = tempfile.TemporaryDirectory(prefix="oa-gpu-session-")
        folder = Path(self.temporary.name)
        self.manager = KernelManager(kernel_name=GPU_KERNEL, connection_file=str(folder / "kernel.json"))
        self.client = None
        environment = {
            **os.environ,
            "IPYTHONDIR": str(folder / "ipython"),
            "MPLCONFIGDIR": str(folder / "matplotlib"),
        }
        try:
            self.manager.start_kernel(cwd=str(project), env=environment)
            self.client = self.manager.client()
            self.client.start_channels()
            self.client.wait_for_ready(timeout=60)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def close(self):
        atexit.unregister(self.close)
        if self.client is not None:
            self.client.stop_channels()
            self.client = None
        try:
            if self.manager.has_kernel:
                self.manager.shutdown_kernel(now=True)
        finally:
            self.temporary.cleanup()

    def execute(self, code, *, timeout=None):
        from IPython.display import display

        message_id = self.client.execute(code, allow_stdin=False)
        deadline = monotonic() + timeout if timeout is not None else None

        def next_message(receive):
            while True:
                if deadline is not None and monotonic() >= deadline:
                    raise TimeoutError("Kernel GPU melewati batas waktu penyiapan.")
                try:
                    message = receive(timeout=1)
                except Empty:
                    if not self.manager.is_alive():
                        raise RuntimeError("Proses kernel GPU berhenti saat menjalankan notebook.") from None
                    continue
                if message["parent_header"].get("msg_id") == message_id:
                    return message

        def forward(message):
            kind = message["header"]["msg_type"]
            content = message["content"]
            if kind == "stream":
                stream = sys.stderr if content["name"] == "stderr" else sys.stdout
                print(content["text"], end="", file=stream, flush=True)
            elif kind in {"display_data", "execute_result"}:
                display(content["data"], raw=True, metadata=content["metadata"])
            elif kind == "error":
                print("\n".join(content["traceback"]), file=sys.stderr, flush=True)

        try:
            while True:
                message = next_message(self.client.get_iopub_msg)
                if message["header"]["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
                    break
                forward(message)
            reply = next_message(self.client.get_shell_msg)
        except KeyboardInterrupt:
            self.manager.interrupt_kernel()
            raise
        result = reply["content"]
        if result["status"] != "ok":
            raise RuntimeError(result.get("evalue", "Eksekusi kernel GPU terhenti."))


def _local_cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except (ImportError, OSError, RuntimeError):
        return False


def _initialize(namespace, project, config, raw_paths, source):
    from IPython.display import Image, display
    from oa_experiment import (
        check_notebook_dependencies, describe_environment, effective_config,
        experiment_samples, prepare_experiment,
    )

    paths = {key: Path(value) if value is not None else None for key, value in raw_paths.items()}
    project = Path(project)
    mode = config["mode"]
    print(f"Interpreter eksperimen: {sys.executable}")
    check_notebook_dependencies(project, mode)
    if mode == "preview":
        device_note = "CPU (audit dan visual)"
    else:
        from oa_training import runtime_info

        backend = runtime_info(config)
        device_note = f"{backend['device']} ({backend['device_name']})"
    environment = describe_environment()
    print(f"Mode: {mode} | Perangkat: {device_note}")
    print(f"Dataset: {paths['dataset_root']}\nHasil: {paths['results_dir']}")
    print(environment)
    namespace.update(
        project=project, config=config, paths=paths, source=source, mode=mode, environment=environment,
        Image=Image, display=display, effective_config=effective_config,
        experiment_samples=experiment_samples, prepare_experiment=prepare_experiment,
    )


def initialize_stages(shell, project, config, paths, source):
    """Install the stage dispatcher for either this shell or the registered GPU kernel."""
    shell._oa_stages_ready = False
    previous = getattr(shell, "_oa_gpu_session", None)
    if previous is not None:
        previous.close()
    shell._oa_gpu_session = None

    raw_paths = {key: str(value) if value is not None else None for key, value in paths.items()}
    remote = config["mode"] != "preview" and config["device"] == "cuda" and not _local_cuda_available()
    if remote:
        print(f"Kernel tab: {sys.executable}")
        print("Konfigurasi meminta CUDA. Tahapan eksperimen dijalankan di kernel GPU RTX 3050.")
        gpu_session = _GpuSession(project)
        try:
            gpu_session.execute(
                "import sys\n"
                f"sys.path.insert(0, {str(project)!r})\n"
                "from oa_notebook import _initialize\n"
                f"_initialize(globals(), {str(project)!r}, {config!r}, {raw_paths!r}, {source!r})",
                timeout=60,
            )
        except BaseException:
            gpu_session.close()
            raise
        shell._oa_gpu_session = gpu_session
    else:
        _initialize(shell.user_ns, project, config, raw_paths, source)

    def run_stage(line, body):
        if not shell._oa_stages_ready:
            raise RuntimeError("Jalankan ulang konfigurasi pada bagian 01 sebelum melanjutkan.")
        if line.strip():
            raise ValueError("%%oa_stage menerima kode pada baris berikutnya.")
        if shell._oa_gpu_session is None:
            exec(compile(body, "<oa_stage>", "exec"), shell.user_ns)
        else:
            shell._oa_gpu_session.execute(body)

    shell.register_magic_function(run_stage, magic_kind="cell", magic_name="oa_stage")
    shell._oa_stages_ready = True
