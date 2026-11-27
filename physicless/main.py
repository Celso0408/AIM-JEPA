"""Train the controlled reduced-physics JEPA ablation on the V12 FEM dataset."""

from __future__ import annotations

import argparse
import ctypes
import contextlib
import multiprocessing
import datetime as dt
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from checkpointing import atomic_json_save, atomic_torch_save, load_torch_checkpoint

# ============================================================================
# CONTROLES EDITÁVEIS
# ============================================================================

# Modo usado quando --mode não é informado na linha de comando.
SELECTED_MODE = "QUICK"

@dataclass(frozen=True)
class ModePreset:
    per_family: int
    reference_nodes: int
    model_nodes: int
    validation_nodes: int
    hidden: int
    ae_epochs: int
    jepa_epochs: int
    supervised_epochs: int
    physics_epochs: int
    finetune_epochs: int
    refinement_train_steps: int
    refinement_inference_steps: int
    seeds: tuple[int, ...]

PRESETS = {
    "QUICK": ModePreset(3, 513, 129, 257, 32, 8, 1, 3, 1, 1, 1, 1, (7,)),
    "DEVELOPMENT": ModePreset(32, 513, 129, 257, 72, 24, 6, 18, 12, 8, 6, 8, (7, 17, 29)),
    "STANDARD": ModePreset(128, 1025, 257, 513, 128, 32, 24, 80, 40, 30, 3, 5, (7, 17, 29)),
    "FULL": ModePreset(192, 2049, 513, 1025, 160, 60, 30, 80, 40, 30, 5, 10, (7, 17, 29)),
}

# Processes for the numerical validation and dataset generation, and DataLoader workers.
CPU_WORKERS = max(1, int(os.environ.get("PSI_JEPA_CPU_WORKERS", os.cpu_count() or 1)))
DATALOADER_WORKERS = max(0, int(os.environ.get("PSI_JEPA_DATALOADER_WORKERS", "8")))

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_STAGE_DIR = PROJECT_DIR / "stages"
SHARED_STAGE_DIR = PROJECT_DIR.parent / "stages"
STAGE_PATHS = {
    "s00_bootstrap.py": LOCAL_STAGE_DIR / "s00_bootstrap.py",
    # Local copies: their generation loops run in parallel processes.
    "s01_physics.py": LOCAL_STAGE_DIR / "s01_physics.py",
    "s02_data.py": LOCAL_STAGE_DIR / "s02_data.py",
    "s03_models.py": LOCAL_STAGE_DIR / "s03_models.py",
    "s04_physicless.py": LOCAL_STAGE_DIR / "s04_physicless.py",
    "s05_training.py": LOCAL_STAGE_DIR / "s05_training.py",
    # Same observational latent diagnostic as the V12 run, executed from the shared stage.
    "s08_latent_diagnostics.py": SHARED_STAGE_DIR / "s08_latent_diagnostics.py",
    "s06_physicless.py": LOCAL_STAGE_DIR / "s06_physicless.py",
    "s07_physicless.py": LOCAL_STAGE_DIR / "s07_physicless.py",
}
STAGES = tuple(STAGE_PATHS)

class TeeStream:
    """Mirror a text stream to the terminal and to the execution log."""

    def __init__(self, terminal: TextIO, log: TextIO) -> None:
        self.terminal, self.log = terminal, log

    def write(self, text: str) -> int:
        written = self.terminal.write(text)
        # Some libraries (notably colorama on Windows) write an ANSI reset
        # from an atexit callback, after the pipeline log context has closed.
        # Keep the terminal usable and simply skip that late log write.
        if not self.log.closed:
            try:
                self.log.write(text)
                self.log.flush()
            except (OSError, ValueError):
                pass
        return written if isinstance(written, int) else len(text)

    def flush(self) -> None:
        self.terminal.flush()
        if not self.log.closed:
            try:
                self.log.flush()
            except (OSError, ValueError):
                pass

    def __getattr__(self, name: str):
        return getattr(self.terminal, name)

def limit_blas_threads(threads: int = 1) -> None:
    """Limit the OpenBLAS copies bundled with NumPy and SciPy (no threadpoolctl here)."""
    for library in (Path(numpy_lib) for numpy_lib in _loaded_blas_libraries()):
        try:
            handle = ctypes.CDLL(str(library))
        except OSError:
            continue
        for symbol in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                       "openblas_set_num_threads64_", "openblas_set_num_threads"):
            if hasattr(handle, symbol):
                getattr(handle, symbol)(ctypes.c_int(threads))
                break


def _loaded_blas_libraries() -> list[str]:
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = {line.split()[-1] for line in maps if "openblas" in line.lower() and line.rstrip().endswith(".so")}
    except OSError:
        return []
    return sorted(path for path in paths if path.startswith("/"))


def reset_child_signals() -> None:
    """Child processes must not run the pipeline's ledger-writing signal handler."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_DFL)


def _fork_child_init() -> None:
    reset_child_signals()
    limit_blas_threads(1)
    import torch
    torch.set_num_threads(1)


_FORK_TASK = None
_FORK_ITEMS: list[object] = []


def _fork_call(index: int) -> object:
    return _FORK_TASK(_FORK_ITEMS[index])


def fork_map(task, items, workers: int | None = None):
    """Ordered map over forked processes; yields results in input order.

    Stage functions live in the exec namespace and cannot be pickled by reference, so
    the task is inherited through fork and only items and results cross processes.
    """
    global _FORK_TASK, _FORK_ITEMS
    items = list(items)
    workers = min(CPU_WORKERS if workers is None else workers, len(items))
    if workers <= 1:
        for item in items:
            yield task(item)
        return
    _FORK_TASK, _FORK_ITEMS = task, items
    try:
        with multiprocessing.get_context("fork").Pool(workers, initializer=_fork_child_init) as pool:
            yield from pool.imap(_fork_call, range(len(items)), chunksize=1)
    finally:
        _FORK_TASK, _FORK_ITEMS = None, []


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()

def classify_failure(exc: BaseException) -> str:
    description = f"{type(exc).__name__}: {exc}".lower()
    if "outofmemory" in description or "out of memory" in description or "cannot allocate memory" in description:
        return "out_of_memory"
    if isinstance(exc, KeyboardInterrupt):
        return "keyboard_interrupt"
    if isinstance(exc, SystemExit):
        return "system_exit"
    return "execution_error"

def recover_stale_run(ledger_path: Path) -> None:
    """Record a prior run that ended before it could update its ledger."""
    if not ledger_path.exists():
        return
    try:
        import json
        previous = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if previous.get("status") != "running":
        return
    previous.update({
        "status": "aborted_external",
        "failure_type": "unclean_termination",
        "error": ("The process ended without recording an exception. Possible causes include "
                  "SIGKILL, operating-system/container OOM termination, host shutdown, or power loss."),
        "detected_at": utc_now(),
    })
    atomic_json_save(previous, ledger_path.with_name("pipeline_state_previous_aborted.json"))

def make_log_path(mode: str) -> Path:
    log_dir = PROJECT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return log_dir / f"run_{stamp}_{mode.lower()}_{os.getpid()}.log"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("QUICK", "DEVELOPMENT", "STANDARD", "FULL"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--restart", action="store_true", help="Ignore resumable training state.")
    parser.add_argument("--stop-after", choices=STAGES, help="Useful for validating one pipeline boundary.")
    return parser.parse_args()

def execute_stage(path: Path, namespace: dict[str, object]) -> None:
    source = path.read_text(encoding="utf-8")
    namespace["__file__"] = str(path)
    namespace["__name__"] = "__main__"
    exec(compile(source, str(path), "exec"), namespace)

def main() -> None:
    args = parse_args()
    selected_mode = args.mode or SELECTED_MODE
    if selected_mode not in PRESETS:
        raise ValueError(f"SELECTED_MODE deve ser um destes valores: {tuple(PRESETS)}")
    os.environ["PSI_JEPA_RUN_MODE"] = selected_mode
    if args.seed is not None:
        os.environ["PSI_JEPA_SEED"] = str(args.seed)
    os.environ.setdefault("PSI_JEPA_REUSE_NUMERICAL_CACHE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    os.environ["PSI_JEPA_RESTART"] = "1" if args.restart else "0"
    os.environ["PSI_JEPA_PROJECT_DIR"] = str(PROJECT_DIR)
    os.environ.setdefault("PSI_JEPA_CACHE_DIR", str(PROJECT_DIR.parent / "cache"))

    namespace: dict[str, object] = {
        "atomic_torch_save": atomic_torch_save,
        "load_torch_checkpoint": load_torch_checkpoint,
        "ModePreset": ModePreset,
        "PRESETS": PRESETS,
        "fork_map": fork_map,
        "reset_child_signals": reset_child_signals,
        "limit_blas_threads": limit_blas_threads,
        "CPU_WORKERS": CPU_WORKERS,
        "DATALOADER_WORKERS": DATALOADER_WORKERS,
    }
    ledger_path = PROJECT_DIR / "pipeline_state.json"
    recover_stale_run(ledger_path)
    log_path = make_log_path(selected_mode)
    started = time.monotonic()
    ledger: dict[str, object] = {
        "status": "running", "mode": selected_mode, "pid": os.getpid(),
        "started_at": utc_now(), "log_file": str(log_path), "stages": {},
    }
    atomic_json_save(ledger, ledger_path)
    old_handlers: dict[int, object] = {}

    def handle_signal(signum: int, _frame: object) -> None:
        name = signal.Signals(signum).name
        ledger.update({"status": "interrupted", "failure_type": "external_signal",
            "error": f"Received external signal {name} ({signum})", "finished_at": utc_now(),
            "seconds": time.monotonic() - started})
        atomic_json_save(ledger, ledger_path)
        print(f"\nPIPELINE INTERRUPTED BY {name} ({signum})", file=sys.stderr, flush=True)
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, handle_signal)

    stopped_early = False
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        with contextlib.redirect_stdout(TeeStream(sys.stdout, log_handle)), contextlib.redirect_stderr(TeeStream(sys.stderr, log_handle)):
            print(f"PIPELINE START | utc={ledger['started_at']} | mode={selected_mode} | pid={os.getpid()}")
            print(f"LOG FILE: {log_path}")
            try:
                for filename in STAGES:
                    stage_path = STAGE_PATHS[filename]
                    stage_started = time.monotonic()
                    ledger["stages"][filename] = {"status": "running", "started_at": utc_now(),
                        "source": str(stage_path)}
                    atomic_json_save(ledger, ledger_path)
                    print(f"\n=== Running {filename} | source={stage_path} ===", flush=True)
                    try:
                        execute_stage(stage_path, namespace)
                    except BaseException:
                        ledger["stages"][filename].update({"status": "failed",
                            "seconds": time.monotonic() - stage_started, "finished_at": utc_now()})
                        raise
                    ledger["stages"][filename].update({"status": "complete",
                        "seconds": time.monotonic() - stage_started, "finished_at": utc_now()})
                    print(f"=== Completed {filename} in {ledger['stages'][filename]['seconds']:.3f}s ===")
                    atomic_json_save(ledger, ledger_path)
                    if args.stop_after == filename:
                        stopped_early = True
                        break
            except BaseException as exc:
                signal_failure = ledger.get("failure_type") == "external_signal"
                ledger.update({"status": "interrupted" if signal_failure else "failed",
                    "failure_type": "external_signal" if signal_failure else classify_failure(exc),
                    "error": ledger.get("error") if signal_failure else f"{type(exc).__name__}: {exc}",
                    "finished_at": utc_now(), "seconds": time.monotonic() - started})
                atomic_json_save(ledger, ledger_path)
                print(f"\nPIPELINE FAILED | type={ledger['failure_type']} | elapsed={ledger['seconds']:.3f}s", file=sys.stderr)
                traceback.print_exc()
                raise
            else:
                ledger.update({"status": "stopped" if stopped_early else "complete",
                    "finished_at": utc_now(), "seconds": time.monotonic() - started})
                atomic_json_save(ledger, ledger_path)
                print(f"\nPIPELINE {str(ledger['status']).upper()} | elapsed={ledger['seconds']:.3f}s")
            finally:
                for signum, handler in old_handlers.items():
                    signal.signal(signum, handler)

if __name__ == "__main__":
    main()
