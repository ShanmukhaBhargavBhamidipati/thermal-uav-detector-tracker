import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
from pathlib import Path

# Project paths

ROOT = Path(__file__).resolve().parent

REQUIREMENTS = ROOT / "requirements.txt"

WEIGHTS = ROOT / "weights" / "thermal_uav_26n.pt"


# Model download configuration

MODEL_URL = (
    "https://github.com/"
    "ShanmukhaBhargavBhamidipati/"
    "thermal-uav-detector-tracker/releases/download/"
    "v1.0.0/thermal_uav_26n.pt"
)

MODEL_SHA256 = "3baddb30c3bd5db60b8358a671202d7e1b7c9196207f58ed9cc201001eb621a7"

DOWNLOAD_TIMEOUT = 120

FILE_RETRY_ATTEMPTS = 10
FILE_RETRY_DELAY = 1.0


# PyTorch configuration

TORCH_VERSION = "2.15.0"
TORCHVISION_VERSION = "0.29.2"

CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu132"


def run_command(command):

    subprocess.run(
        [str(arg) for arg in command],
        cwd=ROOT,
        check=True,
    )


def check_python():

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            "Python 3.12 is required.\n"
            "Windows: py -3.12 run.py\n"
            "Linux: python3.12 run.py"
        )


def detect_nvidia_gpu():

    executable = shutil.which("nvidia-smi")

    if executable is None:
        return False

    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        gpu_names = result.stdout.strip()

        if gpu_names:
            print("[HARDWARE] NVIDIA GPU detected.")
            print(gpu_names)

            return True

    except (OSError, subprocess.SubprocessError):
        pass

    return False


def get_environment(backend):

    # Keep CPU and CUDA environments separate.

    environment = ROOT / (".venv_cuda" if backend == "cuda" else ".venv")

    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    marker = environment / ".setup_complete"

    return environment, python, marker


def create_environment(environment, python):

    if python.is_file():
        print("[OK] Virtual environment found.")
        return

    print("[SETUP] Creating virtual environment...")

    venv.EnvBuilder(with_pip=True).create(environment)


def setup_hash(backend):

    content = (
        REQUIREMENTS.read_bytes()
        + backend.encode()
        + TORCH_VERSION.encode()
        + TORCHVISION_VERSION.encode()
    )

    return hashlib.sha256(content).hexdigest()


def dependencies_available(python, backend):

    suffix = "cu132" if backend == "cuda" else "cpu"

    code = f"""
import torch
import torchvision
import ultralytics
import cv2
import numpy
import lap
import pandas

assert torch.__version__ == '{TORCH_VERSION}+{suffix}'
assert torchvision.__version__ == '{TORCHVISION_VERSION}+{suffix}'
"""

    result = subprocess.run(
        [str(python), "-c", code],
        check=False,
        capture_output=True,
    )

    return result.returncode == 0


def cuda_available(python, device=0):

    code = f"""
import torch

assert torch.cuda.is_available()

device = torch.device('cuda:{device}')

x = torch.ones((2, 2), device=device)
y = x @ x

torch.cuda.synchronize(device)

print(torch.cuda.get_device_name(device))
"""

    result = subprocess.run(
        [str(python), "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    return result.returncode == 0


def install_dependencies(backend):

    environment, python, marker = get_environment(backend)

    create_environment(environment, python)

    current_hash = setup_hash(backend)

    if marker.is_file():
        saved_hash = marker.read_text().strip()

        if saved_hash == current_hash and dependencies_available(python, backend):
            print("[OK] Dependencies installed.")
            return python

    print(f"[SETUP] Configuring {backend.upper()} environment...")

    run_command([python, "-m", "pip", "install", "--upgrade", "pip"])

    index = CUDA_INDEX if backend == "cuda" else CPU_INDEX

    suffix = "cu132" if backend == "cuda" else "cpu"

    run_command(
        [
            python,
            "-m",
            "pip",
            "install",
            "--timeout",
            "120",
            "--retries",
            "5",
            f"torch=={TORCH_VERSION}+{suffix}",
            f"torchvision=={TORCHVISION_VERSION}+{suffix}",
            "--index-url",
            index,
        ]
    )

    run_command([python, "-m", "pip", "install", "-r", REQUIREMENTS])

    run_command([python, "-m", "pip", "check"])

    if not dependencies_available(python, backend):
        raise RuntimeError("Dependency verification failed.")

    marker.write_text(current_hash)

    print("[OK] Dependencies installed successfully.")

    return python


def setup_backend(requested_device):

    if requested_device == "cpu":
        print("[HARDWARE] CPU explicitly requested.")

        return install_dependencies("cpu"), "cpu"

    if requested_device is not None and not requested_device.isdigit():
        raise RuntimeError("Use --device cpu or a GPU index such as 0.")

    gpu_detected = detect_nvidia_gpu()

    if gpu_detected:
        try:
            python = install_dependencies("cuda")

            gpu_index = int(requested_device) if requested_device is not None else 0

            if not cuda_available(python, gpu_index):
                raise RuntimeError("CUDA initialization failed.")

            print("[OK] CUDA execution verified.")

            return python, str(gpu_index)

        except (
            RuntimeError,
            OSError,
            subprocess.CalledProcessError,
        ) as error:
            if requested_device is not None:
                raise RuntimeError(f"Requested GPU unavailable: {error}") from error

            print(f"[WARNING] {error}")
            print("[FALLBACK] Switching to CPU.")

    elif requested_device is not None:
        raise RuntimeError("Requested GPU is unavailable.")

    print("[HARDWARE] CPU backend selected.")

    return install_dependencies("cpu"), "cpu"


def calculate_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def replace_with_retry(source, destination):
    """
    Rename a temporary file after all file handles are closed.

    Retry temporary permission or sharing violations that
    can occur on Windows during antivirus scanning.
    """

    for attempt in range(1, FILE_RETRY_ATTEMPTS + 1):
        try:
            source.replace(destination)
            return

        except PermissionError as error:
            if attempt == FILE_RETRY_ATTEMPTS:
                raise RuntimeError(
                    "Unable to finalize downloaded model. "
                    "The file may be locked by another process. "
                    "Close any applications accessing it and retry."
                ) from error

            print(
                f"[RETRY] Model file temporarily locked. "
                f"Attempt {attempt}/{FILE_RETRY_ATTEMPTS}."
            )

            time.sleep(FILE_RETRY_DELAY)


def cleanup_temporary_file(path):
    """
    Remove an incomplete download without hiding
    the original download error.
    """

    for attempt in range(1, FILE_RETRY_ATTEMPTS + 1):
        try:
            path.unlink(missing_ok=True)
            return

        except PermissionError:
            if attempt == FILE_RETRY_ATTEMPTS:
                print(f"[WARNING] Could not remove temporary file: {path}")

                return

            time.sleep(FILE_RETRY_DELAY)

        except OSError as error:
            print(f"[WARNING] Temporary file cleanup failed: {error}")

            return


def ensure_weights():

    # Reuse existing weights only if their checksum is valid.

    if WEIGHTS.is_file():
        if calculate_hash(WEIGHTS) == MODEL_SHA256:
            print("[OK] Model weights verified.")

            return

        raise RuntimeError(
            "Model checksum mismatch. Remove the invalid weights file and try again."
        )

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    temporary = None

    print("[DOWNLOAD] Downloading trained model...")

    try:
        # Create a unique temporary file in the weights directory.
        # This avoids collisions between separate downloads.

        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="thermal_uav_26n_",
            suffix=".pt.part",
            dir=WEIGHTS.parent,
            delete=False,
        ) as file:
            temporary = Path(file.name)

            with urllib.request.urlopen(
                MODEL_URL,
                timeout=DOWNLOAD_TIMEOUT,
            ) as response:
                shutil.copyfileobj(response, file)

        # IMPORTANT:
        # Both the network response and temporary file are now closed.

        print("[DOWNLOAD] Download complete.")

        print("[VERIFY] Checking model SHA-256...")

        actual_hash = calculate_hash(temporary)

        if actual_hash != MODEL_SHA256:
            raise RuntimeError(
                "Downloaded model failed integrity verification.\n"
                f"Expected: {MODEL_SHA256}\n"
                f"Actual:   {actual_hash}"
            )

        # Rename only after the file has been closed and verified.

        replace_with_retry(temporary, WEIGHTS)

        print("[OK] Model downloaded and verified.")

    finally:
        if temporary is not None:
            cleanup_temporary_file(temporary)


def main():

    check_python()

    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
    )

    parser.add_argument("--device", default=None)

    args, remaining = parser.parse_known_args()

    python, device = setup_backend(args.device)

    ensure_weights()

    print("\n[START] Thermal UAV Detector\n")

    run_command(
        [
            python,
            "-m",
            "src.cli",
            *remaining,
            "--device",
            device,
        ]
    )


if __name__ == "__main__":
    try:
        main()

    except (RuntimeError, OSError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)

        sys.exit(1)

    except subprocess.CalledProcessError as error:
        print(
            f"\n[ERROR] Command failed with exit code {error.returncode}.",
            file=sys.stderr,
        )

        sys.exit(error.returncode)

    except KeyboardInterrupt:
        print("\n[STOPPED] Operation cancelled.")

        sys.exit(130)