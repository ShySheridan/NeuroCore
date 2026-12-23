"""Проверка выбора архитектуры и несовместимых флагов в отдельных сборках."""
from pathlib import Path
import platform
import subprocess
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
NO_SIMD = "-march=armv8-a+nosimd"
UNIVERSAL = "-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64"


def command(*args, expected_error=None):
    process = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if expected_error is None:
        success = process.returncode == 0
    else:
        success = process.returncode != 0 and expected_error in process.stdout
    if not success:
        raise RuntimeError(f"{args}\n{process.stdout}")
    return process.stdout


def configure(directory, *options, error=None):
    command("cmake", "-S", PROJECT, "-B", directory, *options, expected_error=error)
    print(directory.name, "rejected" if error else "configured", flush=True)


def check_matmul(directory, config, simd):
    command("cmake", "--build", directory, "--config", config, "--parallel", "4",
            "--target", "test_matmul_backends", "test_matmul_route", "test_bounds")
    output = command("ctest", "--test-dir", directory, "-C", config, "--no-tests=error",
                     "-R", "^(matmul_backends|matmul_route|bounds)$", "--output-on-failure")
    if ("Skipped" in output) == simd:
        raise RuntimeError(output)
    print(directory.name, config, "SIMD" if simd else "C", "passed", flush=True)


def check_arm64(root):
    configure(root / "universal", UNIVERSAL, "-DCMAKE_BUILD_TYPE=Release")
    check_matmul(root / "universal", "Release", True)
    configure(root / "multi", "-G", "Ninja Multi-Config", f"-DCMAKE_C_FLAGS_DEBUG={NO_SIMD}")
    check_matmul(root / "multi", "Debug", False)
    check_matmul(root / "multi", "Release", True)

    message = "ARM64 kernels unavailable"
    configure(root / "asm-flags", f"-DCMAKE_ASM_FLAGS={NO_SIMD}", error=message)
    configure(root / "multi-flags", "-G", "Ninja Multi-Config",
              f"-DCMAKE_ASM_FLAGS_RELEASE={NO_SIMD}", error=message)
    for backend in ("NEON", "ARM64_ASM"):
        selected = f"-DNEUROCORE_MATMUL_BACKEND={backend}"
        configure(root / f"{backend}-universal", selected, UNIVERSAL, error=message)
        configure(root / f"{backend}-global", selected, f"-DCMAKE_C_FLAGS={NO_SIMD}", error=message)
        configure(root / f"{backend}-release", selected, "-DCMAKE_BUILD_TYPE=Release",
                  f"-DCMAKE_C_FLAGS_RELEASE={NO_SIMD}", error=message)


def main():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        configure(root / "c99", "-DCMAKE_C_STANDARD=99", error="NeuroCore requires C11")
        configure(root / "unknown", "-DNEUROCORE_MATMUL_BACKEND=UNKNOWN",
                  error="NEUROCORE_MATMUL_BACKEND must be")
        for flag in ("-ffast-math", "-ffinite-math-only"):
            build = root / flag
            configure(build, f"-DCMAKE_C_FLAGS={flag}")
            command("cmake", "--build", build, "--target", "neurocore",
                    expected_error="NeuroCore requires finite-value checks")
            print(flag, "rejected")
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            check_arm64(root)


if __name__ == "__main__":
    main()
