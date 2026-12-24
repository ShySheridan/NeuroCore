"""Check that the regression tests reject one change at a time in a temporary build."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple


class Mutation(NamedTuple):
    name: str
    file: str
    pattern: str
    replacement: str
    test: str
    diagnostic: str


MNIST = "src/examples/mnist.c"
CASES = (
    Mutation("no_shuffle", MNIST,
             r"shuffle_indices\(split->indices,\s*split->count,\s*state\)",
             "shuffle_indices(split->indices, 1, state)", "mnist", "Потери"),
    Mutation("no_train_tail", MNIST, r"status = neuro_network_train_batch\(",
             r"if (batch->rows == split->full.rows) \g<0>", "mnist", "Потери"),
    Mutation("no_test_loss_tail", MNIST,
             r"total \+= \(double\)loss \* \(double\)batch->rows;(?=\s+correct \+=)",
             r"if (batch->rows == split->full.rows) \g<0>", "mnist", "Потери"),
    Mutation("constant_loss", MNIST, r"metrics\.loss,\s*metrics\.accuracy",
             "0.111111, metrics.accuracy", "mnist", "Потери"),
    Mutation("three_classes", MNIST, r"digit < NEURO_MNIST_CLASSES",
             "digit < 3", "mnist", "Ожидалось 66"),
    Mutation("backend", "src/core/matmul.c", r"neuro_matmul_default_backend\(\)",
             "NEURO_MATMUL_C", "matmul_route", "check failed"),
    Mutation("shuffle_first_64", "src/core/dataset.c", r"remaining = count;",
             "remaining = count > 64 ? 64 : count;", "dataset", "check failed"),
    Mutation("last_accuracy", MNIST, r"row < batch->rows;",
             "row + (batch->rows < 64) < batch->rows;", "mnist", "Ожидалось 67"),
    Mutation("exponent", MNIST, r"train loss %.6f", "train loss %.6fe+99",
             "mnist", "Неверная строка эпохи"),
    Mutation("or", "src/examples/xor.c", r"\{true,\s*true,\s*false\}",
             "{true, true, true}", "xor", "Ожидалось 1 XOR 1 = 0"),
    Mutation("profile_stdout", "src/examples/profile_report.c", r'fprintf\(stderr,\s*"Профиль',
             'fprintf(stdout, "Профиль', "mnist", "Неверная строка эпохи"),
    Mutation("no_workspace", "src/core/network.c", r"return update;",
             "workspace_destroy(&network->training); return update;", "workspace", "reuse:alloc"),
    Mutation("unshifted_weights", "src/core/dense.c", r"if \(categorical != NULL\)",
             "if (categorical != NULL && grad_inputs == NULL)", "gradient", "Ожидалось"),
    Mutation("rounded_gradient", "src/core/loss.c", r"(out\.non_target\[.*?\] = )gradient;",
             r"\1(float)gradient;", "gradient", "derivative < 0"),
    Mutation("lost_residual", "src/core/loss.c", r"const double low = other - \(high - value\);",
             "const double low = 0.0;", "loss", "check failed"),
    Mutation("subtract_one", "src/core/loss.c", r"-others \* scale",
             "((double)probabilities[target] - 1.0) * scale + 0.0 * others", "loss", "check failed"),
    Mutation("no_probabilities", "src/core/loss.c", r"neuro_normalize_logits\(out.values, logits, columns, &sum\);",
             "out.values[0] = 0.0f;", "gradient", "check failed"),
)
TARGETS = {"mnist": "neurocore_mnist", "xor": "neurocore_xor", "dataset": "test_dataset",
           "workspace": "test_workspace", "matmul_route": "test_matmul_route",
           "gradient": "test_gradient", "loss": "test_loss"}


def test(build, selection):
    return subprocess.run(["ctest", "--test-dir", build, "--no-tests=error", "--output-on-failure",
                           "-R", f"^({selection})$"], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)


def control(build):
    for name in TARGETS:
        result = test(build, name)
        if result.returncode:
            raise RuntimeError(f"Контрольный тест {name} упал.\n{result.stdout}")


def build_tests(build):
    # При нескольких изменениях за секунду make может сохранить объект предыдущего варианта.
    subprocess.run(["cmake", "--build", build, "--clean-first", "--parallel", "4", "--target", *TARGETS.values()],
                   check=True, stdout=subprocess.DEVNULL)


def run_case(source, build, case):
    path = source / case.file
    original = path.read_text(encoding="utf-8")
    changed, matches = re.subn(case.pattern, case.replacement, original)
    if matches != 1 or changed == original:
        raise ValueError(f"{case.name} — не удалось внести ровно одну замену в {case.file}")
    path.write_text(changed, encoding="utf-8")
    try:
        build_tests(build)
        result = test(build, case.test)
    finally:
        path.write_text(original, encoding="utf-8")
    if result.returncode == 0:
        raise RuntimeError(f"{case.name} — тест {case.test} не заметил ошибку")
    if case.diagnostic not in result.stdout:
        raise RuntimeError(f"{case.name} — неожиданный сбой\n{result.stdout}")
    if any(build.glob("mnist-*")):
        raise RuntimeError(f"{case.name} — каталог с данными не удалён после отказа")
    print(f"{case.name} detected ({case.test})", flush=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("python3 tests/check_mnist_mutations.py build-release")
    control(Path(sys.argv[1]).resolve())
    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "project"
        build = Path(work) / "build"
        source.mkdir()
        shutil.copyfile(project / "CMakeLists.txt", source / "CMakeLists.txt")
        for folder in ("src", "tests", "cmake", "scripts"):
            shutil.copytree(project / folder, source / folder)
        subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                        "-DNEUROCORE_ENABLE_PROFILING=ON"], check=True, stdout=subprocess.DEVNULL)
        build_tests(build)
        control(build)
        for case in CASES:
            run_case(source, build, case)


if __name__ == "__main__":
    main()
