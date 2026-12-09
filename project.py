from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


'''
    Solve Ax = b using forward elimination and back substitution, with optional partial pivoting. The input matrix A is not modified.
'''
def gaussian_elimination(matrix, rightSide, pivot):
    upperMatrix = matrix.copy()
    rightSide = rightSide.copy()
    n = len(rightSide)

    for k in range(n):
        if pivot:
            pivot_row = k + np.argmax(np.abs(upperMatrix[k:, k]))
            if pivot_row != k:
                upperMatrix[[k, pivot_row]] = upperMatrix[[pivot_row, k]]
                rightSide[[k, pivot_row]] = rightSide[[pivot_row, k]]

        if upperMatrix[k, k] == 0:
            raise np.linalg.LinAlgError(f"zero pivot in column {k + 1}")

        for i in range(k + 1, n):
            multiplier = upperMatrix[i, k] / upperMatrix[k, k]
            upperMatrix[i, k + 1:] -= multiplier * upperMatrix[k, k + 1:]
            rightSide[i] -= multiplier * rightSide[k]
            upperMatrix[i, k] = 0

    sols = np.zeros(n)
    for i in range(n - 1, -1, -1):
        known = upperMatrix[i, i + 1:] @ sols[i + 1:]
        sols[i] = (rightSide[i] - known) / upperMatrix[i, i]

    return sols

'''
    Return relative solution errors and normwise backward errors for three methods of solving Ax = b, where b is constructed from the given matrix and reference solution. 
    The methods are Gaussian elimination without pivoting, Gaussian elimination with partial pivoting, and NumPy's built-in solver.

     Reference: GPT-6.2 Sol Model
'''
def compare(matrix, reference, print_table=True):
    methods = (("Without pivoting", lambda a, b: gaussian_elimination(a, b, False)), ("Partial pivoting", lambda a, b: gaussian_elimination(a, b, True)), ("NumPy", np.linalg.solve),)
    results = {}

    with np.errstate(over="ignore", invalid="ignore"):
        rightSide = matrix @ reference
    if not np.all(np.isfinite(rightSide)):
        print("Right-hand side exceeds floating-point range.")
        return {name: (np.nan, np.nan) for name, _ in methods}

    if print_table:
        print(f"b = {rightSide}")
        print(f"{'Method':<18} {'Relative error':>15} {'Normalized residual':>21}  Solution")

    for name, solve in methods:
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                solution = solve(matrix, rightSide)
                error = np.linalg.norm(solution - reference, np.inf)
                relative_error = error / np.linalg.norm(reference, np.inf)
                residual = np.linalg.norm(rightSide - matrix @ solution, np.inf)
                scale = (
                    np.linalg.norm(matrix, np.inf) * np.linalg.norm(solution, np.inf)
                    + np.linalg.norm(rightSide, np.inf)
                )
                if not np.isfinite(scale):
                    raise FloatingPointError("residual scale exceeds floating-point range")
                normalized_residual = residual / scale if scale else 0.0
                if not np.all(np.isfinite([relative_error, normalized_residual])):
                    raise FloatingPointError("nonfinite error or residual")
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            results[name] = (np.nan, np.nan)
            if print_table:
                print(f"{name:<18} Failed ({exc})")
            continue

        results[name] = (relative_error, normalized_residual)
        if print_table:
            values = np.array2string(solution, precision=9)
            print(f"{name:<18} {relative_error:15.3e} {normalized_residual:21.3e}  {values}")

    return results

'''
    Run the experiment of solving Ax = b for a user-provided matrix A, where b is constructed from A and a reference solution. 
    The experiment varies the top-left entry of A over a range of values to observe the effects on solution accuracy and residuals.

    Reference: GPT-6.2 Sol Model
'''
def run(matrix):
    reference = np.arange(1, len(matrix) + 1, dtype=float)
    original_input = matrix[0, 0]
    print(f"\nInput Matrix:\n{matrix}")
    print(f"Reference solution: {reference}")
    original_results = compare(matrix, reference)

    start = original_input
    if start == 0:
        start = np.max(np.abs(matrix[:, 0])) or 1.0
        print(f"Original entry is zero. The graph sweeps from {start:.3g} toward zero.")

    factors = 10.0 ** -np.arange(16)
    entries = start * factors
    trial = matrix.copy()
    comparisons = []
    for entry in entries:
        trial[0, 0] = entry
        comparisons.append(compare(trial, reference, print_table=False))

    examples = [(f"{original_input:.3g}\n entered", original_results)]
    examples.extend((f"{entries[i]:.3g}", comparisons[i]) for i in (7, 15))
    save_results(examples)

    styles = (("Without pivoting", "#B54708", "o-"), ("Partial pivoting", "#175CD3", "s--"), )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    for metric, (axis, title) in enumerate(
        zip(axes, ("Relative solution error", "Normalized residual"))
    ):
        series = {
            name: np.array([results[name][metric] for results in comparisons])
            for name, _, _ in styles
        }
        positives = [value for values in series.values() for value in values if value > 0]
        zero_baseline = min(positives, default=1e-15) / 10
        for name, color, style in styles:
            values = series[name]
            plotted = np.where(values == 0, zero_baseline, values)
            axis.plot(factors, plotted, style, color=color, label=name, markersize=4)

        axis.set_xscale("log")
        axis.invert_xaxis()
        axis.set_yscale("log")
        axis.set_xticks([1, 1e-4, 1e-8, 1e-12, 1e-15])
        axis.set_xlabel(f"Top-left entry as a fraction of {start:.3g}")
        axis.set_title(title)
        axis.axhline(zero_baseline, color="0.65", linewidth=0.8)
        axis.text(
            0.02, zero_baseline, "Computed zero",
            transform=axis.get_yaxis_transform(), va="bottom", fontsize=8,
        )
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper left")

    fig.suptitle("Gaussian Elimination as the Top-Left Entry Shrinks")
    output = Path("pivoting_input_graph.png").resolve()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"\nSaved {output}")

'''
    Save the results of the experiment in a table format.
'''
def save_results(examples):
    headers = [
        "Top-left entry",
        "Relative error - No Pivot", "Relative error - Partial",
        "Normalized residual - No Pivot", "Normalized residual - Partial",
    ]

    header_line = " | ".join(f"{header:>24}" for header in headers)
    print("\nGaussian Elimination Results")
    print(header_line)
    print("-" * len(header_line))

    for label, results in examples:
        without = results["Without pivoting"]
        with_pivot = results["Partial pivoting"]

        values = [without[0], with_pivot[0], without[1], with_pivot[1]]
        formatted_values = [ f"{value:.3e}" if np.isfinite(value) else "Failed" for value in values ]

        label = " ".join(label.splitlines())
        row = [label, *formatted_values]
        print(" | ".join(f"{value:>24}" for value in row))

'''
   User input for a square matrix input, ensuring valid dimensions and numeric entries.
'''
def read_matrix_input():
    while True:
        try:
            n = int(input("Matrix size n: "))
            if n >= 1:
                break
        except ValueError:
            pass
        print("Enter a positive whole number")

    rows = []
    while len(rows) < n:
        line = input(f"Row {len(rows) + 1} ({n} numbers): ")
        try:
            row = [float(value) for value in line.replace(",", " ").split()]
        except ValueError:
            print("Enter numbers separated by spaces or commas")
            continue
        if len(row) != n or not np.all(np.isfinite(row)):
            print(f"Enter exactly {n} whole numbers.")
            continue
        rows.append(row)
    return np.array(rows)

'''
    read_matrix_file - read and validate a square matrix from input.txt.
'''
def read_matrix_file():
    filename = Path(__file__).resolve().parent / "input.txt"
    try:
        matrix = np.loadtxt(filename, dtype=float, ndmin=2)

        if matrix.size == 0 or matrix.shape[0] != matrix.shape[1]:
            print("The matrix must be a non-empty square matrix.")
            return None

        if not np.all(np.isfinite(matrix)):
            print("The matrix must contain finite numbers.")
            return None

        return matrix

    except (OSError, ValueError) as exc:
        print(f"Unable to read {exc}")
        return None

    
'''
    select_input allow the user to choose between terminal and text file input.
'''
def select_input():
    print("\nGaussian Elimination Experiment")
    print("1. Enter matrix manually")
    print("2. Read matrix from a text file uses input.txt")

    while True:
        choice = input("Select 1 or 2: ").strip()
        if choice == "1":
            return read_matrix_input()
        elif choice == "2":
            return read_matrix_file()
        else:
            print("Wrong!! Please enter 1 or 2.")

if __name__ == "__main__":
    run(select_input())
