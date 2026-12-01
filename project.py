import matplotlib.pyplot as plt
import numpy as np


def gaussian_elimination(A, b, partial_pivoting=False):
    """Solve Ax = b using forward elimination and back substitution."""
    U = A.copy()
    rhs = b.copy()
    n = len(b)

    for k in range(n):
        if partial_pivoting:
            # Choose the largest absolute entry in the current column
            # among the rows that have not been eliminated.
            pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

        if U[k, k] == 0:
            raise np.linalg.LinAlgError(f"Zero pivot in column {k + 1}")

        for i in range(k + 1, n):
            multiplier = U[i, k] / U[k, k]
            U[i, k + 1:] -= multiplier * U[k, k + 1:]
            rhs[i] -= multiplier * rhs[k]
            U[i, k] = 0.0

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        known_terms = U[i, i + 1:] @ x[i + 1:]
        x[i] = (rhs[i] - known_terms) / U[i, i]

    return x


def read_matrix():
    while True:
        try:
            n = int(input("Matrix size n (for example, 3 for a 3x3 matrix): "))
            if n > 0:
                break
        except ValueError:
            pass
        print("Enter a positive whole number.")

    rows = []
    print(f"Enter {n} numbers per row, separated by spaces or commas.")

    while len(rows) < n:
        entries = input(f"Row {len(rows) + 1}: ")
        try:
            row = [float(value) for value in entries.replace(",", " ").split()]
        except ValueError:
            print("Enter valid numbers, such as 10, -2, or 1e-16.")
            continue

        if len(row) != n or not np.all(np.isfinite(row)):
            print(f"Enter exactly {n} finite numbers.")
            continue

        rows.append(row)

    return np.array(rows, dtype=float)


def compare_methods(label, A):
    n = A.shape[0]

    # Construct a system with a known reference solution.
    x_true = np.arange(1, n + 1, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        b = A @ x_true

    print(f"\n{label}")
    print("A =")
    print(A)
    if not np.all(np.isfinite(b)):
        print("Skipped: the computed right-hand side exceeds floating-point range.")
        return None

    pivot_row = int(np.argmax(np.abs(A[:, 0])))
    print(f"b = {b}")
    print(f"Reference solution = {x_true}")
    print(f"First pivot without pivoting = {A[0, 0]:.6g}")
    print(f"First pivot with partial pivoting = {A[pivot_row, 0]:.6g}")
    print(f"Partial pivoting chooses row {pivot_row + 1} for the first pivot.")

    solvers = {
        "Without pivoting": gaussian_elimination,
        "Partial pivoting": lambda A, b: gaussian_elimination(
            A, b, partial_pivoting=True
        ),
        "NumPy": np.linalg.solve,
    }

    print(f"\n{'Method':<18} {'Solution error':>15} {'Residual':>12}  Computed solution")
    print("-" * 72)
    results = {}

    for method, solve in solvers.items():
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                x = solve(A, b)
                if not np.all(np.isfinite(x)):
                    raise FloatingPointError("Nonfinite computed solution")

                error = np.linalg.norm(x - x_true, ord=np.inf)
                residual = np.linalg.norm(b - A @ x, ord=np.inf)
                if not np.isfinite(error) or not np.isfinite(residual):
                    raise FloatingPointError("Nonfinite error or residual")

        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            print(f"{method:<18} Failed ({exc})")
            results[method] = (np.nan, np.nan)
            continue

        results[method] = (error, residual)
        solution = np.array2string(x, precision=9)
        print(f"{method:<18} {error:15.3e} {residual:12.3e}  {solution}")

    return results


def save_plot(comparisons, filename):
    labels = [label for label, _ in comparisons]
    positions = np.arange(len(labels))

    fig, axes = plt.subplots(
        1, 2, figsize=(max(10, 1.3 * len(labels)), 4.5),
        constrained_layout=True,
    )

    methods = [
        ("Without pivoting", "o", "#B54708", -0.10),
        ("Partial pivoting", "s", "#175CD3", 0.10),
    ]
    panels = [
        ("Solution error", r"$\|\hat{x}-x_{\mathrm{true}}\|_\infty$"),
        ("Residual", r"$\|b-A\hat{x}\|_\infty$"),
    ]

    has_failures = False
    for metric_index, (ax, (title, ylabel)) in enumerate(zip(axes, panels)):
        for method, marker, color, offset in methods:
            values = np.array([
                results[method][metric_index] for _, results in comparisons
            ])
            valid = np.isfinite(values)
            ax.scatter(
                positions[valid] + offset, values[valid],
                marker=marker, color=color, s=65, label=method, zorder=3,
            )

            # Place failure labels near the top of the plot, outside the data scale.
            for position in positions[~valid]:
                has_failures = True
                ax.text(
                    position + offset, 0.95, "×",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="top", color=color, fontsize=14,
                )

        # Use a log-like scale while keeping computed zeros visible.
        ax.set_yscale("symlog", linthresh=1e-15)
        ax.set_ylim(bottom=-5e-16)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper left")

    title = "Gaussian Elimination With and Without Partial Pivoting"
    if has_failures:
        title += "\n× indicates a solver failure for that input"
    fig.suptitle(title)

    fig.savefig(filename, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {filename}")


def main():
    print("1. Run the presentation demo")
    print("2. Enter your own matrices")

    while True:
        choice = input("Choose 1 or 2: ").strip()
        if choice in {"1", "2"}:
            break
        print("Enter 1 or 2.")

    comparisons = []

    if choice == "1":
        cases = [
            ("2×2\nA[1,1] = 10", [[10, 10], [11, 12]]),
            ("2×2\nA[1,1] = 1e-16", [[1e-16, 10], [11, 12]]),
            ("3×3\nA[1,1] = 4", [[4, 1, 1], [1, 1, 0], [0, 1, 2]]),
            ("3×3\nA[1,1] = 1e-16", [[1e-16, 1, 1], [1, 1, 0], [0, 1, 2]]),
        ]

        for label, rows in cases:
            results = compare_methods(label, np.array(rows, dtype=float))
            if results is not None:
                comparisons.append((label, results))

        filename = "pivoting_demo.png"

    else:
        case_number = 1
        while True:
            A = read_matrix()
            n = A.shape[0]
            label = f"Input {case_number}\n{n}×{n}"
            results = compare_methods(label, A)
            if results is not None:
                comparisons.append((label, results))

            if input("\nCompare another matrix? (y/N): ").strip().lower() not in {"y", "yes"}:
                break
            case_number += 1

        filename = "pivoting_custom.png"

    if comparisons:
        save_plot(comparisons, filename)


if __name__ == "__main__":
    main()