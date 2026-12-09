# Gaussian Elimination With and Without Partial Pivoting
This project compares Gaussian elimination with and without partial pivoting to study numerical accuracy and stability as the top-left matrix entry becomes smaller and smaller.

## Run
1. Install the required libraries:
   ```bash
   pip install numpy matplotlib
   ```
2. Run the program:
   ```bash
   python3 project.py
   ```
3. Select an input method:
   - **Option 1:** Enter a matrix manually in the terminal.
   - **Option 2:** Automatically read the matrix from `input.txt`.

## Program Does
1. Reads the input matrix and constructs the reference solution and right-hand side
2. Solves the system using Gaussian elimination with and without partial pivoting and NumPy's built-in solver
3. Calculates the relative solution error and normalized residual
4. Runs 16 test cases by gradually decreasing the top-left matrix entry
5. Displays the results and saves the comparison graph as

## Input
The input must be a square matrix of any positive size (2 × 2, 3 × 3, 4 × 4, etc., including 1 × 1).
We use square matrices because our project focuses on solving linear systems with a unique solution when the matrix is nonsingular. This allows us to fairly compare the numerical accuracy of both Gaussian elimination methods using the same reference solution.
