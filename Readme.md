Gaussian Elimination Project
1. Input n - size of a square matrix and the numbers in each row.
2. Create system Ax=b with a known answer so it can check the accuracy of each method.
3. Creates 16 test cases by shrinking the top-left entry and keeping all other entries the same.
4. Solves each test case using Gaussian elimination with and without partial pivoting. It also runs NumPy’s solver as a reference.
5. Measures how close each answer is to the known solution and how well it satisfies the equations.
6. Prints a comparison table for three selected cases and saves a graph of all 16 tests as pivoting_input_graph.png.