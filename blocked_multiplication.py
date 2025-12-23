import time

def blocked_matrix_multiply(matrix_a, matrix_b, block_size=2):
    '''
    Blocked matrix multiplication for better cache performance
    matrix_a: 4x4 matrix (list of lists)
    matrix_b: 4x4 matrix (list of lists)
    block_size: size of blocks (2 for 4x4 matrices works well)
    Returns: 4x4 result matrix
    '''
    # Create result matrix filled with zeros
    result = []
    for i in range(4):
        row = []
        for j in range(4):
            row.append(0.0)
        result.append(row)
    
    # Process matrix in blocks
    for block_i in range(0, 4, block_size):        # Block rows
        for block_j in range(0, 4, block_size):    # Block columns
            for block_k in range(0, 4, block_size):  # Block inner dimension
                
                # Calculate block boundaries (handle edge cases)
                i_end = min(block_i + block_size, 4)
                j_end = min(block_j + block_size, 4)
                k_end = min(block_k + block_size, 4)
                
                # Multiply current blocks
                for i in range(block_i, i_end):
                    for j in range(block_j, j_end):
                        for k in range(block_k, k_end):
                            result[i][j] += matrix_a[i][k] * matrix_b[k][j]
    
    return result

def multiply_matrix_pairs_blocked(matrix_pairs, block_size=2):
    '''
    Multiply multiple pairs of matrices using blocked method
    matrix_pairs: list of (matrix_a, matrix_b) tuples
    block_size: size of blocks for blocking
    Returns: list of result matrices and time taken
    '''
    print(f"[INFO] Starting blocked multiplication of {len(matrix_pairs)} matrix pairs...")
    print(f"[INFO] Using block size: {block_size}x{block_size}")
    
    start_time = time.time()
    results = []
    
    for i, (matrix_a, matrix_b) in enumerate(matrix_pairs):
        if i % 1000 == 0 and i > 0:
            print(f"[INFO] Processed {i} pairs...")
        
        result = blocked_matrix_multiply(matrix_a, matrix_b, block_size)
        results.append(result)
    
    end_time = time.time()
    time_taken = end_time - start_time
    
    print(f"[INFO] Blocked multiplication completed!")
    print(f"[INFO] Time taken: {time_taken:.4f} seconds")
    print(f"[INFO] Average time per multiplication: {time_taken/len(matrix_pairs)*1000:.4f} ms")
    
    return results, time_taken

def print_matrix(matrix, name="Matrix"):
    '''Print a matrix in a nice format'''
    print(f"[INFO] {name}:")
    for row in matrix:
        formatted_row = [f"{x:6.2f}" for x in row]
        print(f"[INFO]   [{', '.join(formatted_row)}]")

def compare_blocking_sizes(matrix_a, matrix_b):
    '''Test different block sizes to see performance impact'''
    print("[INFO] Comparing different block sizes:")
    print("[INFO] " + "-" * 40)
    
    block_sizes = [1, 2, 4]  # Different block sizes to test
    
    for block_size in block_sizes:
        print(f"\n[INFO] Testing block size: {block_size}x{block_size}")
        
        start_time = time.time()
        
        # Run multiplication multiple times for better timing
        for _ in range(1000):
            result = blocked_matrix_multiply(matrix_a, matrix_b, block_size)
        
        end_time = time.time()
        time_per_mult = (end_time - start_time) / 1000 * 1000  # Convert to ms
        
        print(f"[INFO] Average time per multiplication: {time_per_mult:.4f} ms")

def test_blocked_multiplication():
    '''Test the blocked multiplication with a sample'''
    print("[INFO] Testing Blocked Matrix Multiplication")
    print("[INFO] " + "=" * 40)
    
    # Create two sample 4x4 matrices
    matrix_a = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0]
    ]
    
    matrix_b = [
        [2.0, 0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0, 1.0],
        [1.0, 0.0, 2.0, 0.0],
        [0.0, 1.0, 0.0, 2.0]
    ]
    
    print_matrix(matrix_a, "Matrix A")
    print()
    print_matrix(matrix_b, "Matrix B")
    print()
    
    # Test with block size 2
    start_time = time.time()
    result = blocked_matrix_multiply(matrix_a, matrix_b, block_size=2)
    end_time = time.time()
    
    print_matrix(result, "Result (A × B) - Blocked")
    print(f"\n[INFO] Time taken: {(end_time - start_time)*1000:.4f} ms")
    
    print("\n")
    compare_blocking_sizes(matrix_a, matrix_b)