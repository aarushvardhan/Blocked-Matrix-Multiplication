import time
import multiprocessing as mp
from multiprocessing import Pool
import math

def blocked_matrix_multiply_single(matrix_a, matrix_b, block_size=2):
    '''
    Single blocked matrix multiplication (same as blocked_multiplication.py)
    '''
    # Create result matrix filled with zeros
    result = []
    for i in range(4):
        row = []
        for j in range(4):
            row.append(0.0)
        result.append(row)
    
    # Process matrix in blocks
    for block_i in range(0, 4, block_size):
        for block_j in range(0, 4, block_size):
            for block_k in range(0, 4, block_size):
                
                i_end = min(block_i + block_size, 4)
                j_end = min(block_j + block_size, 4)
                k_end = min(block_k + block_size, 4)
                
                for i in range(block_i, i_end):
                    for j in range(block_j, j_end):
                        for k in range(block_k, k_end):
                            result[i][j] += matrix_a[i][k] * matrix_b[k][j]
    
    return result

def multiply_matrix_batch(matrix_batch):
    '''
    Multiply a batch of matrix pairs (used by parallel processing)
    matrix_batch: list of (matrix_a, matrix_b) tuples
    Returns: list of result matrices
    '''
    results = []
    for matrix_a, matrix_b in matrix_batch:
        result = blocked_matrix_multiply_single(matrix_a, matrix_b)
        results.append(result)
    return results

def split_matrix_pairs(matrix_pairs, num_processes):
    '''
    Split matrix pairs into batches for parallel processing
    matrix_pairs: list of (matrix_a, matrix_b) tuples
    num_processes: number of parallel processes
    Returns: list of batches
    '''
    batch_size = math.ceil(len(matrix_pairs) / num_processes)
    batches = []
    
    for i in range(0, len(matrix_pairs), batch_size):
        batch = matrix_pairs[i:i + batch_size]
        batches.append(batch)
    
    return batches

def parallel_matrix_multiply(matrix_pairs, num_processes=None):
    '''
    Multiply matrix pairs using parallel processing
    matrix_pairs: list of (matrix_a, matrix_b) tuples
    num_processes: number of processes to use (None = auto-detect)
    Returns: list of result matrices and time taken
    '''
    if num_processes is None:
        num_processes = mp.cpu_count()
    
    print(f"[INFO] Starting parallel multiplication of {len(matrix_pairs)} matrix pairs...")
    print(f"[INFO] Using {num_processes} parallel processes")
    
    start_time = time.time()
    
    # Split work into batches
    batches = split_matrix_pairs(matrix_pairs, num_processes)
    print(f"[INFO] Split into {len(batches)} batches")
    
    # Process batches in parallel
    with Pool(processes=num_processes) as pool:
        batch_results = pool.map(multiply_matrix_batch, batches)
    
    # Combine results from all batches
    results = []
    for batch_result in batch_results:
        results.extend(batch_result)
    
    end_time = time.time()
    time_taken = end_time - start_time
    
    print(f"[INFO] Parallel multiplication completed!")
    print(f"[INFO] Time taken: {time_taken:.4f} seconds")
    print(f"[INFO] Average time per multiplication: {time_taken/len(matrix_pairs)*1000:.4f} ms")
    
    return results, time_taken

def test_parallel_scalability(matrix_pairs_sample):
    '''
    Test how performance scales with different number of processes
    '''
    print("[INFO] Testing Parallel Scalability")
    print("[INFO] " + "=" * 40)
    
    max_processes = mp.cpu_count()
    process_counts = [1, 2, 4]
    
    # Add max_processes if it's not already in the list and > 4
    if max_processes > 4 and max_processes not in process_counts:
        process_counts.append(max_processes)
    
    times = []
    
    for num_proc in process_counts:
        if num_proc <= max_processes:
            print(f"\n[INFO] Testing with {num_proc} process(es):")
            
            _, time_taken = parallel_matrix_multiply(matrix_pairs_sample, num_proc)
            times.append(time_taken)
            
            if len(times) > 1:
                speedup = times[0] / time_taken
                print(f"[INFO] Speedup vs 1 process: {speedup:.2f}x")
    
    return times

def print_matrix(matrix, name="Matrix"):
    '''Print a matrix in a nice format'''
    print(f"[INFO] {name}:")
    for row in matrix:
        formatted_row = [f"{x:6.2f}" for x in row]
        print(f"[INFO]   [{', '.join(formatted_row)}]")

def test_parallel_multiplication():
    '''Test the parallel multiplication with samples'''
    print("[INFO] Testing Parallel Matrix Multiplication")
    print("[INFO] " + "=" * 40)
    
    # Create sample matrix pairs
    matrix_pairs = []
    
    for i in range(100):  # Create 100 sample pairs
        matrix_a = [
            [1.0 + i*0.1, 2.0, 3.0, 4.0],
            [5.0, 6.0 + i*0.1, 7.0, 8.0],
            [9.0, 10.0, 11.0 + i*0.1, 12.0],
            [13.0, 14.0, 15.0, 16.0 + i*0.1]
        ]
        
        matrix_b = [
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0]
        ]
        
        matrix_pairs.append((matrix_a, matrix_b))
    
    print(f"[INFO] Created {len(matrix_pairs)} sample matrix pairs")
    
    # Test parallel multiplication
    results, time_taken = parallel_matrix_multiply(matrix_pairs, num_processes=2)
    
    print(f"\n[INFO] First result matrix:")
    print_matrix(results[0], "Result[0]")
    
    print(f"\n[INFO] Total results generated: {len(results)}")
    
    # Test scalability
    print("\n")
    test_parallel_scalability(matrix_pairs[:50])  # Use smaller sample for scalability test


if __name__ == '__main__':
    # Required on Windows to avoid recursive spawn of child processes
    # when using multiprocessing.Pool from a script.
    # mp.freeze_support() is a no-op on non-Windows platforms.
    mp.freeze_support()

    # Run a small smoke test when executed directly. This is safe and
    # demonstrates the parallel functionality without requiring external files.
    try:
        test_parallel_multiplication()
    except Exception as exc:
        print(f"[ERROR] Running test_parallel_multiplication failed: {exc}")