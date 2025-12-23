import time
import multiprocessing as mp
from data_loader import load_matrices_from_csv
from blocked_multiplication import multiply_matrix_pairs_blocked as blocked_multiply
from parallel_multiplication import parallel_matrix_multiply

def verify_results(results1, results2, tolerance=1e-10):
    '''
    Verify that two sets of results are the same
    results1, results2: lists of 4x4 matrices
    tolerance: maximum allowed difference
    Returns: True if results match, False otherwise
    '''
    if len(results1) != len(results2):
        print(f"[ERROR] Different number of results: {len(results1)} vs {len(results2)}")
        return False
    
    for i, (matrix1, matrix2) in enumerate(zip(results1, results2)):
        for row in range(4):
            for col in range(4):
                diff = abs(matrix1[row][col] - matrix2[row][col])
                if diff > tolerance:
                    print(f"[ERROR] Mismatch at result {i}, position [{row}][{col}]: {matrix1[row][col]} vs {matrix2[row][col]}")
                    return False
    
    return True

def run_performance_comparison(num_pairs=1000):
    '''
    Run performance comparison between different methods
    num_pairs: number of matrix pairs to test with
    '''
    print("[INFO] Matrix Multiplication Performance Comparison")
    print("[INFO] " + "=" * 50)
    print(f"[INFO] Testing with {num_pairs} matrix pairs")
    print(f"[INFO] Available CPU cores: {mp.cpu_count()}")
    print()
    
    # Load matrix pairs
    print("[INFO] Loading test data...")
    matrix_pairs = load_matrices_from_csv(max_pairs=num_pairs)

    # If no data was loaded, try to generate the dataset and reload
    if not matrix_pairs:
        print("[WARN] No matrix dataset found or failed to load.")
        print("[INFO] Attempting to generate dataset (this may take a while)...")
        try:
            from dataset_generator import generate_dataset

            generate_dataset(num_pairs)

            print("[INFO] Dataset generation finished. Reloading data...")
            matrix_pairs = load_matrices_from_csv(max_pairs=num_pairs)

            if not matrix_pairs:
                print("[ERROR] Still no data after generation. Aborting performance test.")
                return

        except Exception as e:
            print(f"[ERROR] Failed to generate dataset: {e}")
            return

    print(f"[INFO] Loaded {len(matrix_pairs)} matrix pairs")
    print()
    
    # Store results for verification
    all_results = {}
    all_times = {}
    
    # Test 1: Blocked Matrix Multiplication (Baseline)
    print("[INFO] 1. Testing Blocked Matrix Multiplication")
    print("[INFO] " + "-" * 40)
    try:
        results_blocked, time_blocked = blocked_multiply(matrix_pairs, block_size=2)
        all_results['blocked'] = results_blocked
        all_times['blocked'] = time_blocked
        print(f"[INFO] Blocked multiplication completed in {time_blocked:.4f} seconds")
    except Exception as e:
        print(f"[ERROR] Blocked multiplication failed: {e}")
        return
    
    print()
    
    # Test 2: Parallel Matrix Multiplication
    print("[INFO] 2. Testing Parallel Matrix Multiplication")
    print("[INFO] " + "-" * 40)
    
    # Test with different numbers of processes
    process_counts = [2, 4]
    max_cores = mp.cpu_count()
    if max_cores > 4 and max_cores not in process_counts:
        process_counts.append(max_cores)
    
    for num_processes in process_counts:
        if num_processes <= max_cores:
            try:
                print(f"[INFO] Testing with {num_processes} processes...")
                results_parallel, time_parallel = parallel_matrix_multiply(matrix_pairs, num_processes)
                
                # Verify results
                if verify_results(results_blocked, results_parallel):
                    speedup_vs_blocked = time_blocked / time_parallel
                    
                    print(f"[INFO] Parallel ({num_processes} proc) completed in {time_parallel:.4f} seconds")
                    print(f"[INFO] Results verified")
                    print(f"[INFO] Speedup vs Blocked: {speedup_vs_blocked:.2f}x")
                    
                    all_results[f'parallel_{num_processes}'] = results_parallel
                    all_times[f'parallel_{num_processes}'] = time_parallel
                else:
                    print("[ERROR] Results don't match blocked multiplication!")
                
            except Exception as e:
                print(f"[ERROR] Parallel multiplication ({num_processes} proc) failed: {e}")
            
            print()
    
    # Summary
    print("\n[INFO] Performance Summary")
    print("[INFO] " + "=" * 30)
    print(f"[INFO] {'Method':<20} {'Time (s)':<10} {'Speedup':<10}")
    print("[INFO] " + "-" * 40)
    
    baseline_time = all_times['blocked']
    
    for method, time_taken in all_times.items():
        speedup = baseline_time / time_taken
        print(f"[INFO] {method:<20} {time_taken:<10.4f} {speedup:<10.2f}x")
    
    # Calculate efficiency
    print("\n[INFO] Parallel Efficiency Analysis")
    print("[INFO] " + "-" * 30)
    serial_time = all_times['blocked']  # Use blocked as serial baseline
    
    for method, time_taken in all_times.items():
        if method.startswith('parallel_'):
            num_proc = int(method.split('_')[1])
            speedup = serial_time / time_taken
            efficiency = speedup / num_proc * 100
            print(f"[INFO] {method}: Speedup = {speedup:.2f}x, Efficiency = {efficiency:.1f}%")


if __name__ == '__main__':
    # Required on Windows to avoid recursive spawn of child processes
    # when using multiprocessing.Pool from a script.
    # mp.freeze_support() is a no-op on non-Windows platforms.
    mp.freeze_support()

    # Default quick run when invoked directly. Adjust num_pairs as needed.
    try:
        run_performance_comparison(num_pairs=200)
    except Exception as exc:
        print(f"[ERROR] Running run_performance_comparison failed: {exc}")