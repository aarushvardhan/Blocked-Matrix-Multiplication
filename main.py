import os

def print_header():
    print("[INFO] " + "=" * 60)
    print("[INFO]   MATRIX MULTIPLICATION WITH HARDWARE-INSPIRED OPTIMIZATIONS")
    print("[INFO] " + "=" * 60)
    print("[INFO]   Question 4: Blocked Matrix Multiplication with OpenMP")
    print("[INFO]   Features:")
    print("[INFO]   • Cache-friendly blocked matrix multiplication")
    print("[INFO]   • Parallel processing using multiprocessing")
    print("[INFO]   • Performance comparison and analysis")
    print("[INFO] " + "=" * 60)
    print()

def check_dataset():
    '''Check if dataset exists, create if it doesn't'''
    dataset_file = 'matrix_dataset.csv'
    
    if os.path.exists(dataset_file):
        print(f"[INFO] Dataset file '{dataset_file}' found")
        return True
    else:
        print(f"[INFO] Dataset file '{dataset_file}' not found")
        print("[INFO] Creating dataset now...")
        
        try:
            from dataset_generator import generate_dataset
            generate_dataset(20000)
            print("[INFO] Dataset created successfully")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to create dataset: {e}")
            return False

def run_performance_analysis():
    
    print("[INFO] Performance Analysis")
    print("[INFO] " + "-" * 30)
    
    try:
        from performance_test import run_performance_comparison
        
        print("[INFO] Choose test size for performance analysis:")
        print("[INFO] 1. Quick test (100 matrix pairs)")
        print("[INFO] 2. Medium test (1000 matrix pairs)")
        print("[INFO] 3. Large test (5000 matrix pairs)")
        print("[INFO] 4. Full test (20000 matrix pairs)")
        
        while True:
            choice = input("Enter choice (1-4): ").strip()
            
            if choice == '1':
                run_performance_comparison(100)
                break
            elif choice == '2':
                run_performance_comparison(1000)
                break
            elif choice == '3':
                run_performance_comparison(5000)
                break
            elif choice == '4':
                run_performance_comparison(20000)
                break
            else:
                print("[ERROR] Invalid choice! Please enter 1, 2, 3, or 4.")
        
    except Exception as e:
        print(f"[ERROR] {e}")

def show_implementation_details():
    print("[INFO] Implementation Details")
    print("[INFO] " + "-" * 30)
    print()
    
    print("[INFO] 1. SIMPLE MATRIX MULTIPLICATION")
    print("[INFO]    • Standard three-nested-loop algorithm")
    print("[INFO]    • Time complexity: O(n³)")
    print("[INFO]    • No optimizations")
    print()
    
    print("[INFO] 2. BLOCKED MATRIX MULTIPLICATION")
    print("[INFO]    • Divides matrices into smaller blocks")
    print("[INFO]    • Same O(n³/b) where b is the block size")
    print("[INFO]    • Block size: 2x2 for 4x4 matrices")
    print()
    
    print("[INFO] 3. PARALLEL BLOCKED MULTIPLICATION")
    print("[INFO]    • Uses Python multiprocessing module")
    print("[INFO]    • Equivalent to OpenMP parallelization")
    print("[INFO]    • Distributes work across multiple CPU cores")
    print("[INFO]    • Combines blocking with parallelism")
    print()
    
    print("[INFO] 4. DATASET")
    print("[INFO]    • 20,000 pairs of 4x4 matrices")
    print("[INFO]    • Random values between 1.0 and 10.0")
    print("[INFO]    • Stored in CSV format")
    print("[INFO]    • Used for consistent benchmarking")
    print()
    
    print("[INFO] 5. PERFORMANCE METRICS")
    print("[INFO]    • Total execution time")
    print("[INFO]    • Speedup compared to simple method")
    print("[INFO]    • Parallel efficiency")
    print("[INFO]    • Result verification for correctness")
    print()

def main_menu():
    '''
    Main menu for the application
    '''
    try:
        while True:
            print("\n[INFO] Main Menu")
            print("[INFO] " + "-" * 20)
            print("[INFO] 1. Generate dataset (20,000 matrix pairs)")
            print("[INFO] 2. Run performance analysis")
            print("[INFO] 3. Show implementation details")
            print("[INFO] 4. Exit")
            
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == '1':
                print("\n[INFO] Generating dataset...")
                try:
                    from dataset_generator import generate_dataset
                    generate_dataset(20000)
                    print("[INFO] Dataset generation completed.")
                except Exception as e:
                    print(f"[ERROR] {e}")
            
            elif choice == '2':
                print()
                if check_dataset():
                    run_performance_analysis()
                else:
                    print("[ERROR] Cannot run performance analysis without dataset.")
            
            elif choice == '3':
                print()
                show_implementation_details()
            
            elif choice == '4':
                print("\n[INFO] Exiting...")
                break
            
            else:
                print("[ERROR] Invalid choice! Please enter 1, 2, 3, or 4.")
    
    except KeyboardInterrupt:
        print("\n\n[INFO] Program interrupted by user (Ctrl+C)")
        print("[INFO] Exiting...")
        return


# ------------------------------- Main Program ------------------------------- #
if __name__ == '__main__':
    # This guard is required on Windows for multiprocessing to work correctly
    # Without it, child processes will recursively spawn more processes
    import multiprocessing as mp
    mp.freeze_support()
    
    try:
        print_header()
        main_menu()
    except KeyboardInterrupt:
        print("\n\n[INFO] Program interrupted by user (Ctrl+C)")
        print("[INFO] Exiting...")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        print("[INFO] Exiting...")

