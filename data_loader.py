import csv

def load_matrices_from_csv(filename='matrix_dataset.csv', max_pairs=None):
    '''
    Load matrix pairs from CSV file
    filename: name of the CSV file
    max_pairs: maximum number of pairs to load (None = load all)
    Returns: list of (matrix_a, matrix_b) tuples
    '''
    matrix_pairs = []
    
    print(f"[INFO] Loading matrices from '{filename}'...")
    
    try:
        with open(filename, 'r') as file:
            reader = csv.reader(file)
            header = next(reader)  # Skip header row
            
            for row_num, row in enumerate(reader):
                if max_pairs is not None and row_num >= max_pairs:
                    break
                
                if row_num % 5000 == 0 and row_num > 0:
                    print(f"[INFO] Loaded {row_num} matrix pairs...")
                
                # Convert string values to float
                values = [float(x) for x in row]
                
                # Extract Matrix A (first 16 values)
                matrix_a = []
                for i in range(4):
                    row_data = values[i*4:(i+1)*4]
                    matrix_a.append(row_data)
                
                # Extract Matrix B (next 16 values)
                matrix_b = []
                for i in range(4):
                    row_data = values[16 + i*4:16 + (i+1)*4]
                    matrix_b.append(row_data)
                
                matrix_pairs.append((matrix_a, matrix_b))
        
        print(f"[INFO] Successfully loaded {len(matrix_pairs)} matrix pairs")
        return matrix_pairs
        
    except FileNotFoundError:
        print(f"[ERROR] File '{filename}' not found!")
        print("[ERROR] Please run dataset_generator.py first to create the dataset.")
        return []
    except Exception as e:
        print(f"[ERROR] Error loading file: {e}")
        return []

def print_matrix(matrix, name="Matrix"):
    '''Print a matrix in a nice format'''
    print(f"[INFO] {name}:")
    for row in matrix:
        formatted_row = [f"{x:6.2f}" for x in row]
        print(f"[INFO]   [{', '.join(formatted_row)}]")

def test_data_loader():
    '''Test the data loader with a few samples'''
    print("[INFO] Testing Data Loader")
    print("[INFO] " + "=" * 30)
    
    # Load just 3 pairs for testing
    matrix_pairs = load_matrices_from_csv(max_pairs=3)
    
    if matrix_pairs:
        print(f"\n[INFO] Loaded {len(matrix_pairs)} matrix pairs")
        
        # Show the first pair
        matrix_a, matrix_b = matrix_pairs[0]
        print("\n[INFO] First matrix pair:")
        print_matrix(matrix_a, "Matrix A")
        print()
        print_matrix(matrix_b, "Matrix B")
    else:
        print("[ERROR] No matrix pairs loaded.")