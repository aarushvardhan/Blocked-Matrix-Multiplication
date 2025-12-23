import random
import csv

def generate_random_matrix():
    '''Generate a single 4x4 matrix with random values between 1 and 10'''
    matrix = []
    for i in range(4):
        row = []
        for j in range(4):
            # Generate random float between 1 and 10
            value = round(random.uniform(1.0, 10.0), 2)
            row.append(value)
        matrix.append(row)
    return matrix

def oneD_matrix(matrix):
    '''Convert 4x4 matrix to 1D list for CSV storage'''
    flat_list = []
    for row in matrix:
        for value in row:
            flat_list.append(value)
    return flat_list

def generate_dataset(num_pairs=20000):
    '''Generate dataset of matrix pairs and save to CSV'''
    print(f"[INFO] Generating {num_pairs} matrix pairs...")
    
    # Set random seed for reproducible results
    random.seed(69)
    
    # Open CSV file for writing
    with open('matrix_dataset.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        
        # Write header
        header = []
        # Matrix A columns (A_0_0, A_0_1, ..., A_3_3)
        for i in range(4):
            for j in range(4):
                header.append(f'A_{i}_{j}')
        # Matrix B columns (B_0_0, B_0_1, ..., B_3_3)
        for i in range(4):
            for j in range(4):
                header.append(f'B_{i}_{j}')
        
        writer.writerow(header)
        
        # Generate and write matrix pairs
        for pair_num in range(num_pairs):
            if pair_num % 1000 == 0:
                print(f"[INFO] Generated {pair_num} pairs...")
            
            # Generate two random 4x4 matrices
            matrix_a = generate_random_matrix()
            matrix_b = generate_random_matrix()
            
            # Flatten matrices and combine into one row
            row_data = oneD_matrix(matrix_a) + oneD_matrix(matrix_b)
            
            # Write to CSV
            writer.writerow(row_data)
    
    print(f"[INFO] Dataset saved to 'matrix_dataset.csv'")
    print(f"[INFO] Total matrix pairs: {num_pairs}")
    print("[INFO] Each row contains one pair of 4x4 matrices (32 values total)")

if __name__ == '__main__':
    print("[INFO] Matrix Dataset Generator")
    print("[INFO] " + "=" * 40)

    # Generate the dataset
    generate_dataset(20000)
