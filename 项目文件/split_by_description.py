import os
import pandas as pd
import re


def sanitize_filename(name: str) -> str:
    """Clean filename by removing disallowed characters"""
    # Remove or replace disallowed characters in filename
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    name = name.strip()
    # Limit filename length
    if len(name) > 200:
        name = name[:200]
    return name


def split_by_description(input_file: str, output_dir: str = None):
    """
    Split data into different files based on Description column
    
    Args:
        input_file: Path to input CSV file
        output_dir: Output directory. If None, uses split_by_description folder in the input file's directory
    """
    print(f"Reading file: {input_file}")
    
    # Read CSV file (note: delimiter is semicolon)
    df = pd.read_csv(input_file, sep=';', encoding='utf-8')
    
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Column names: {list(df.columns)}")
    
    # Check if Description column exists
    if 'Description' not in df.columns:
        raise ValueError("Description column not found in data file")
    
    # Count records for each Description
    description_counts = df['Description'].value_counts()
    print(f"\nFound {len(description_counts)} different bin locations")
    print("\nRecord count by location (top 10):")
    print(description_counts.head(10))
    
    # Set output directory
    if output_dir is None:
        input_dir = os.path.dirname(os.path.abspath(input_file))
        output_dir = os.path.join(input_dir, 'split_by_description')
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # Group by Description and save
    grouped = df.groupby('Description')
    saved_files = []
    
    for description, group_df in grouped:
        # Clean filename
        safe_name = sanitize_filename(str(description))
        
        # If Description is empty or NaN, use default name
        if pd.isna(description) or safe_name == '' or safe_name == 'nan':
            safe_name = 'Unknown_Location'
        
        # Generate output filename
        output_file = os.path.join(output_dir, f"{safe_name}.csv")
        
        # Save as CSV (using semicolon delimiter to maintain original format)
        group_df.to_csv(output_file, index=False, sep=';', encoding='utf-8-sig')
        
        saved_files.append({
            'description': description,
            'filename': output_file,
            'count': len(group_df)
        })
        
        print(f"Saved: {safe_name}.csv ({len(group_df)} records)")
    
    # Generate summary report
    summary_file = os.path.join(output_dir, 'split_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("Data Split Summary Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Original file: {input_file}\n")
        f.write(f"Total records: {len(df)}\n")
        f.write(f"Number of split files: {len(saved_files)}\n\n")
        f.write("File details:\n")
        f.write("-" * 50 + "\n")
        for item in sorted(saved_files, key=lambda x: x['count'], reverse=True):
            f.write(f"Location: {item['description']}\n")
            f.write(f"  File: {os.path.basename(item['filename'])}\n")
            f.write(f"  Records: {item['count']}\n\n")
    
    print(f"\nSummary report saved to: {summary_file}")
    print(f"\nTotal files generated: {len(saved_files)}")
    
    return saved_files


def main():
    # Get the directory where the script is located
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Input file path
    input_file = os.path.join(base_dir, 'new_data', 'bin-sensors-ubidots-historical.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File not found {input_file}")
        return
    
    # Execute split
    try:
        split_by_description(input_file)
        print("\nSplit completed!")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()




