import os
import sys
import time
import pandas as pd
from pathlib import Path

# Important: load_env and seed_everything must be called at the very beginning
# to ensure reproducible environments and that API keys are loaded.
from utils import load_env, seed_everything

load_env()
seed_everything(seed=42)

from pipeline import TriagePipeline
from schema import TriageResult

def main():
    # Setup paths relative to this script
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    tickets_csv = base_dir / "support_tickets" / "support_tickets.csv"
    output_csv = base_dir / "support_tickets" / "output.csv"

    if not tickets_csv.exists():
        print(f"Error: Could not find input file at {tickets_csv}")
        sys.exit(1)

    print("Initializing TriagePipeline...")
    pipeline = TriagePipeline(data_dir=data_dir)

    print(f"Reading input CSV: {tickets_csv}")
    df = pd.read_csv(tickets_csv)
    total_tickets = len(df)
    
    # Create columns if they don't exist
    for col in ["status", "product_area", "response", "justification", "request_type"]:
        if col not in df.columns:
            df[col] = None

    print(f"Starting batch processing of {total_tickets} tickets...\n")
    
    for idx, row in df.iterrows():
        print(f"Processing ticket {idx + 1}/{total_tickets}...")
        
        issue = str(row.get("Issue", ""))
        subject = str(row.get("Subject", ""))
        company = row.get("Company")
        
        # Handle nan/null from pandas
        if pd.isna(company):
            company = "None"
        else:
            company = str(company)

        try:
            time.sleep(1.5) # Throttle to respect rate limits
            start_time = time.perf_counter()
            # Process ticket through the pipeline
            result: TriageResult = pipeline.process_ticket(issue, subject, company)
            latency = time.perf_counter() - start_time
            
            # Append telemetry
            result.justification += f" [Latency: {latency:.2f}s]"
            
            # Update the dataframe row
            df.at[idx, "status"] = result.status
            df.at[idx, "product_area"] = result.product_area
            df.at[idx, "response"] = result.response
            df.at[idx, "justification"] = result.justification
            df.at[idx, "request_type"] = result.request_type
            
        except Exception as e:
            # Robust error handling: Log error and continue to the next ticket
            print(f"  -> Error processing ticket {idx + 1}: {e}")
            df.at[idx, "status"] = "escalated"
            df.at[idx, "product_area"] = "unknown"
            df.at[idx, "response"] = ""
            df.at[idx, "justification"] = "System technical error: API gateway timeout or rate limit reached. Escalated for manual review."
            df.at[idx, "request_type"] = "invalid"

    print(f"\nBatch processing complete. Writing results to {output_csv}")
    df.to_csv(output_csv, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
