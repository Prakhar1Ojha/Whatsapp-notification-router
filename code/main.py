import os
import csv
from dotenv import load_dotenv
from utils import DatasetContext
from router import MessageRouter

def main():
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(base_dir, "dataset")
    env_path = os.path.join(base_dir, ".env")

    # Load environment variables
    if os.path.exists(env_path):
        load_dotenv(env_path)
        print(f"Loaded environment variables from {env_path}")
    else:
        print(f"No environment file found at {env_path}. Relying on system environment variables.")

    # Initialize context and router
    print("Loading datasets...")
    ctx = DatasetContext(dataset_dir)
    print(f"Loaded {len(ctx.messages)} messages to process.")

    router = MessageRouter()
    if router.client:
        print("Using Google GenAI (Gemini API) for routing decisions.")
    else:
        print("Using Rule-Based Fallback Engine for routing decisions.")

    # Prepare output path
    output_path = os.path.join(dataset_dir, "output.csv")
    
    # Process messages and write predictions
    print(f"Processing messages and saving to {output_path}...")
    
    fieldnames = ['message_id', 'action', 'message_type', 'reason', 'confidence', 'evidence_message_ids']
    
    with open(output_path, 'w', encoding='utf-8', newline='') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, msg in enumerate(ctx.messages):
            msg_id = msg['message_id']
            print(f"[{idx+1}/{len(ctx.messages)}] Routing message: {msg_id}...", end="", flush=True)
            
            # Extract full linked context profile
            msg_context = ctx.get_message_context(msg)
            
            # Predict
            decision = router.route_message(msg_context)
            
            # Write to output CSV
            writer.writerow(decision)
            print(" Done.")

    print(f"Successfully processed all messages. Output written to {output_path}")

if __name__ == "__main__":
    main()
