import os
import sys
import csv
from dotenv import load_dotenv

# Ensure we can import modules from code/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import DatasetContext
from router import MessageRouter

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dataset_dir = os.path.join(base_dir, "dataset")
    env_path = os.path.join(base_dir, ".env")

    # Load environment variables
    if os.path.exists(env_path):
        load_dotenv(env_path)

    # Load context and sample messages
    ctx = DatasetContext(dataset_dir)
    sample_path = os.path.join(dataset_dir, "sample_messages.csv")
    
    if not os.path.exists(sample_path):
        print(f"Error: sample_messages.csv not found at {sample_path}")
        return

    with open(sample_path, 'r', encoding='utf-8') as f:
        samples = list(csv.DictReader(f))

    print(f"Loaded {len(samples)} validation samples from sample_messages.csv.")

    router = MessageRouter()
    if router.client:
        print("Using Google GenAI (Gemini API) for evaluation.")
    else:
        print("Using Rule-Based Fallback Engine for evaluation.")

    correct_actions = 0
    correct_types = 0
    correct_evidence = 0
    total = len(samples)

    action_matrix = {} # {true_action: {pred_action: count}}
    type_matrix = {}

    for idx, s in enumerate(samples):
        msg_id = s['message_id']
        print(f"[{idx+1}/{total}] Evaluating message: {msg_id}...", end="", flush=True)

        # Get context
        msg_context = ctx.get_message_context(s)

        # Predict
        pred = router.route_message(msg_context)

        # Compare Action
        true_action = s['action'].strip().lower()
        pred_action = pred['action'].strip().lower()
        
        action_matrix.setdefault(true_action, {})
        action_matrix[true_action][pred_action] = action_matrix[true_action].get(pred_action, 0) + 1

        if true_action == pred_action:
            correct_actions += 1

        # Compare Message Type
        true_type = s['message_type'].strip().lower()
        pred_type = pred['message_type'].strip().lower()
        
        type_matrix.setdefault(true_type, {})
        type_matrix[true_type][pred_type] = type_matrix[true_type].get(pred_type, 0) + 1

        if true_type == pred_type:
            correct_types += 1

        # Compare Evidence Message IDs (check if there's overlap or matches)
        true_ev = set([e.strip() for e in s['evidence_message_ids'].split(';') if e.strip()])
        pred_ev = set([e.strip() for e in pred['evidence_message_ids'].split(';') if e.strip()])
        
        # If both are none/empty or if there is intersection
        if (not true_ev or 'none' in true_ev) and (not pred_ev or 'none' in pred_ev):
            correct_evidence += 1
        elif true_ev & pred_ev:
            correct_evidence += 1

        print(" Done.")

    # Calculate statistics
    action_accuracy = correct_actions / total if total > 0 else 0
    type_accuracy = correct_types / total if total > 0 else 0
    evidence_accuracy = correct_evidence / total if total > 0 else 0

    print("\n" + "="*50)
    print("EVALUATION REPORT")
    print("="*50)
    print(f"Action Accuracy:         {action_accuracy:.2%} ({correct_actions}/{total})")
    print(f"Message Type Accuracy:   {type_accuracy:.2%} ({correct_types}/{total})")
    print(f"Evidence Match Accuracy: {evidence_accuracy:.2%} ({correct_evidence}/{total})")
    print("-" * 50)
    
    print("\nAction Confusion Matrix:")
    print(f"{'True \\ Pred':<15} | {'notify':<8} | {'digest':<8} | {'mute':<8}")
    print("-" * 50)
    for true_act in ['notify', 'digest', 'mute']:
        row_counts = action_matrix.get(true_act, {})
        print(f"{true_act:<15} | {row_counts.get('notify', 0):<8} | {row_counts.get('digest', 0):<8} | {row_counts.get('mute', 0):<8}")

    print("\nMessage Type Confusion Matrix:")
    all_types = sorted(list(set(list(type_matrix.keys()) + [t for r in type_matrix.values() for t in r.keys()])))
    print(f"{'True \\ Pred':<20} | " + " | ".join([f"{t:<12}" for t in all_types]))
    print("-" * (23 + 15 * len(all_types)))
    for true_t in all_types:
        row_counts = type_matrix.get(true_t, {})
        print(f"{true_t:<20} | " + " | ".join([f"{row_counts.get(t, 0):<12}" for t in all_types]))

    print("="*50)

if __name__ == "__main__":
    main()
