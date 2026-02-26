import csv
import json
from eval_utils import is_correct, normalize_text

def analyze_results(csv_path: str):
    """
    Reads a results CSV and prints details for failed matches, 
    especially those that look similar but failed.
    """
    print(f"--- Analyzing: {csv_path} ---")
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        
    mismatches = 0
    fixed_by_new_logic = 0
    
    print(f"{'Pred':<20} | {'GT':<20} | {'Norm Pred':<20} | {'Norm GT':<20} | {'Old':<5} | {'New':<5}")
    print("-" * 100)
    
    for row in rows:
        pred = row.get('predicted_answer', '')
        gt = row.get('ground_truth', '')
        old_verdict = row.get('is_correct', 'False') == 'True'
        
        # Test with current (new) logic
        new_verdict = is_correct(pred, gt)
        
        if new_verdict != old_verdict:
            # If our new logic says True but old said False, that's a fix!
            if new_verdict and not old_verdict:
                fixed_by_new_logic += 1
                norm_pred = normalize_text(pred)
                norm_gt = normalize_text(gt)
                print(f"{pred[:20]:<20} | {gt[:20]:<20} | {norm_pred[:20]:<20} | {norm_gt[:20]:<20} | {str(old_verdict):<5} | {str(new_verdict):<5}")
        
        if not new_verdict:
            mismatches += 1

    print("-" * 100)
    print(f"Total rows: {len(rows)}")
    print(f"Potential Fixes (False -> True): {fixed_by_new_logic}")
    print(f"Remaining Mismatches: {mismatches}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        analyze_results(sys.argv[1])
    else:
        print("Usage: python3 debug_utils.py <results.csv>")
