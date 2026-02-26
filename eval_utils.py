import os
import re
import math
from typing import Any, Optional

def clean_response(response: str, question_type: str = "auto") -> str:
    """
    Cleans the model response to extract the final answer.
    
    Args:
        response: The raw string output from the model.
        question_type: 'multi_choice', 'integer', 'float', or 'auto'.
    
    Returns:
        A cleaned string representing the answer (e.g. "A", "42", "3.14").
    """
    if not response:
        return ""
    
    # Normalize
    text = response.strip()
    
    # 1. Look for explicit patterns like "The answer is (X)" or "Answer: X"
    patterns = [
        r"The answer is\s*\(?([A-Ea-e]|[0-9]+(?:\.[0-9]+)?)\)?",
        r"Answer:\s*\(?([A-Ea-e]|[0-9]+(?:\.[0-9]+)?)\)?",
        r"boxed\{([^\}]+)\}",  # LaTeX boxed answer
    ]
    
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    # 2. If it's a multiple choice question (usually single letter)
    # Check if the response is just a single letter
    if re.match(r"^\(?[A-Ea-e]\)?\.?$", text):
        return re.sub(r"[\(\)\.]", "", text).upper()

    # 3. Fallback: Extract the last number or option
    # This is risky but often necessary for verbose models
    
    # Try to find the last option letter
    options = re.findall(r"\b([A-E])\b", text)
    if options:
        return options[-1]
        
    # Try to find the last number
    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    if numbers:
        return numbers[-1]
        
    return text

def extract_choices_from_question(question: str) -> dict:
    """
    Extracts choices from the question text.
    Returns a dict mapping index/letter to the choice content.
    e.g. {'1': '3', '2': '5', '3': '6', ...}
    """
    choices = {}
    if not question:
        return choices
        
    # Pattern for (1) ... (2) ... or (A) ... (B) ...
    # We look for lines or segments starting with (N) or N. or (A) or A.
    
    # Common format in MathVista: "Choices:\n(1) 3\n(2) 5..."
    # Regex to find all choices
    # Matches: (1) content (2) content ...
    # We use a pattern that looks for the marker and captures content until the next marker or end of string
    
    # Normalize newlines
    q_text = question.replace('\n', '  ')
    
    # Find all indices like (1), (2), (A), (B)
    # We assume choices are at the end usually, or clearly marked
    
    # Strategy: Find all occurrences of "(N)" or "N." followed by content
    # We'll use a specific regex for the format seen in dataset
    
    # Pattern: (number) value
    matches = re.findall(r"\((\d+)\)\s*([^\(\)]+?)(?=\(\d+\)|$)", q_text)
    for idx, val in matches:
        choices[idx] = val.strip()
        
    # If no numeric matches, try letters (A) ...
    if not choices:
        matches = re.findall(r"\(?([A-E])\)[\.\s]\s*([^\(\)]+?)(?=\(?[A-E]\)|$)", q_text)
        for idx, val in matches:
            choices[idx] = val.strip()
            
    return choices

def normalize_text(text: str) -> str:
    """Removes units, special chars, and normalizes spacing."""
    if not text:
        return ""
    # Remove units like "cm", "m^2", "degrees", etc.
    text = re.sub(r"(?i)\b(cm|m|km|in|ft|yd|kg|g|lb|oz|s|min|h|deg|degrees|rad|radians|sq|cu|units?)\b", "", text)
    # Remove currency symbols, degree symbols, etc.
    text = re.sub(r"[\$\€\£\°\%\,]", "", text)
    # Remove parens around single letters/numbers if present (e.g. (A) -> A, (4) -> 4)
    # This helps with cases like "(4) 4*x" vs "4"
    text = re.sub(r"^\(([A-Za-z0-9]+)\)$", r"\1", text.strip())
    
    # Normalize whitespace
    return re.sub(r"\s+", " ", text).strip().lower()

def parse_number(s: str) -> Optional[float]:
    """
    Parses a string into a float, handling fractions (e.g., '1/2'), LaTeX (e.g., '\\frac{1}{2}'), and sqrt.
    """
    s = normalize_text(s)
    
    # Handle fractions like "1/2"
    if '/' in s:
        try:
            parts = s.split('/')
            if len(parts) == 2:
                return float(parts[0]) / float(parts[1])
        except ValueError:
            pass

    # Handle LaTeX fractions like "\frac{1}{2}"
    latex_frac = re.match(r"\\frac\{([0-9\.]+)\}\{([0-9\.]+)\}", s)
    if latex_frac:
        try:
            return float(latex_frac.group(1)) / float(latex_frac.group(2))
        except ValueError:
            pass
            
    # Standard float
    try:
        return float(s)
    except ValueError:
        return None

def is_correct(predicted: str, ground_truth: str, raw_response: str = None, question_text: str = None) -> bool:
    """
    Compares predicted answer with ground truth.
    Supports ULTRA-PERMISSIVE mode.
    Handles numeric tolerance, option letters, and index matching (e.g. GT="60", Pred="(4)" where (4) is 60).
    """
    # 1. Normalize Ground Truth
    gt_norm = normalize_text(str(ground_truth))
    if not gt_norm:
        return False

    # 2. Prepare candidates
    candidates = []
    if predicted:
        candidates.append(normalize_text(str(predicted)))
    if raw_response:
        candidates.append(normalize_text(str(raw_response)))
        
    # 3. Check if Ground Truth exists in any candidate
    for text in candidates:
        # A. Exact Match
        if gt_norm == text:
            return True
            
        # B. Numeric Match
        gt_val = parse_number(gt_norm)
        if gt_val is not None:
            # Extract all numbers from text
            nums_in_text = re.findall(r"[-+]?\d*\.\d+|\d+", text)
            for n_str in nums_in_text:
                n_val = parse_number(n_str)
                if n_val is not None:
                    # Avoid division by zero
                    if gt_val == 0:
                        if math.isclose(n_val, 0, abs_tol=1e-3):
                            return True
                    elif math.isclose(n_val, gt_val, rel_tol=0.01):
                        return True
                        
        # C. String/Option Containment (Word Boundary Check)
        pattern = r"(?<!\w)" + re.escape(gt_norm) + r"(?!\w)"
        if re.search(pattern, text):
            return True
            
    # 4. Special Handling for Choice Questions (e.g. GT="60", Model="(4)")
    # If we have the question text, we can map the index to the value
    if question_text:
        choices = extract_choices_from_question(question_text)
        
        # Normalize predicted for index matching (remove parens, dots)
        pred_norm_idx = re.sub(r"[\(\)\.]", "", str(predicted)).strip()
        
        # Check if predicted is an index in choices
        if pred_norm_idx in choices:
            choice_val = normalize_text(choices[pred_norm_idx])
            # Check if the choice value matches GT
            if choice_val == gt_norm or gt_norm in choice_val:
                return True
        
        # Also reverse check: Find which choice index matches GT
        correct_indices = []
        for idx, val in choices.items():
            val_norm = normalize_text(val)
            if val_norm == gt_norm or gt_norm in val_norm:
                correct_indices.append(idx)
        
        if pred_norm_idx in correct_indices:
            return True
            
        # Case: GT is an index (e.g. "B"), Predicted is value (e.g. "Banana")
        # Check if GT is a key in choices
        gt_key = re.sub(r"[\(\)\.]", "", str(ground_truth)).strip()
        if gt_key in choices:
            gt_val_expanded = normalize_text(choices[gt_key])
            # Check if predicted matches the expanded GT value
            # We use candidates (normalized predicted)
            for cand in candidates:
                if cand == gt_val_expanded or gt_val_expanded in cand:
                    return True
                # Also numeric check if applicable
                c_val = parse_number(cand)
                g_val = parse_number(gt_val_expanded)
                if c_val is not None and g_val is not None:
                    if math.isclose(c_val, g_val, rel_tol=0.01):
                        return True
                        
        # Case: Predicted is a Letter (A, B, C...) but Choices are Numbers (1, 2, 3...)
        # We need to map A->1, B->2, C->3, D->4, E->5
        if predicted and predicted.upper() in ['A', 'B', 'C', 'D', 'E']:
            letter_map = {'A': '1', 'B': '2', 'C': '3', 'D': '4', 'E': '5'}
            mapped_idx = letter_map[predicted.upper()]
            
            if mapped_idx in choices:
                choice_val = normalize_text(choices[mapped_idx])
                if choice_val == gt_norm or gt_norm in choice_val:
                    return True
                # Numeric check for mapped choice
                c_val = parse_number(choice_val)
                g_val = parse_number(gt_norm)
                if c_val is not None and g_val is not None:
                     if math.isclose(c_val, g_val, rel_tol=0.01):
                        return True
            
    # Fallback: Look for pattern like "(4) 60" or "4. 60" in raw_response
    if predicted and predicted.isdigit() and 1 <= int(predicted) <= 5:
        idx = predicted
        gt_esc = re.escape(gt_norm)
        pattern_idx = fr"[\(\[{idx}[\)\]\.]\s*.*{gt_esc}"
        if raw_response and re.search(pattern_idx, raw_response, re.IGNORECASE):
            return True

    return False

def calculate_metrics(results: list[dict]) -> dict:
    """
    Calculates accuracy metrics from a list of result dictionaries.
    """
    total = len(results)
    if total == 0:
        return {"overall_accuracy": 0.0}
        
    correct = sum(1 for r in results if r["is_correct"])
    
    metrics = {
        "overall_accuracy": correct / total,
        "total_samples": total,
        "correct_samples": correct
    }
    
    # Breakdown by category/task if available
    by_category = {}
    for r in results:
        cat = r.get("category", "unknown")
        if cat not in by_category:
            by_category[cat] = {"total": 0, "correct": 0}
        by_category[cat]["total"] += 1
        if r["is_correct"]:
            by_category[cat]["correct"] += 1
            
    for cat, stats in by_category.items():
        metrics[f"accuracy_{cat}"] = stats["correct"] / stats["total"]
        
    return metrics
