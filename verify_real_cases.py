
from eval_utils import is_correct, extract_choices_from_question

def test_real_cases():
    print("Testing REAL failure cases from MathVista...")

    # Case 1: ID 583 (Model outputs 'C', GT is '2256')
    q_583 = """Find the area of the figure. Round to the nearest tenth if necessary.
Choices:
(1) 191.5
(2) 1128
(3) 2256
(4) 4512"""
    gt_583 = "2256"
    pred_583 = "C" # Should map to (3) -> 2256
    
    print("\n--- Case 583 ---")
    choices_583 = extract_choices_from_question(q_583)
    print(f"Choices Extracted: {choices_583}")
    
    res_C = is_correct("C", gt_583, question_text=q_583)
    print(f"Pred='C' -> {res_C} (Expected True)")
    assert res_C == True

    # Case 2: ID 698 (Model outputs 'C', GT is '2*sqrt{3}')
    # Choices: (1) 2*sqrt{3} ... (3) 6*sqrt{3}
    # If C -> 3, then choice is 6*sqrt(3). GT is 2*sqrt(3).
    # This implies C is WRONG.
    q_698 = """In the triangle...
Choices:
(1) 2*\\sqrt{3}
(2) 6*\\sqrt{2}
(3) 6*\\sqrt{3}
(4) 6"""
    gt_698 = "2*\\sqrt{3}"
    pred_698_C = "C" # Maps to (3) -> 6*sqrt(3) != 2*sqrt(3)
    
    print("\n--- Case 698 ---")
    res_C_698 = is_correct("C", gt_698, question_text=q_698)
    print(f"Pred='C' -> {res_C_698} (Expected False)")
    assert res_C_698 == False
    
    # But 'A' should be correct
    res_A_698 = is_correct("A", gt_698, question_text=q_698)
    print(f"Pred='A' -> {res_A_698} (Expected True)")
    assert res_A_698 == True

    print("\nAll real cases passed!")

if __name__ == "__main__":
    test_real_cases()
