
from eval_utils import is_correct, extract_choices_from_question

def test_logic():
    print("Testing extraction logic...")
    q1 = "What is x? Choices:\n(1) 40\n(2) 50\n(3) 60\n(4) 70"
    choices1 = extract_choices_from_question(q1)
    print(f"Q1 Choices: {choices1}")
    assert choices1['3'] == '60'
    
    q2 = "Select one: (A) Apple (B) Banana (C) Cherry"
    choices2 = extract_choices_from_question(q2)
    print(f"Q2 Choices: {choices2}")
    assert choices2['B'] == 'Banana'
    
    print("\nTesting is_correct logic...")
    
    # Case 1: GT is value, Model gives Index
    # GT="60", Model="3", Choices: (3) 60
    assert is_correct("3", "60", question_text=q1) == True
    print("Case 1 Passed: GT='60', Pred='3' -> True")
    
    # Case 2: GT is value, Model gives Index with parens
    # GT="60", Model="(3)", Choices: (3) 60
    assert is_correct("(3)", "60", question_text=q1) == True
    print("Case 2 Passed: GT='60', Pred='(3)' -> True")
    
    # Case 3: GT is Index, Model gives Value (Less common but possible)
    # GT="B", Model="Banana", Choices: (B) Banana
    assert is_correct("Banana", "B", question_text=q2) == True
    print("Case 3 Passed: GT='B', Pred='Banana' -> True")
    
    # Case 4: GT is Value, Model gives Value (Standard)
    assert is_correct("60", "60", question_text=q1) == True
    print("Case 4 Passed: GT='60', Pred='60' -> True")
    
    # Case 5: Partial match in choices
    # GT="60", Model="3", Choice (3) is "60 degrees" -> normalize handles "degrees"
    q3 = "Angle? (1) 30 deg (2) 60 deg"
    assert is_correct("2", "60", question_text=q3) == True
    print("Case 5 Passed: GT='60', Pred='2' (Choice: '60 deg') -> True")
    
    # Case 6: Negative test
    assert is_correct("1", "60", question_text=q1) == False
    print("Case 6 Passed: GT='60', Pred='1' -> False")

    print("\nAll tests passed!")

if __name__ == "__main__":
    test_logic()
