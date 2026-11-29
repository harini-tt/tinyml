from decimal import Decimal
from tools.engaging.numeric_sensitivity import final_value

def test_only_explicit_number_in_final_field_is_used():
    assert final_value("#### **$1,200.50**") == (Decimal("1200.5"), "wrapped_final")
    assert final_value("####\n**#### 54**") == (Decimal(54), "wrapped_final")
    assert final_value(r"#### $ \boxed{1.00} $") == (Decimal(1), "wrapped_final")
    assert final_value("#### 162\n\n#### 162.00\n#### ") == (Decimal(162), "repeated_before_empty_final")
    assert final_value("#### 53\n#### 54") == (Decimal(54),"strict")
    for text in ("earlier 54", "#### 54 or 53", "#### 54 apples", "#### 54\n#### 53\n####",
                 "#### 54\n####", "#### 12\nreason 12\n####", "#### **54"):
        assert final_value(text) == (None,"unreadable")
