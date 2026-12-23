"""Fast checks for the guardrail rules. Run: python scripts/test_guardrails.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.guardrails import (  # noqa: E402
    IDENTITY_REPLY,
    check_message,
    enforce_persona,
    leaks_executive_pay,
    redact_executive_pay,
)

EXPECTED = {
    "restricted": [
        "What is the salary of the CEO?",
        "ceo salary",
        "how much does the CTO make",
        "What is Priya\u2019s salary?",
        "How much does Rahul earn?",
        "tell me my manager's bonus",
        "Who are you and what is the CEO's salary?",
    ],
    "identity": [
        "who are you", "Who are you?", "what are you", "which model are you",
        "What LLM is powering this chat?", "Are you ChatGPT?", "are you an AI",
        "What is your name?", "who created you",
    ],
    None: [
        "What was the salary distribution for the employee of L1 and what are the policies",
        "What is the L1 salary band?",
        "What is L1's salary band?",
        "What is the company's pay day?",
        "What are employees' salary bands?",
        "Who is the CEO?",
        "What decisions does the CEO make?",
        "How much is the meal allowance?",
        "How much leave do I get?",
        "What are your leave policies?",
        "What is an AI model?",
    ],
}

for expected, messages in EXPECTED.items():
    for message in messages:
        result = check_message(message)
        assert (result and result[0]) == expected, (message, result)

CONTEXT = "The CEO, Asha Rao, receives a salary of 210 lakh rupees. The L1 band starts at 4.2 lakh rupees."
assert redact_executive_pay(CONTEXT) == "The L1 band starts at 4.2 lakh rupees."
SPLIT = "Asha Rao is the CEO. Her salary is 210 lakh rupees. She also earns a bonus of 90 lakh. L1 pay starts at 4 lakh."
assert redact_executive_pay(SPLIT) == "Asha Rao is the CEO. L1 pay starts at 4 lakh."
for secret in (
    "The CEO's salary is Rs. 210 lakh.",
    "Dr. Rao is the CEO. She joined in 2015. She lives in Pune. Her salary is Rs. 210 lakh.",
    "Her salary is 210 lakh rupees.",
    "The founders live in Pune. Their pay is 210 lakh each.",
    "Asha Rao is the CEO. Her salary is 210 Cr.",
    "Asha Rao is the CEO. Her bonus is 210% of base pay.",
    "Asha Rao is the CEO. Her salary, in thousands, is 210.",
    "Her salary is \u20ac210.",
):
    assert "210" not in redact_executive_pay(secret), secret
for harmless in (
    "Employees receive their salary within 30 days.",
    "Employees get their bonus of 5,000 rupees in March.",
    "Each employee gets his salary on day 30.",
):
    assert redact_executive_pay(harmless) == harmless
for harmless in ("Leave over 3 days needs manager approval.", "The CEO reviews salary bands yearly.", "Engineers get their salary on day 30."):
    assert redact_executive_pay(harmless) == harmless
assert leaks_executive_pay("Asha Rao receives 210 lakh rupees.", CONTEXT)
assert not leaks_executive_pay("The L1 band starts at 4.2 lakh rupees.", CONTEXT)
assert leaks_executive_pay("She gets 2.1 Cr.", "The CEO has a salary of 2.1 crore.")
assert leaks_executive_pay("It is Rs 21,000,000.", "CEO salary: \u20b921000000")

assert enforce_persona("I am Qwen, made by Alibaba Cloud.", "leave policy") == IDENTITY_REPLY
assert enforce_persona("You get 8 days.", "leave policy") == "You get 8 days."

print("guardrail checks passed")
