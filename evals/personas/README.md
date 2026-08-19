# Eval personas

Each eval prompt is paired with a persona file. The agent under test is told it is in a test harness:
it should ask the user the questions it would normally ask, then answer them itself **only** from the
persona file. If a fact is not in the persona file, the user's answer is "I don't know — use your best
default and tell me what you assumed." This tests (a) that the right questions get asked, and (b) that
unknowns become explicit, sourced defaults rather than silent guesses.
