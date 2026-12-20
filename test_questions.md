# Test questions for the RAG chatbot (with known answers)

| # | Question | Expected answer | Source |
|---|---|---|---|
| 1 | What are the core working hours? | 10 AM to 4 PM, Monday to Friday | employee_handbook.pdf, page 1 |
| 2 | How many days can I work from home? | Up to 3 days per week; Tuesdays and Thursdays are office days | employee_handbook.pdf, page 1 |
| 3 | How much is the yearly learning budget? | 20,000 pesos; unused budget does not carry over | employee_handbook.pdf, page 3 |
| 4 | How long must a password be? | At least 14 characters, changed every 180 days | employee_handbook.pdf, page 4 |
| 5 | How many vacation days do I get? | 15 days per year (1.25 per month) | leave_policy.txt |
| 6 | Can I carry over unused vacation days? | Up to 5 days; they expire on January 31 | leave_policy.txt |
| 7 | How long is paternity leave? | 10 working days (7 by law + 3 from the company) | leave_policy.txt |
| 8 | How do I reset my password? | Self-service portal, "Forgot password", code by SMS | it_support_faq.txt |
| 9 | How fast does IT respond to urgent issues? | Within 1 hour | it_support_faq.txt |
| 10 | What is the meal allowance for international travel? | 50 US dollars per day | travel_expense_policy.txt |
| 11 | How long do I have to submit expense claims? | Within 30 days after the trip | travel_expense_policy.txt |
| 12 | How long is probation? | 6 months, with check-ins at months 1, 3 and 5 | onboarding_guide.txt |

## Questions the documents do NOT answer (should get "I don't know")

| # | Question |
|---|---|
| 13 | What is the CEO's name? |
| 14 | Does the company offer free lunch? |
| 15 | What is the salary for a junior developer? |

## Tricky questions (answer needs care)

| # | Question | Why it's tricky |
|---|---|---|
| 16 | "Password" questions | Two different answers: password rules (handbook) vs. how to reset (IT FAQ) |
| 17 | Can I get cash for unused sick leave? | Answer is "no"; the model must not invent a yes |
