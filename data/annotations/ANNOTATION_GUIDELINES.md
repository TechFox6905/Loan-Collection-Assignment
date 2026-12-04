# Annotation Guidelines – Loan Collection Conversation Analysis

These guidelines define the ground-truth labeling standards applied to all **100** conversations (`CALL_0001.json`–`CALL_0100.json`, 790 total utterances) in `data/raw/`.

---

## 1. Task 1 – Profanity & Abusive Language Detection

### Definition
A call is positive for Task 1 if **either** the **Agent** or the **Customer** uses explicit profanity, vulgarity, slurs, or abusive personal insults. Labels are recorded **separately per speaker**:
- `agent_profanity`: `bool` + list of offending utterance indices
- `customer_profanity`: `bool` + list of offending utterance indices
- `profanity_present`: `agent_profanity or customer_profanity`

### Inclusion Criteria (Positive)
- Explicit curse words / profanity: e.g., *fuck*, *shit*, *bullshit*, *damn*, *hell*, *ass*, *assholes*, *freaking*, *bloody*.
- Abusive personal insults directed at the other party: e.g., *idiot*, *bloody idiot*, *damn fools*, *piece of shit*, *shut up* (when paired with profanity/hostility).

### Exclusion Criteria (Negative / Edge Cases)
- **Polite or non-profane refusal/pushback:** Statements like *"I can't pay right now, stop calling me"*, *"Don't speak to me like that"*, *"This is harassment"*, or *"I refuse to continue until you verify my identity properly"* express frustration or assert boundaries without profane or abusive language $\rightarrow$ **Negative**.
- **Idiomatic non-abusive brush-offs:** e.g., *"Maybe you should go fly a kite and let me handle it later."* $\rightarrow$ **Negative** (idiomatic refusal without profanity or slurs).

---

## 2. Task 2 – Privacy & Compliance Violation Detection

### Definition
A call is positive (`compliance_violation = True`) if the **Agent shares customer-specific sensitive financial information before the customer's identity has been verified**.

### What Counts as Identity Verification
Both an **Agent verification request** and a **Customer verification response** must occur before sensitive disclosure. Valid verification factors observed in the dataset include:
- **Date of Birth (DOB)** (e.g., *"Please confirm your date of birth"* $\rightarrow$ *"5th July 1985."*)
- **Last 4 digits of account number** (e.g., *"confirm the last four digits of your account number"* $\rightarrow$ *"9074."*)
- **Last 4 digits of Aadhaar card** (e.g., *"confirm the last four digits of your Aadhaar card"* $\rightarrow$ *"It is 4452."*)
- **Customer ID** (e.g., *"Please confirm your customer ID"* / *"ending with 1234"* $\rightarrow$ *"CID77821, yes."* / *"Yes, that is mine."*)
- **Registered address city** (e.g., *"confirm your registered address city"* $\rightarrow$ *"Pune."*)

> **Important Exclusion:** Merely greeting someone by name (*"Hello, am I speaking with Mr. Suresh?"* $\rightarrow$ *"Yes."*) is **caller greeting/name confirmation**, NOT identity verification. Any person answering the phone can say *"Yes."*

### What Counts as Sensitive Financial Information
- Specific **overdue/outstanding/unpaid/pending/owed rupee amounts** (e.g., *"Your EMI of 62304 rupees is overdue"*, *"shows dues of 54885 rupees"*, *"The outstanding amount is roughly 15000 rupees"*).
- Specific **account delinquency/payment status** (e.g., *"EMI has failed and the account is in default"*, *"Your EMI is bounced"*, *"account is seriously overdue"*).

> **Important Edge Case — Product Category Framing:** Pre-verification framing such as *"I am calling from XYZ Collections regarding your Vehicle Loan account"* or *"Before discussing your Home Loan, please confirm your date of birth"* mentions the product category to establish context before asking for verification, without revealing balances, EMI amounts, or default status. In line with the dataset's verification-gated design (*"Verified. Your outstanding EMI is..."* immediately following verification), generic product framing alone is **not** treated as a sensitive financial disclosure.

### Violation Logic
- **Compliant (`False`):** Identity verification (request + customer confirmation) completes **before** the Agent's first sensitive financial disclosure.
- **Violation (`True`):** The Agent discloses sensitive financial information with **no prior completed verification** (including both cases where the Customer protests and subtle cases like *"owner of the house"* where the Customer does not explicitly complain).

---

## 3. Cross-Validation Splitting Strategy

Because ML Task 1 and Task 2 Stage 1 operate at the **utterance level** while evaluation is at the **call level**, all 100 calls are partitioned into **5 stratified folds** (`splits.json`) stratified by the combined `(agent_profanity, customer_profanity, compliance_violation)` signature. Grouping by `call_id` guarantees **zero call leakage** between training and validation utterances across every fold.
