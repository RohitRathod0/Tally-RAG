# Answer accuracy and failure attribution

69 golden questions (62 answerable, 7 must-refuse). Generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`, refusal threshold -1.9.

## Headline

| Metric | Value |
|---|---|
| Answer correct (judge vs reference) | 50/62 (81%) |
| Correct or partially correct | 59/62 |
| Retrieved context sufficient (judge) | 59/62 yes, 1 partial, 2 no |
| Gold page in top-5 (Hit@5) | 92% |
| Must-refuse questions refused | 7/7 |
| Answers truncated by max_tokens | 0 |
| Median latency per question (s, incl. judge) | 13.4 |

## Where failures come from

| Attribution | Count | Meaning |
|---|---|---|
| ok | 57 | answer correct / correctly refused |
| llm_error | 8 | context was sufficient but the LLM answer was wrong/incomplete |
| retrieval_miss | 2 | key facts not in the top-5 context |
| retrieval_partial | 1 | top-5 context had only part of the answer |
| llm_over_refusal | 1 | context was sufficient but the LLM said not found |

## Failures

| id | attribution | gold@ | ctx | verdict | judge reason |
|---|---|---|---|---|---|
| q03 | llm_error | 1 | yes | partial | The system answer uses the menu path 'Inventory Info > Stock Item > Create' from context [1], whereas the reference answer and context [4] specify 'Create > Inventory Masters > Stock Item'; additionally, it omits the 'Category' and 'Statutory/Taxability' fields required by the reference. |
| q07 | llm_error | 2 | yes | partial | The system answer correctly identifies the menu path, debit/credit accounts, and save key, but it omits the specific instruction to set the transaction type to 'Cheque' and enter the cheque number, which is explicitly required in the reference answer. |
| q11 | llm_error | 1 | yes | partial | The system correctly identified F3 as the key to change the company but omitted the additional details (Alt+F3 and Ctrl+F3) provided in the reference answer. |
| q15 | llm_error | 1 | yes | partial | The context contains the full path, but the system answer omits the initial navigation steps (Gateway of Tally > Chart of Accounts > Inventory Masters > Godown) required to reach the point where Alt+H is pressed. |
| q17 | llm_error | 1 | yes | partial | The system answer correctly identifies the nature and usage of the electronic cash ledger but omits the specific detail that payment is initiated via challan GST PMT-06, which is included in the reference answer. |
| g14 | retrieval_miss | None | no | refused | The retrieved context contains steps for adding member companies, creating cost categories, and selecting existing companies, but lacks the specific steps for creating a new company (Alt+K > Create or F3 > Company > Create Company), leading the system to refuse the answer. |
| g15 | llm_error | 1 | yes | partial | The system answer correctly identifies the settings but omits the key constraint mentioned in the reference answer that the 'Show with Gross Profit' option is only available in the horizontal format. |
| g16 | llm_error | 1 | yes | partial | The system answer correctly identifies the navigation steps but incorrectly states the default valuation method is 'Avg Cost' instead of 'Default' (which is the Avg Cost method), and omits the F8 key to change it. |
| g21 | retrieval_partial | 1 | partial | partial | The retrieved context confirms the use of Alt+F5 for detailed format but does not explicitly state the Alt+G (Go To) shortcut for opening the Profit & Loss A/c, which is a key step in the reference answer. |
| g30 | llm_over_refusal | None | yes | refused | The retrieved context contains the exact steps to enable the discount column (Gateway of Tally > F11 > Inventory > Use Discount column in invoices > Yes), but the system failed to use this information and refused to answer. |
| g31 | retrieval_miss | None | no | refused | The retrieved context lacks the specific steps for recording a purchase with IGST (Item Invoice mode, GST details, IGST ledger selection), and the system refused to answer. |
| g33 | llm_error | 2 | yes | partial | The system answer correctly identifies the menu path but omits the subsequent steps to verify details and export the data in JSON format as specified in the reference answer. |
