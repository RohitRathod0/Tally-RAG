# Answer accuracy and failure attribution

69 golden questions (62 answerable, 7 must-refuse). Generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`, refusal threshold -1.9.

## Headline

| Metric | Value |
|---|---|
| Answer correct (judge vs reference) | 48/62 (77%) |
| Correct or partially correct | 58/62 |
| Retrieved context sufficient (judge) | 59/62 yes, 1 partial, 2 no |
| Gold page in top-5 (Hit@5) | 92% |
| Must-refuse questions refused | 6/7 |
| Answers truncated by max_tokens | 0 |
| Median latency per question (s, incl. judge) | 15.0 |

## Where failures come from

| Attribution | Count | Meaning |
|---|---|---|
| ok | 54 | answer correct / correctly refused |
| llm_error | 9 | context was sufficient but the LLM answer was wrong/incomplete |
| llm_over_refusal | 2 | context was sufficient but the LLM said not found |
| retrieval_miss | 2 | key facts not in the top-5 context |
| retrieval_partial | 1 | top-5 context had only part of the answer |
| gate_leak | 1 | out-of-KB question passed the score gate and was answered |

## Failures

| id | attribution | gold@ | ctx | verdict | judge reason |
|---|---|---|---|---|---|
| q03 | llm_error | 1 | yes | partial | The system answer uses the menu path 'Inventory Info > Stock Item > Create' from context [1], whereas the reference answer and context [4] specify 'Create > Inventory Masters > Stock Item'; additionally, it omits the 'Category' and 'Statutory/Taxability' fields required by the reference. |
| q07 | llm_error | 2 | yes | partial | The system answer correctly identifies the menu path, debit/credit accounts, and save key, but it omits the specific instruction to set the transaction type to 'Cheque' and enter the cheque number, which is explicitly required in the reference answer. |
| q11 | llm_error | 1 | yes | partial | The system correctly identified F3 as the key to change the company but omitted the additional details (Alt+F3 and Ctrl+F3) provided in the reference answer. |
| q15 | llm_error | 1 | yes | partial | The system answer correctly identifies the key combination (Alt+H) and the subsequent action (Multi Create), but it omits the necessary navigation path (Gateway of Tally > Chart of Accounts > Inventory Masters > Godown) required to reach the state where the shortcut is valid. |
| q17 | llm_error | 1 | yes | partial | The system answer correctly identifies the ledger's function and usage but omits the specific detail that payment is initiated via challan GST PMT-06, which is included in the reference answer. |
| q21 | llm_over_refusal | 3 | yes | refused | The retrieved context contains the definition of CGST (intrastate) and the steps to enter it in a purchase voucher, but the system refused to answer. |
| g07 | llm_error | 2 | yes | partial | The system answer omits the direct shortcut Ctrl+F9 mentioned in the reference answer, although it correctly includes the menu paths and activation steps. |
| g14 | retrieval_miss | None | no | refused | The retrieved context contains steps for adding member companies, creating cost categories, and selecting existing companies, but lacks the specific steps for creating a new company (Alt+K > Create or F3 > Company > Create Company), leading the system to refuse the answer. |
| g15 | llm_error | 1 | yes | partial | The system answer correctly identifies the settings for percentages and gross profit but omits the key constraint mentioned in the reference answer that the 'Show with Gross Profit' option is only available in the horizontal format. |
| g16 | llm_error | 1 | yes | partial | The system answer correctly identifies how to open the Balance Sheet and the underlying method (Avg Cost), but it omits the specific label 'Default' and the F8 key mentioned in the reference answer for changing the valuation. |
| g21 | retrieval_partial | 1 | partial | partial | The retrieved context contains the key for detailed format (Alt+F5) but lacks the specific navigation shortcut (Alt+G) mentioned in the reference answer, leading to a less precise system response. |
| g30 | llm_over_refusal | None | yes | refused | The retrieved context contains the exact steps to enable the discount column (Gateway of Tally > F11 > Inventory > Use Discount column in invoices > Yes), but the system failed to use this information and refused to answer. |
| g31 | retrieval_miss | None | no | ? | The retrieved context lacks specific steps for creating GST-enabled items and selecting the IGST ledger for purchase invoices, and the system refused to answer. |
| g33 | llm_error | 2 | yes | partial | The system answer correctly identifies the menu path but omits the subsequent steps to verify details and export the data in JSON format as specified in the reference answer. |
| n04 | gate_leak | None | None | None |  |
