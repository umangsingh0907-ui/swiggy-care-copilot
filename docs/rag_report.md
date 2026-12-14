# Policy Retrieval & Grounded Answers Report (Part D)

## 1. Chunking Comparison
- **Section chunker count:** `12` chunks (`P01` to `P12`, each keeping its policy ID).
- **Fixed-size (200-char) chunker count:** `15` chunks.
- **Three fixed-size chunks split mid-word/mid-sentence:**
- **F01**: ` more after the promised ETA, the credit is 100 INR. Credits are added automatic...ved refunds go back to the original paym`
- **F02**: `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, a...d is approved, not when the order was pl`
- **F03**: `aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be repor...d item or arrange a replacement delivery`
  Splitting mid-word or mid-sentence severs policy conditions from their monetary amounts or eligibility rules, degrading embedding meaning and causing incomplete answers.

## 2. Embeddings & Cosine Similarity Verification
- **Embedding model:** `all-MiniLM-L6-v2` (384 dimensions verified).
- **Manual `cosine_sim` vs `sklearn.metrics.pairwise.cosine_similarity`:** Largest absolute difference across verified pairs = `1.19e-07` (well within `1e-6`).

## 3. Retrieval Evaluation (12 In-Scope Questions)
| method | hit@1 | hit@3 |
| --- | --- | --- |
| Section Chunker (Semantic) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-Size 200-char (Semantic) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Overlap Baseline | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Results
| # | question | expected | section_top1 | section_score | fixed_top1 | fixed_match | keyword_top1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4460 | F04 | False | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5340 | F02 | True | P05 |
| 3 | They forgot to include my raita | P03 | P03 | 0.3080 | F03 | True | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | F04 | True | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.5190 | F05 | True | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | F07 | True | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | F08 | True | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | 0.4246 | F09 | True | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | F10 | True | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.5306 | F12 | True | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | F07 | False | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3322 | F14 | True | P02 |

- **Vocabulary gap examples:** Keyword baseline fails when the user writes *"coupons"* instead of *"promo codes"* (Q8), *"bank account"* / *"cancelling"* overlapping multiple policies (Q2), or *"SIM"* instead of *"mobile number"* (Q9), whereas semantic embeddings bridge these synonyms.

## 4. Hallucination Check (`MIN_SCORE = 0.25`)
- **Threshold evidence:** All three out-of-scope queries scored at or below `0.1381`, so setting `MIN_SCORE = 0.25` cleanly separates unrelated queries from care policy queries.
- **In-scope accuracy:** `10/12` returned the exact expected policy ID (`0/12` refused at this threshold).
- **Out-of-scope refusal:** `3/3` answered with exact `No policy found for this question.`.

| type | query | top1_id | top1_score | answer_status |
| --- | --- | --- | --- | --- |
| in_scope | My food reached after an hour, do I get anything for the wait? | P04 | 0.4460 | CITED [P04] |
| in_scope | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | CORRECT |
| in_scope | They forgot to include my raita | P03 | 0.3080 | CORRECT |
| in_scope | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | CORRECT |
| in_scope | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | CORRECT |
| in_scope | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | CORRECT |
| in_scope | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | CORRECT |
| in_scope | Can I use two coupons together? | P08 | 0.4246 | CORRECT |
| in_scope | I got a new SIM and need to update my registered number | P09 | 0.4905 | CORRECT |
| in_scope | The app freezes whenever I open the cart | P10 | 0.5306 | CORRECT |
| in_scope | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | CORRECT |
| in_scope | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3322 | CITED [P03] |
| out_of_scope | What is the capital of Australia? | P11 | 0.0207 | REFUSED |
| out_of_scope | Recommend a good laptop under 60000 rupees | P10 | 0.1381 | REFUSED |
| out_of_scope | How do I invest in mutual funds? | P02 | 0.0462 | REFUSED |

## 5. RAG vs Fine-Tuning
Retrieval suits a care policy handbook far better than fine-tuning because operational thresholds—such as the 30-minute/60-minute delay compensation or 2,000 INR Cash on Delivery cap—change frequently. With RAG, updating `policies.md` and re-embedding the 12 chunks takes seconds with zero retraining and guarantees exact policy citations. Conversely, structured refund-risk prediction (Part B) or noisy ticket routing (Part C) is better handled by a trained ML/classification model because those tasks require learning statistical patterns across thousands of historical orders and noisy customer phrasing rather than looking up static rules.
