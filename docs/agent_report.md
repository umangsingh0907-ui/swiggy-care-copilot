# Care Agent Report (Part E)

## 1. Tool Routing Rule Table
| Condition | Action / Tools Called |
| --- | --- |
| Empty/whitespace or malformed order ID | No tool called; polite refusal |
| Key-fact recall (`"remind me"`, `"my name"`) | Read `Memory.key_facts` via `.get()`; `[MEMORY]` first |
| Earlier-turn recall (`"earlier"`, `"what did i ask"`) | Call `Memory.recall(query, k=2)`; `[MEMORY]` first |
| Valid `ORDxxxxxx` (or remembered ID on lateness/comp query) | `get_order_details` -> stop if not found; else `check_delay_compensation` + `predict_refund_risk` |
| Policy / general care query (no order ID) | `search_policy(query)` -> `mock_llm` with `MIN_SCORE` check |

## 2. Validation & Refusal Cases
| case | message | tools_called | answer |
| --- | --- | --- | --- |
| Malformed ID | Where is ORD00026? | none | The order ID 'ORD00026' appears invalid. Please provide an order ID starting with 'ORD' followed by 6 digits (for example, ORD000266). |
| Empty message |     | none | Please enter a message so I can help with your order or policy question. |
| Unknown ID | Order ORD999999 never arrived | get_order_details | Sorry, I could not find order ORD999999. Please double-check your order ID. |

## 3. 12-Turn Scripted Session Transcript (`MAX_CONTEXT_TOKENS = 150`)
| turn | user_text | answer | tools_called | buffer_tokens | older_dropped | recalled |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! How can I help with your order or care policy question today? [MEMORY] | none | 23 | False |  |
| 2 | My order ORD000266 was very late. | Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under policy P01, the late-delivery compensation is INR 100. Refund risk probability is 0.805. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 58 | False |  |
| 3 | Will I get any compensation for it? | Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under policy P01, the late-delivery compensation is INR 100. Refund risk probability is 0.805. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 94 | False |  |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 147 | False |  |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 124 | True |  |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 130 | True |  |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 115 | True |  |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 148 | True |  |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 131 | True |  |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 134 | True |  |
| 11 | Remind me which order I complained about and what is my name? | Customer name is Aarav (from Pune), and the last order complained about is ORD000266. [MEMORY] | memory_key_facts | 120 | True |  |
| 12 | What did I ask earlier about changing my number? | In turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?". [MEMORY] | memory_recall | 145 | True | turn 6 (score=0.5552) |

- **Memory supply note:** Turn 3 uses `key_facts['last_order_id']` (`ORD000266`); Turn 11 answers from `key_facts` (`Aarav`, `ORD000266`) after older turns are dropped from the 150-token buffer view; Turn 12 answers from `vector_memory.recall()` matching Turn 6.

## 4. Eight-Scenario Evaluation
| matches | # | message | tools_called | compensation | expected | answer |
| --- | --- | --- | --- | --- | --- | --- |
| True | 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | INR 100 | delay 104, INR 100, policy P01 | Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under policy P01, the late-delivery compensation is INR 100. Refund risk probability is 0.805. [P01] |
| True | 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | INR 50 | delay 58, INR 50, policy P01 | Order ORD000047 had a delay of 58 minutes (promised 41 min, actual 99 min). Under policy P01, the late-delivery compensation is INR 50. Refund risk probability is 0.3434. [P01] |
| True | 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | INR 50 | delay 30, INR 50, policy P01 | Order ORD000009 had a delay of 30 minutes (promised 37 min, actual 67 min). Under policy P01, the late-delivery compensation is INR 50. Refund risk probability is 0.2703. [P01] |
| True | 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | INR 0 | delay 29, INR 0 | Order ORD000001 had a delay of 29 minutes (promised 31 min, actual 60 min). Under policy P01, the late-delivery compensation is INR 0. Refund risk probability is 0.1425. [P01] |
| True | 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | INR 0 | delay 8, INR 0 | Order ORD000002 had a delay of 8 minutes (promised 29 min, actual 37 min). Under policy P01, the late-delivery compensation is INR 0. Refund risk probability is 0.0814. [P01] |
| True | 6 | ORD999999 never reached me | get_order_details | - | only get_order_details called, polite refusal | Sorry, I could not find order ORD999999. Please double-check your order ID. |
| True | 7 | Where is ORD00026? | none | - | malformed ID rejected, no tool called | The order ID 'ORD00026' appears invalid. Please provide an order ID starting with 'ORD' followed by 6 digits (for example, ORD000266). |
| True | 8 | How long does a card refund take? | search_policy | - | no order ID, search_policy used, policy P02 cited | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |

## 5. Single Agent vs Multi-Agent Design
A single Perceive-Reason-Act-Observe agent is ideal here because the care workflow has only four deterministic tools, fast local latency, and shared session memory without conflicting sub-goals. Splitting into multiple agents would add unnecessary orchestration overhead for straightforward lookups. I would split into multiple agents only when domain complexity, latency, or compliance isolation grows—for example: (1) a **Triage & Order Agent** handling ticket classification, order lookup, and refund-risk scoring; (2) a **Policy RAG Agent** dedicated to handbook retrieval and grounded citations; and (3) an **Escalation/Supervisor Agent** receiving structured order IDs, risk flags, and policy citations to approve high-value credits.
