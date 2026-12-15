# API Log & Batch vs Real-Time Benchmark (Part F)

## Server Start Command
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Real Request/Response Logs
### POST /predict-risk (valid 1) (`200`, `626.08 ms`)
**Request:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
**Response:**
```json
{
  "order_id": "ORD001627",
  "risk_probability": 0.259663,
  "risk_threshold": 0.2,
  "flag": true,
  "is_high_risk": true
}
```
### POST /predict-risk (valid 2) (`200`, `45.60 ms`)
**Request:**
```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD001259",
  "risk_probability": 0.035015,
  "risk_threshold": 0.2,
  "flag": false,
  "is_high_risk": false
}
```
### POST /predict-risk (invalid) (`422`, `2.34 ms`)
**Request:**
```json
{
  "order_id": "ORD000001"
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    }
  ]
}
```
### POST /triage (valid 1) (`200`, `17.59 ms`)
**Request:**
```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```
**Response:**
```json
{
  "category": "late_delivery",
  "confidence": 0.587995
}
```
### POST /triage (valid 2) (`200`, `10.16 ms`)
**Request:**
```json
{
  "ticket_text": "money debited from upi but order not confirmed"
}
```
**Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.781585
}
```
### POST /triage (invalid) (`422`, `4.23 ms`)
**Request:**
```json
{
  "ticket_text": ""
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```
### POST /ask (valid 1) (`200`, `3733.46 ms`)
**Request:**
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo1"
}
```
**Response:**
```json
{
  "session_id": "demo1",
  "answer": "Order ORD000266 had a delay of 104 minutes (promised 30 min, actual 134 min). Under policy P01, the late-delivery compensation is INR 100. Refund risk probability is 0.805. [P01]",
  "trace": [
    {
      "thought": "Valid order ID 'ORD000266' detected (category=wrong_or_missing_item); fetch order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Check P01 compensation for the confirmed order.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Check refund risk score for proactive care routing.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.805,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```
### POST /ask (valid 2) (`200`, `109.65 ms`)
**Request:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo1"
}
```
**Response:**
```json
{
  "session_id": "demo1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID found (classified as refund_status, conf=0.34); search care policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "chunk_id": "P02",
          "score": 0.7222
        },
        {
          "chunk_id": "P01",
          "score": 0.379
        },
        {
          "chunk_id": "P05",
          "score": 0.3724
        }
      ]
    }
  ]
}
```
### POST /ask (invalid) (`422`, `2.56 ms`)
**Request:**
```json
{
  "message": "",
  "session_id": "demo1"
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```


## Batch vs Real-Time Prediction Timing
| Mode | Scope | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| `predict_one` (real-time) | 100 orders (average) | 3655.56 | 36.5556 |
| `predict_batch` (vectorized) | 4,000 orders (1 batch) | 65.00 | 0.0162 |

- **Use-case split:** Use `predict_one` for live, interactive care workflows—such as scoring an order during an active `/ask` chat or when a customer opens a ticket—where sub-50 ms single-order latency is needed. Use `predict_batch` for scheduled, offline jobs—such as a nightly proactive sweep across all active/recent orders to flag high-refund-risk deliveries before customers complain—because vectorizing feature engineering and model inference across thousands of rows cuts per-order overhead dramatically.
