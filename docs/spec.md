# Pipeline contract (all implementations must match)

## 1. Ingestion
Read `transactions-<scale>.parquet` preserving file row order.

## 2. Cleaning
1. Drop rows where `amount` is null, `amount <= 0`, or `country_code` is null.
2. Drop repeated `transaction_id`, keeping the first occurrence in physical row order (`row_idx`).
3. Cast `amount` to float64, `transaction_timestamp` and `transaction_id` to int64.

## 3. Features (fixed order)
Let `risk_countries = {"NG", "RU"}`.

| # | name | definition |
|---|---|---|
| 0 | `log_amount` | `ln(amount + 1)` |
| 1 | `hour` | `(transaction_timestamp // 3600) % 24` as float64 |
| 2 | `is_risk_country` | 1.0 if `country_code in risk_countries` else 0.0 |
| 3 | `is_crypto` | 1.0 if `payment_method == "crypto"` else 0.0 |
| 4 | `is_new_device` | 1.0 if `device_id` is non-null and `> 300000` else 0.0 |
| 5 | `customer_count` | count of cleaned rows with the same `customer_id` |
| 6 | `customer_amount_mean` | mean `amount` of cleaned rows with the same `customer_id` |
| 7 | `merchant_count` | count of cleaned rows with the same `merchant_id` |
| 8 | `amount_z` | `(amount - mean(amount)) / std(amount)` over cleaned rows (population std) |

Null `device_id` becomes `is_new_device = 0.0`. All features are float64.

## 4. Split and standardization
Temporal split by cleaned row order: first 80% train, last 20% test.
Standardize each feature with mean and population std computed **on train only**;
apply the same statistics to test.

## 5. Training
Logistic regression with mini-batch SGD, no shuffle (deterministic sequential batches):
- 20 epochs, `learning_rate = 0.01`, `batch_size = 4096`, `l2 = 0.0001`
- logits `z = X @ w + b`, loss `mean(log(1 + exp(z)) - y*z) + 0.5*l2*||w||^2`
- gradient `X.T @ (sigmoid(z) - y) / n + l2*w`, `db = mean(sigmoid(z) - y)`
- stable sigmoid: `z >= 0 ? 1/(1+exp(-z)) : exp(z)/(1+exp(z))`
- initialize `w = 0`, `b = 0`

## 6. Inference and evaluation
Probability `p = sigmoid(X_test @ w + b)`; class = `1` if `p >= 0.5` else `0`.
Compute AUC (rank-based, average ties), F1 at 0.5, log loss on test, and
SHA-256 of the feature matrix and predictions (rounded to 9 decimals) for parity.

## 7. Reported metrics
Per-stage wall time (ingestion, cleaning, features, split+scale, training,
inference, evaluation), total time, peak RSS (MB), inference throughput
(transactions/s), rows read/clean/train/test, AUC, F1, log loss, checksums.
Compile time (Telvax) and startup time are reported separately.
