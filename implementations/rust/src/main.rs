use arrow::array::{Array, AsArray};
use arrow::datatypes::{Float64Type, Int32Type, Int64Type};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

const FEATURE_COUNT: usize = 9;

#[derive(Serialize)]
struct Output {
    language: &'static str,
    mode: &'static str,
    scales: Scales,
    times_s: Times,
    inference_throughput_tps: f64,
    peak_rss_mb: f64,
    quality: Quality,
    checksums: Checksums,
    versions: Versions,
}

#[derive(Serialize)]
struct Scales {
    rows_read: usize,
    rows_clean: usize,
    rows_train: usize,
    rows_test: usize,
}

#[derive(Serialize)]
struct Times {
    ingestion: f64,
    cleaning: f64,
    features: f64,
    split_scale: f64,
    training: f64,
    inference: f64,
    evaluation: f64,
    total: f64,
}

#[derive(Serialize)]
struct Quality {
    auc: f64,
    f1: f64,
    log_loss: f64,
}

#[derive(Serialize)]
struct Checksums {
    features: String,
    predictions: String,
}

#[derive(Serialize)]
struct Versions {
    rust: &'static str,
    parquet: &'static str,
    arrow: &'static str,
}

struct Raw {
    transaction_id: Vec<Option<i64>>,
    customer_id: Vec<Option<i64>>,
    merchant_id: Vec<Option<i32>>,
    amount: Vec<Option<f64>>,
    timestamp: Vec<Option<i64>>,
    country: Vec<Option<String>>,
    payment: Vec<Option<String>>,
    device_id: Vec<Option<i64>>,
    is_fraud: Vec<Option<bool>>,
}

impl Raw {
    fn new() -> Self {
        Self {
            transaction_id: Vec::new(),
            customer_id: Vec::new(),
            merchant_id: Vec::new(),
            amount: Vec::new(),
            timestamp: Vec::new(),
            country: Vec::new(),
            payment: Vec::new(),
            device_id: Vec::new(),
            is_fraud: Vec::new(),
        }
    }
}

struct CleanRow {
    customer_id: Option<i64>,
    merchant_id: Option<i32>,
    amount: f64,
    timestamp: Option<i64>,
    is_risk_country: f64,
    is_crypto: f64,
    is_new_device: f64,
    y: f64,
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// NumPy-compatible round to 9 decimals (round-half-to-even).
#[inline]
fn round9(x: f64) -> f64 {
    (x * 1e9).round_ties_even() / 1e9
}

fn sha_matrix(matrix: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &v in matrix {
        hasher.update(round9(v).to_le_bytes());
    }
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
}

fn peak_rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                return kb / 1024.0;
            }
        }
    }
    0.0
}

/// Polars-compatible float sum (polars_compute::float_sum, STRIPE=16, pairwise blocks of 128).
const STRIPE: usize = 16;
const PAIRWISE_RECURSION_LIMIT: usize = 128;

fn vector_horizontal_sum(mut v: [f64; STRIPE]) -> f64 {
    let mut width = STRIPE;
    while width > 4 {
        for j in 0..width / 2 {
            v[j] += v[width / 2 + j];
        }
        width /= 2;
    }
    (v[0] + v[2]) + (v[1] + v[3])
}

fn sum_block_128(block: &[f64]) -> f64 {
    let mut vsum = [0.0f64; STRIPE];
    for chunk in block.chunks_exact(STRIPE) {
        for j in 0..STRIPE {
            vsum[j] += chunk[j];
        }
    }
    vector_horizontal_sum(vsum)
}

fn pairwise_sum(f: &[f64]) -> f64 {
    debug_assert!(!f.is_empty() && f.len() % PAIRWISE_RECURSION_LIMIT == 0);
    if f.len() == PAIRWISE_RECURSION_LIMIT {
        return sum_block_128(f);
    }
    let blocks = f.len() / PAIRWISE_RECURSION_LIMIT;
    let left_len = (blocks / 2) * PAIRWISE_RECURSION_LIMIT;
    pairwise_sum(&f[..left_len]) + pairwise_sum(&f[left_len..])
}

fn polars_sum(s: &[f64]) -> f64 {
    let remainder = s.len() % PAIRWISE_RECURSION_LIMIT;
    let (rest, main) = s.split_at(remainder);
    let mainsum = if s.len() > remainder { pairwise_sum(main) } else { 0.0 };
    let restsum: f64 = rest.iter().copied().sum();
    mainsum + restsum
}

fn alg_sum(it: impl IntoIterator<Item = f64>) -> f64 {
    it.into_iter().fold(-0.0, |a, b| a.algebraic_add(b))
}

/// Polars-compatible population std (polars_compute::moment::var, ddof=0).
fn polars_std(s: &[f64]) -> f64 {
    let mut weight = 0.0f64;
    let mut mean = 0.0f64;
    let mut dp = 0.0f64;
    for chunk in s.chunks(PAIRWISE_RECURSION_LIMIT) {
        if chunk.is_empty() {
            continue;
        }
        let cw = chunk.len() as f64;
        let cm = alg_sum(chunk.iter().copied()) / cw;
        let cdp = alg_sum(chunk.iter().map(|&xi| (xi - cm) * (xi - cm)));
        if cw == 0.0 {
            continue;
        }
        let new_weight = weight + cw;
        let other_weight_frac = cw / new_weight;
        let delta_mean = cm - mean;
        let new_mean = mean + delta_mean * other_weight_frac;
        dp += cdp + cw * (cm - new_mean) * delta_mean;
        weight = new_weight;
        mean = new_mean;
    }
    if weight == 0.0 {
        return 0.0;
    }
    let var = dp / weight;
    if var < 0.0 { 0.0 } else { var.sqrt() }
}

fn parse_args() -> (PathBuf, Option<PathBuf>, usize, f64, usize, f64) {
    let mut parquet: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut epochs = 20usize;
    let mut lr = 0.01f64;
    let mut batch_size = 4096usize;
    let mut l2 = 0.0001f64;
    let mut args = std::env::args();
    let _prog = args.next();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--parquet" => parquet = Some(PathBuf::from(args.next().expect("--parquet requires a value"))),
            "--out" => out = Some(PathBuf::from(args.next().expect("--out requires a value"))),
            "--epochs" => epochs = args.next().expect("--epochs requires a value").parse().unwrap(),
            "--lr" => lr = args.next().expect("--lr requires a value").parse().unwrap(),
            "--batch-size" => batch_size = args.next().expect("--batch-size requires a value").parse().unwrap(),
            "--l2" => l2 = args.next().expect("--l2 requires a value").parse().unwrap(),
            other => panic!("unknown argument: {other}"),
        }
    }
    let parquet = parquet.expect("--parquet is required");
    (parquet, out, epochs, lr, batch_size, l2)
}

fn main() {
    let t0 = Instant::now();
    let (parquet_path, out_path, epochs, lr, batch_size, l2) = parse_args();

    // --- 1. Ingestion ---
    let t = Instant::now();
    let file = File::open(&parquet_path).expect("open parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet reader builder")
        .with_batch_size(65536)
        .build()
        .expect("parquet reader");
    let mut raw = Raw::new();
    for batch in reader {
        let batch = batch.expect("read batch");
        let n = batch.num_rows();
        let idx = |name: &str| batch.schema().index_of(name).expect("column");
        let tid = batch.column(idx("transaction_id")).as_primitive::<Int64Type>();
        let cid = batch.column(idx("customer_id")).as_primitive::<Int64Type>();
        let mid = batch.column(idx("merchant_id")).as_primitive::<Int32Type>();
        let amt = batch.column(idx("amount")).as_primitive::<Float64Type>();
        let ts = batch.column(idx("transaction_timestamp")).as_primitive::<Int64Type>();
        let country = batch.column(idx("country_code")).as_string::<i32>();
        let payment = batch.column(idx("payment_method")).as_string::<i32>();
        let dev = batch.column(idx("device_id")).as_primitive::<Int64Type>();
        let fraud = batch.column(idx("is_fraud")).as_boolean();
        for i in 0..n {
            raw.transaction_id.push((tid.is_valid(i)).then(|| tid.value(i)));
            raw.customer_id.push((cid.is_valid(i)).then(|| cid.value(i)));
            raw.merchant_id.push((mid.is_valid(i)).then(|| mid.value(i)));
            raw.amount.push((amt.is_valid(i)).then(|| amt.value(i)));
            raw.timestamp.push((ts.is_valid(i)).then(|| ts.value(i)));
            raw.country.push((country.is_valid(i)).then(|| country.value(i).to_string()));
            raw.payment.push((payment.is_valid(i)).then(|| payment.value(i).to_string()));
            raw.device_id.push((dev.is_valid(i)).then(|| dev.value(i)));
            raw.is_fraud.push((fraud.is_valid(i)).then(|| fraud.value(i)));
        }
    }
    let rows_read = raw.amount.len();
    let t_ingest = t.elapsed().as_secs_f64();

    // --- 2. Cleaning ---
    let t = Instant::now();
    let mut seen: HashSet<Option<i64>> = HashSet::with_capacity(rows_read);
    let mut clean: Vec<CleanRow> = Vec::with_capacity(rows_read);
    for i in 0..rows_read {
        let amount = match raw.amount[i] {
            Some(a) if a > 0.0 => a,
            _ => continue,
        };
        let country = match raw.country[i].as_deref() {
            Some(c) => c,
            None => continue,
        };
        let tid = raw.transaction_id[i];
        if !seen.insert(tid) {
            continue;
        }
        let is_risk_country = if country == "NG" || country == "RU" { 1.0 } else { 0.0 };
        let is_crypto = if raw.payment[i].as_deref() == Some("crypto") { 1.0 } else { 0.0 };
        let is_new_device = match raw.device_id[i] {
            Some(d) if d > 300000 => 1.0,
            _ => 0.0,
        };
        clean.push(CleanRow {
            customer_id: raw.customer_id[i],
            merchant_id: raw.merchant_id[i],
            amount,
            timestamp: raw.timestamp[i],
            is_risk_country,
            is_crypto,
            is_new_device,
            y: if raw.is_fraud[i] == Some(true) { 1.0 } else { 0.0 },
        });
    }
    let t_clean = t.elapsed().as_secs_f64();
    drop(raw);

    // --- 3. Features ---
    let t = Instant::now();
    let rows_clean = clean.len();
    let mut cust: HashMap<Option<i64>, Vec<f64>> = HashMap::with_capacity(16384);
    let mut merch: HashMap<Option<i32>, u64> = HashMap::with_capacity(16384);
    let mut amounts = Vec::with_capacity(rows_clean);
    for r in &clean {
        cust.entry(r.customer_id).or_default().push(r.amount);
        *merch.entry(r.merchant_id).or_insert(0) += 1;
        amounts.push(r.amount);
    }
    let mean_amount = polars_sum(&amounts) / rows_clean as f64;
    let std_amount = polars_std(&amounts);

    let mut x_all = vec![0.0f64; rows_clean * FEATURE_COUNT];
    let mut y_all = vec![0.0f64; rows_clean];
    for (i, r) in clean.iter().enumerate() {
        let c_vals = &cust[&r.customer_id];
        let c_count = c_vals.len();
        let c_sum = polars_sum(c_vals);
        let m_count = merch[&r.merchant_id];
        let hour = match r.timestamp {
            Some(ts) => ts.div_euclid(3600) % 24,
            None => 0,
        };
        let base = i * FEATURE_COUNT;
        x_all[base] = r.amount.ln_1p();
        x_all[base + 1] = hour as f64;
        x_all[base + 2] = r.is_risk_country;
        x_all[base + 3] = r.is_crypto;
        x_all[base + 4] = r.is_new_device;
        x_all[base + 5] = c_count as f64;
        x_all[base + 6] = c_sum / c_count as f64;
        x_all[base + 7] = m_count as f64;
        x_all[base + 8] = (r.amount - mean_amount) / std_amount;
        y_all[i] = r.y;
    }
    let feats_checksum = sha_matrix(&x_all);
    let t_feat = t.elapsed().as_secs_f64();
    drop(clean);

    // --- 4. Split and standardization ---
    let t = Instant::now();
    let n_train = (rows_clean as f64 * 0.8) as usize;
    let n_test = rows_clean - n_train;
    let mut mu = [0.0f64; FEATURE_COUNT];
    let mut sd = [0.0f64; FEATURE_COUNT];
    for j in 0..FEATURE_COUNT {
        let mut s = 0.0f64;
        for i in 0..n_train {
            s += x_all[i * FEATURE_COUNT + j];
        }
        mu[j] = s / n_train as f64;
        let mut m2 = 0.0f64;
        for i in 0..n_train {
            let d = x_all[i * FEATURE_COUNT + j] - mu[j];
            m2 += d * d;
        }
        sd[j] = (m2 / n_train as f64).sqrt();
        if sd[j] == 0.0 {
            sd[j] = 1.0;
        }
        for i in 0..rows_clean {
            let k = i * FEATURE_COUNT + j;
            x_all[k] = (x_all[k] - mu[j]) / sd[j];
        }
    }
    let t_split = t.elapsed().as_secs_f64();

    // --- 5. Training ---
    let mut w = [0.0f64; FEATURE_COUNT];
    let mut b = 0.0f64;
    let t = Instant::now();
    for _ in 0..epochs {
        let mut s = 0;
        while s < n_train {
            let end = (s + batch_size).min(n_train);
            let n = end - s;
            let mut grad = [0.0f64; FEATURE_COUNT];
            let mut db = 0.0f64;
            for i in s..end {
                let base = i * FEATURE_COUNT;
                let mut z = b;
                for j in 0..FEATURE_COUNT {
                    z += x_all[base + j] * w[j];
                }
                let err = sigmoid(z) - y_all[i];
                db += err;
                for j in 0..FEATURE_COUNT {
                    grad[j] += x_all[base + j] * err;
                }
            }
            let inv_n = 1.0 / n as f64;
            for j in 0..FEATURE_COUNT {
                w[j] -= lr * (grad[j] * inv_n + l2 * w[j]);
            }
            b -= lr * (db * inv_n);
            s = end;
        }
    }
    let t_train = t.elapsed().as_secs_f64();

    // --- 6. Inference ---
    let t = Instant::now();
    let mut prob = vec![0.0f64; n_test];
    let mut pred = vec![0i64; n_test];
    for k in 0..n_test {
        let base = (n_train + k) * FEATURE_COUNT;
        let mut z = b;
        for j in 0..FEATURE_COUNT {
            z += x_all[base + j] * w[j];
        }
        let p = sigmoid(z);
        prob[k] = p;
        pred[k] = if p >= 0.5 { 1 } else { 0 };
    }
    let t_infer = t.elapsed().as_secs_f64();
    let pred_checksum = sha_matrix(&prob);

    // --- 7. Evaluation ---
    let t = Instant::now();
    // AUC: rank-based with average ties
    let mut order: Vec<(usize, f64)> = (0..n_test).map(|i| (i, prob[i])).collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut ranks = vec![0.0f64; n_test];
    let mut i = 0;
    while i < n_test {
        let mut j = i + 1;
        while j < n_test && order[j].1 == order[i].1 {
            j += 1;
        }
        let avg_rank = (i + j - 1) as f64 / 2.0 + 1.0;
        for k in i..j {
            ranks[order[k].0] = avg_rank;
        }
        i = j;
    }
    let mut n_pos = 0usize;
    let mut sum_pos_ranks = 0.0f64;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    for k in 0..n_test {
        let y = y_all[n_train + k];
        if y == 1.0 {
            n_pos += 1;
            sum_pos_ranks += ranks[k];
        }
        if pred[k] == 1 && y == 1.0 {
            tp += 1;
        } else if pred[k] == 1 {
            fp += 1;
        } else if y == 1.0 {
            fn_ += 1;
        }
    }
    let n_neg = n_test - n_pos;
    let auc = if n_pos == 0 || n_neg == 0 {
        0.0
    } else {
        (sum_pos_ranks - (n_pos * (n_pos + 1)) as f64 / 2.0) / (n_pos * n_neg) as f64
    };
    let denom = 2 * tp + fp + fn_;
    let f1 = if denom == 0 { 0.0 } else { (2 * tp) as f64 / denom as f64 };
    let mut ll_sum = 0.0f64;
    for k in 0..n_test {
        let p = prob[k].clamp(1e-15, 1.0 - 1e-15);
        let y = y_all[n_train + k];
        ll_sum -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
    }
    let log_loss = ll_sum / n_test as f64;
    let t_eval = t.elapsed().as_secs_f64();

    let total = t0.elapsed().as_secs_f64();
    let out = Output {
        language: "rust",
        mode: "core",
        scales: Scales { rows_read, rows_clean, rows_train: n_train, rows_test: n_test },
        times_s: Times {
            ingestion: t_ingest,
            cleaning: t_clean,
            features: t_feat,
            split_scale: t_split,
            training: t_train,
            inference: t_infer,
            evaluation: t_eval,
            total,
        },
        inference_throughput_tps: n_test as f64 / t_infer.max(1e-9),
        peak_rss_mb: peak_rss_mb(),
        quality: Quality { auc, f1, log_loss },
        checksums: Checksums { features: feats_checksum, predictions: pred_checksum },
        versions: Versions {
            rust: env!("RUSTC_VERSION"),
            parquet: "59.3.3",
            arrow: "59.3.3",
        },
    };
    let text = serde_json::to_string_pretty(&out).unwrap() + "\n";
    println!("{text}");
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create output directory");
        }
        std::fs::write(&path, &text).expect("write output");
    }
}
