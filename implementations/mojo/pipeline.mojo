"""Core Mojo implementation of the Telvax fraud-detection pipeline.

Implements docs/spec.md directly in Mojo: ingestion (via PyArrow/Python
interop), cleaning, the 9 features, temporal 80/20 split, train-only
standardization, mini-batch logistic-regression SGD, inference, rank-based
metrics, and SHA-256 parity checksums. No ML library is used.
"""

from std.builtin.globals import global_constant
from std.builtin.sort import sort
from std.collections import Dict, List
from std.io.file import open
from std.math import exp, log, log1p, round, sqrt
from std.memory.unsafe import bitcast
from std.os import makedirs
from std.os.path import dirname
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from std.sys import argv
from std.time import perf_counter

comptime N_FEATURES: Int = 9
comptime EPOCHS_DEFAULT: Int = 20
comptime LR_DEFAULT: Float64 = 0.01
comptime BATCH_DEFAULT: Int = 4096
comptime L2_DEFAULT: Float64 = 0.0001


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@fieldwise_init
struct Agg(Copyable):
    var count: Int64
    var sum: Float64


@fieldwise_init
struct Pair(Copyable):
    var p: Float64
    var y: Int8


def pair_less(a: Pair, b: Pair) -> Bool:
    return a.p < b.p


struct Raw:
    var txn_id: List[Int64]
    var customer_id: List[Int64]
    var merchant_id: List[Int32]
    var amount: List[Float64]
    var timestamp: List[Int64]
    var country_code: List[Int32]
    var payment_method: List[Int32]
    var device_id: List[Int64]
    var device_null: List[Int8]
    var label: List[Int8]
    var country_dict: List[String]
    var payment_dict: List[String]

    def __init__(out self):
        self.txn_id = List[Int64]()
        self.customer_id = List[Int64]()
        self.merchant_id = List[Int32]()
        self.amount = List[Float64]()
        self.timestamp = List[Int64]()
        self.country_code = List[Int32]()
        self.payment_method = List[Int32]()
        self.device_id = List[Int64]()
        self.device_null = List[Int8]()
        self.label = List[Int8]()
        self.country_dict = List[String]()
        self.payment_dict = List[String]()


struct Cleaned:
    var customer_id: List[Int64]
    var merchant_id: List[Int64]
    var amount: List[Float64]
    var timestamp: List[Int64]
    var country_code: List[Int32]
    var payment_method: List[Int32]
    var device_id: List[Int64]
    var device_null: List[Int8]
    var label: List[Int8]

    def __init__(out self):
        self.customer_id = List[Int64]()
        self.merchant_id = List[Int64]()
        self.amount = List[Float64]()
        self.timestamp = List[Int64]()
        self.country_code = List[Int32]()
        self.payment_method = List[Int32]()
        self.device_id = List[Int64]()
        self.device_null = List[Int8]()
        self.label = List[Int8]()


struct Features:
    var X: List[Float64]
    var y: List[Int8]

    def __init__(out self):
        self.X = List[Float64]()
        self.y = List[Int8]()


# ---------------------------------------------------------------------------
# SHA-256 (core Mojo, used for the parity checksums)
# ---------------------------------------------------------------------------


def add32(a: UInt32, b: UInt32) -> UInt32:
    return UInt32((UInt64(a) + UInt64(b)) & 0xFFFFFFFF)


def bswap32(x: UInt32) -> UInt32:
    return (
        ((x & 0x000000FF) << 24)
        | ((x & 0x0000FF00) << 8)
        | ((x >> 8) & 0x0000FF00)
        | (x >> 24)
    )


def rotr32(x: UInt32, n: UInt64) -> UInt32:
    var sh = UInt32(n)
    return (x >> sh) | (x << (UInt32(32) - sh))


def sigma0(x: UInt32) -> UInt32:
    return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3)


def sigma1(x: UInt32) -> UInt32:
    return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10)


def big_sigma0(x: UInt32) -> UInt32:
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)


def big_sigma1(x: UInt32) -> UInt32:
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25)


def ch(x: UInt32, y: UInt32, z: UInt32) -> UInt32:
    return (x & y) ^ (~x & z)


def maj(x: UInt32, y: UInt32, z: UInt32) -> UInt32:
    return (x & y) ^ (x & z) ^ (y & z)


comptime K_SHA: Array[UInt32, 64] = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]


struct Sha256:
    var h: List[UInt32]
    var w: List[UInt32]
    var words: Array[UInt64, 8]
    var nwords: Int
    var total_bytes: UInt64

    def __init__(out self):
        self.h = List[UInt32](
            length=8,
            fill_with=lambda (i: Int) -> UInt32: UInt32(
                0x6A09E667
                if i == 0
                else 0xBB67AE85
                if i == 1
                else 0x3C6EF372
                if i == 2
                else 0xA54FF53A
                if i == 3
                else 0x510E527F
                if i == 4
                else 0x9B05688C
                if i == 5
                else 0x1F83D9AB
                if i == 6
                else 0x5BE0CD19
            ),
        )
        self.w = List[UInt32](length=64, fill=0)
        self.words = Array[UInt64, 8](fill=0)
        self.nwords = 0
        self.total_bytes = 0

    def compress_words(mut self):
        ref k = global_constant[K_SHA]()
        for i in range(8):
            self.w[2 * i] = bswap32(UInt32(self.words[i] & 0xFFFFFFFF))
            self.w[2 * i + 1] = bswap32(UInt32((self.words[i] >> 32) & 0xFFFFFFFF))
        for i in range(16, 64):
            self.w[i] = add32(
                add32(add32(sigma1(self.w[i - 2]), self.w[i - 7]), sigma0(self.w[i - 15])),
                self.w[i - 16],
            )
        var a = self.h[0]
        var b = self.h[1]
        var c = self.h[2]
        var d = self.h[3]
        var e = self.h[4]
        var f = self.h[5]
        var g = self.h[6]
        var h = self.h[7]
        for i in range(64):
            var t1 = add32(
                add32(add32(add32(h, big_sigma1(e)), ch(e, f, g)), k[i]), self.w[i]
            )
            var t2 = add32(big_sigma0(a), maj(a, b, c))
            h = g
            g = f
            f = e
            e = add32(d, t1)
            d = c
            c = b
            b = a
            a = add32(t1, t2)
        self.h[0] = add32(self.h[0], a)
        self.h[1] = add32(self.h[1], b)
        self.h[2] = add32(self.h[2], c)
        self.h[3] = add32(self.h[3], d)
        self.h[4] = add32(self.h[4], e)
        self.h[5] = add32(self.h[5], f)
        self.h[6] = add32(self.h[6], g)
        self.h[7] = add32(self.h[7], h)

    def update_u64_le(mut self, bits: UInt64):
        self.total_bytes += 8
        self.words[self.nwords] = bits
        self.nwords += 1
        if self.nwords == 8:
            self.compress_words()
            self.nwords = 0

    def set_length_word(mut self, bit_len: UInt64):
        self.words[7] = 0
        for k in range(8):
            self.words[7] |= UInt64((bit_len >> UInt64(8 * k)) & 0xFF) << UInt64(8 * (7 - k))

    def hexdigest(mut self) -> String:
        var bit_len = self.total_bytes * 8
        for i in range(self.nwords, 8):
            self.words[i] = 0
        var pos = self.nwords * 8
        if pos >= 56:
            # 0x80 and the 8-byte length cannot fit in the same 64-byte block.
            self.words[pos // 8] |= UInt64(0x80) << UInt64(8 * (pos % 8))
            self.compress_words()
            for i in range(8):
                self.words[i] = 0
            self.set_length_word(bit_len)
            self.compress_words()
        else:
            self.set_length_word(bit_len)
            self.words[pos // 8] |= UInt64(0x80) << UInt64(8 * (pos % 8))
            self.compress_words()
        var digits = "0123456789abcdef"
        var out = String(capacity_bytes=64)
        for i in range(8):
            var v = self.h[i]
            for k in range(7, -1, -1):
                out += digits[byte=Int((v >> UInt32(4 * k)) & 0xF)]
        return out^

def round9(x: Float64) -> Float64:
    """Round half-to-even to 9 decimals (matches numpy.round(x, 9))."""
    return round(x, 9)


def sha_rounded_matrix(arr: List[Float64]) -> String:
    var hasher = Sha256()
    for i in range(len(arr)):
        var bits: UInt64 = bitcast[.uint64](SIMD[.float64, 1](round9(arr[i])))[0]
        hasher.update_u64_le(bits)
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def copy_numpy[dtype: DType](obj: PythonObject) raises -> List[Scalar[dtype]]:
    var view = from_numpy_array[dtype](obj)
    var out = List[Scalar[dtype]](capacity=len(view))
    out.extend(view)
    return out^


def ingest(path: String) raises -> Raw:
    var pa = Python.import_module("pyarrow")
    var pq = Python.import_module("pyarrow.parquet")
    var pc = Python.import_module("pyarrow.compute")
    var table = pq.read_table(path)
    var raw = Raw()

    raw.txn_id = copy_numpy[.int64](
        table.column("transaction_id").to_numpy(zero_copy_only=False)
    )
    raw.customer_id = copy_numpy[.int64](
        table.column("customer_id").to_numpy(zero_copy_only=False)
    )
    raw.merchant_id = copy_numpy[.int32](
        table.column("merchant_id").to_numpy(zero_copy_only=False)
    )
    # Nulls in a float64 Arrow column decode to NaN.
    raw.amount = copy_numpy[.float64](
        table.column("amount").to_numpy(zero_copy_only=False)
    )
    raw.timestamp = copy_numpy[.int64](
        table.column("transaction_timestamp").to_numpy(zero_copy_only=False)
    )
    raw.label = copy_numpy[.int8](
        pc.cast(table.column("is_fraud"), pa.int8()).to_numpy(zero_copy_only=False)
    )

    # String columns are dictionary-encoded by Arrow to keep Python interop
    # bulk (one NumPy conversion per column); nulls map to sentinel code
    # len(dictionary). All semantic comparisons happen in Mojo below.
    var cc = pc.dictionary_encode(table.column("country_code").combine_chunks())
    var cc_dict = cc.dictionary.to_pylist()
    var cc_null = Int(py=len(cc_dict))
    for j in range(cc_null):
        raw.country_dict.append(String(py=cc_dict[j]))
    raw.country_code = copy_numpy[.int32](
        pc.fill_null(cc.indices, cc_null)
        .cast(pa.int32())
        .to_numpy(zero_copy_only=False)
    )

    var pm = pc.dictionary_encode(table.column("payment_method").combine_chunks())
    var pm_dict = pm.dictionary.to_pylist()
    var pm_len = Int(py=len(pm_dict))
    for j in range(pm_len):
        raw.payment_dict.append(String(py=pm_dict[j]))
    raw.payment_method = copy_numpy[.int32](
        pc.fill_null(pm.indices, pm_len)
        .cast(pa.int32())
        .to_numpy(zero_copy_only=False)
    )

    var dev = table.column("device_id").combine_chunks()
    raw.device_null = copy_numpy[.int8](
        pc.cast(pc.is_null(dev), pa.int8()).to_numpy(zero_copy_only=False)
    )
    raw.device_id = copy_numpy[.int64](
        pc.cast(pc.fill_null(dev, 0), pa.int64()).to_numpy(zero_copy_only=False)
    )
    return raw^


def clean(raw: Raw) raises -> Cleaned:
    var out = Cleaned()
    var n = len(raw.txn_id)
    var seen = Dict[Int64, Int8](capacity=max(16, n))
    var country_null_code = Int32(len(raw.country_dict))

    for i in range(n):
        var a = raw.amount[i]
        # NaN (null amount) fails a > 0.0.
        if not (a > 0.0):
            continue
        if raw.country_code[i] >= country_null_code:
            continue
        var tid = raw.txn_id[i]
        if tid in seen:
            continue
        seen[tid] = 1
        out.amount.append(a)
        out.timestamp.append(raw.timestamp[i])
        out.customer_id.append(raw.customer_id[i])
        out.merchant_id.append(Int64(raw.merchant_id[i]))
        out.country_code.append(raw.country_code[i])
        out.payment_method.append(raw.payment_method[i])
        out.device_id.append(raw.device_id[i])
        out.device_null.append(raw.device_null[i])
        out.label.append(raw.label[i])
    return out^


# Polars-compatible deterministic reductions for exact feature parity.
# Polars-compute uses a 16-lane striped sum with 128-element pairwise blocks
# for float sums, and a 128-chunk VarState accumulator for variance.
def horizontal_sum(mut v: Array[Float64, 16]) -> Float64:
    var w = 16
    while w > 4:
        for j in range(w // 2):
            v[j] += v[w // 2 + j]
        w //= 2
    return (v[0] + v[2]) + (v[1] + v[3])


def pairwise_sum_128(ref arr: List[Float64], start: Int, n: Int) -> Float64:
    if n == 128:
        var acc = Array[Float64, 16](fill=0.0)
        for k in range(8):
            var off = start + k * 16
            for j in range(16):
                acc[j] += arr[off + j]
        return horizontal_sum(acc)
    var blocks = n // 128
    var left = (blocks // 2) * 128
    return pairwise_sum_128(arr, start, left) + pairwise_sum_128(
        arr, start + left, n - left
    )


def polars_sum(ref arr: List[Float64], start: Int, n: Int) -> Float64:
    var rem = n % 128
    var rest = 0.0
    for i in range(start, start + rem):
        rest += arr[i]
    var main = 0.0 if n <= rem else pairwise_sum_128(arr, start + rem, n - rem)
    return main + rest


def neumaier_add(total: Float64, comp: Float64, x: Float64) -> Tuple[Float64, Float64]:
    var t = total + x
    var c = comp + ((total - t) + x if abs(total) >= abs(x) else (x - t) + total)
    return t, c


def neumaier_sum3(a: Float64, b: Float64, c: Float64) -> Float64:
    var total = 0.0
    var comp = 0.0
    total, comp = neumaier_add(total, comp, a)
    total, comp = neumaier_add(total, comp, b)
    total, comp = neumaier_add(total, comp, c)
    return total + comp


def polars_std_pop(ref arr: List[Float64], n: Int) -> Float64:
    var weight = 0.0
    var mean = 0.0
    var dp = 0.0
    var i = 0
    while i < n:
        var cn = min(128, n - i)
        var s = -0.0
        for k in range(i, i + cn):
            s += arr[k]
        var m = s / Float64(cn)
        var ss = -0.0
        for k in range(i, i + cn):
            var d = arr[k] - m
            ss += d * d
        if weight > 0.0:
            var nw = weight + Float64(cn)
            var frac = Float64(cn) / nw
            var dm = m - mean
            var nm = mean + dm * frac
            var corr = Float64(cn) * (m - nm) * dm
            dp = neumaier_sum3(dp, ss, corr)
            weight = nw
            mean = nm
        else:
            weight = Float64(cn)
            mean = m
            dp = ss
        i += 128
    var v = dp / weight
    return sqrt(v if v > 0.0 else 0.0)


def compute_features(c: Cleaned, raw: Raw) raises -> Features:
    var n = len(c.amount)
    var feats = Features()
    feats.X = List[Float64](length=n * N_FEATURES, fill=0.0)
    feats.y = List[Int8](length=n, fill=0)

    var country_risk = List[Bool](capacity=len(raw.country_dict))
    for s in raw.country_dict:
        country_risk.append(s == "NG" or s == "RU")
    var payment_crypto = List[Bool](capacity=len(raw.payment_dict))
    for s in raw.payment_dict:
        payment_crypto.append(s == "crypto")

    var cust = Dict[Int64, Agg](capacity=max(16, n))
    for i in range(n):
        var cid = c.customer_id[i]
        var agg = cust.get(cid, Agg(0, 0.0))
        agg.count += 1
        agg.sum += c.amount[i]
        cust[cid] = agg^

    var merch = Dict[Int64, Int64](capacity=max(16, n))
    for i in range(n):
        var mid = c.merchant_id[i]
        var cnt = merch.get(mid, Int64(0))
        merch[mid] = cnt + 1

    var mean_a = polars_sum(c.amount, 0, n) / Float64(n)
    var std_a = polars_std_pop(c.amount, n)

    for i in range(n):
        var base = i * N_FEATURES
        feats.X[base + 0] = log1p(c.amount[i])
        feats.X[base + 1] = Float64((c.timestamp[i] // 3600) % 24)
        feats.X[base + 2] = 1.0 if country_risk[Int(c.country_code[i])] else 0.0
        feats.X[base + 3] = 1.0 if payment_crypto[Int(c.payment_method[i])] else 0.0
        feats.X[base + 4] = (
            1.0 if (c.device_null[i] == 0 and c.device_id[i] > 300000) else 0.0
        )
        var ca = cust.get(c.customer_id[i], Agg(0, 0.0))
        feats.X[base + 5] = Float64(ca.count)
        feats.X[base + 6] = ca.sum / Float64(ca.count)
        feats.X[base + 7] = Float64(merch.get(c.merchant_id[i], Int64(0)))
        feats.X[base + 8] = (c.amount[i] - mean_a) / std_a
        feats.y[i] = c.label[i]
    return feats^


def sigmoid(z: Float64) -> Float64:
    if z >= 0.0:
        return 1.0 / (1.0 + exp(-z))
    var ez = exp(z)
    return ez / (1.0 + ez)


def standardize_split(
    feats: Features,
) raises -> Tuple[List[Float64], List[Float64], List[Int8], List[Int8]]:
    var n = len(feats.y)
    var n_train = Int(Float64(n) * 0.8)
    var mu = List[Float64](length=N_FEATURES, fill=0.0)
    var sd = List[Float64](length=N_FEATURES, fill=0.0)

    for j in range(N_FEATURES):
        var s = 0.0
        for i in range(n_train):
            s += feats.X[i * N_FEATURES + j]
        mu[j] = s / Float64(n_train)
        var ss = 0.0
        for i in range(n_train):
            var d = feats.X[i * N_FEATURES + j] - mu[j]
            ss += d * d
        var v = sqrt(ss / Float64(n_train))
        sd[j] = v if v != 0.0 else 1.0

    var X_tr = List[Float64](length=n_train * N_FEATURES, fill=0.0)
    for i in range(n_train):
        for j in range(N_FEATURES):
            var idx = i * N_FEATURES + j
            X_tr[idx] = (feats.X[idx] - mu[j]) / sd[j]
    var y_tr = List[Int8]()
    for i in range(n_train):
        y_tr.append(feats.y[i])

    var n_test = n - n_train
    var X_te = List[Float64](length=n_test * N_FEATURES, fill=0.0)
    for i in range(n_test):
        for j in range(N_FEATURES):
            var idx = (n_train + i) * N_FEATURES + j
            X_te[i * N_FEATURES + j] = (feats.X[idx] - mu[j]) / sd[j]
    var y_te = List[Int8]()
    for i in range(n_train, n):
        y_te.append(feats.y[i])
    return X_tr^, X_te^, y_tr^, y_te^


def train(
    X_tr: List[Float64], y_tr: List[Int8], epochs: Int, lr: Float64, batch: Int, l2: Float64
) raises -> Tuple[List[Float64], Float64]:
    var n_train = len(y_tr)
    var w = List[Float64](length=N_FEATURES, fill=0.0)
    var b = 0.0
    var grad = List[Float64](length=N_FEATURES, fill=0.0)
    for _ in range(epochs):
        var s = 0
        while s < n_train:
            var nb = min(batch, n_train - s)
            for j in range(N_FEATURES):
                grad[j] = 0.0
            var err_sum = 0.0
            for i in range(s, s + nb):
                var base = i * N_FEATURES
                var z = b
                for j in range(N_FEATURES):
                    z += X_tr[base + j] * w[j]
                var e = sigmoid(z) - Float64(y_tr[i])
                err_sum += e
                for j in range(N_FEATURES):
                    grad[j] += X_tr[base + j] * e
            var inv_n = 1.0 / Float64(nb)
            for j in range(N_FEATURES):
                w[j] -= lr * (grad[j] * inv_n + l2 * w[j])
            b -= lr * (err_sum * inv_n)
            s += batch
    return w^, b


def infer(X_te: List[Float64], w: List[Float64], b: Float64) raises -> List[Float64]:
    var n_test = len(X_te) // N_FEATURES
    var prob = List[Float64](length=n_test, fill=0.0)
    for i in range(n_test):
        var base = i * N_FEATURES
        var z = b
        for j in range(N_FEATURES):
            z += X_te[base + j] * w[j]
        prob[i] = sigmoid(z)
    return prob^


def evaluate(prob: List[Float64], y: List[Int8]) raises -> Tuple[Float64, Float64, Float64]:
    var n = len(prob)
    var pairs = List[Pair](capacity=n)
    var n_pos = Int64(0)
    var tp = Int64(0)
    var fp = Int64(0)
    var fn_cnt = Int64(0)
    var ll_sum = 0.0
    for i in range(n):
        var p = prob[i]
        var yi = y[i]
        pairs.append(Pair(p, yi))
        if yi == 1:
            n_pos += 1
        var pred = 1 if p >= 0.5 else 0
        if pred == 1 and yi == 1:
            tp += 1
        elif pred == 1 and yi == 0:
            fp += 1
        elif pred == 0 and yi == 1:
            fn_cnt += 1
        var pc = p if p > 1e-15 else 1e-15
        if pc > 1.0 - 1e-15:
            pc = 1.0 - 1e-15
        ll_sum -= Float64(yi) * log(pc) + Float64(1 - yi) * log(1.0 - pc)
    var log_loss = ll_sum / Float64(n)

    # Rank-based AUC with average ties (Mann-Whitney U formulation).
    sort(pairs, pair_less)
    var sum_pos_ranks = 0.0
    var i = 0
    while i < n:
        var j = i + 1
        while j < n and pairs[j].p == pairs[i].p:
            j += 1
        var avg_rank = Float64(i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k].y == 1:
                sum_pos_ranks += avg_rank
        i = j
    var n_neg = Int64(n) - n_pos
    var auc = 0.0
    if n_pos > 0 and n_neg > 0:
        auc = (sum_pos_ranks - Float64(n_pos * (n_pos + 1)) / 2.0) / Float64(
            n_pos * n_neg
        )
    var f1_denom = 2 * tp + fp + fn_cnt
    var f1 = 0.0 if f1_denom == 0 else Float64(2 * tp) / Float64(f1_denom)
    return auc, f1, log_loss


# ---------------------------------------------------------------------------
# CLI and reporting
# ---------------------------------------------------------------------------


def parse_args() raises -> Tuple[String, String, Int, Float64, Int, Float64]:
    var parquet = ""
    var out = ""
    var epochs = EPOCHS_DEFAULT
    var lr = LR_DEFAULT
    var batch = BATCH_DEFAULT
    var l2 = L2_DEFAULT
    var args = argv()
    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == "--parquet" and i + 1 < len(args):
            parquet = String(args[i + 1])
            i += 2
        elif arg == "--out" and i + 1 < len(args):
            out = String(args[i + 1])
            i += 2
        elif arg == "--epochs" and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 2
        elif arg == "--lr" and i + 1 < len(args):
            lr = Float64(String(args[i + 1]))
            i += 2
        elif arg == "--batch-size" and i + 1 < len(args):
            batch = Int(String(args[i + 1]))
            i += 2
        elif arg == "--l2" and i + 1 < len(args):
            l2 = Float64(String(args[i + 1]))
            i += 2
        else:
            i += 1
    if parquet.byte_length() == 0:
        raise Error("usage: pipeline.mojo --parquet <file> [--out <json>]")
    return parquet^, out^, epochs, lr, batch, l2


def main() raises:
    var parquet, out_path, epochs, lr, batch, l2 = parse_args()
    var t0 = perf_counter()

    var t = perf_counter()
    var raw = ingest(parquet)
    var t_ingest = perf_counter() - t
    var rows_read = len(raw.txn_id)

    t = perf_counter()
    var c = clean(raw)
    var t_clean = perf_counter() - t
    var rows_clean = len(c.amount)

    t = perf_counter()
    var feats = compute_features(c, raw)
    var t_feat = perf_counter() - t
    t = perf_counter()
    var X_tr, X_te, y_tr, y_te = standardize_split(feats)
    var t_split = perf_counter() - t
    var n_train = len(y_tr)
    var n_test = len(y_te)

    t = perf_counter()
    var w, b = train(X_tr, y_tr, epochs, lr, batch, l2)
    var t_train = perf_counter() - t

    t = perf_counter()
    var prob = infer(X_te, w, b)
    var t_infer = perf_counter() - t

    t = perf_counter()
    var auc, f1, ll = evaluate(prob, y_te)
    var features_sha = sha_rounded_matrix(feats.X)
    var predictions_sha = sha_rounded_matrix(prob)
    var t_eval = perf_counter() - t

    var total = perf_counter() - t0
    var resource = Python.import_module("resource")
    var sys = Python.import_module("sys")
    var pyarrow = Python.import_module("pyarrow")
    var scale = 1024.0 * 1024.0 if String(py=sys.platform) == "darwin" else 1024.0
    var peak_mb = Float64(py=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / scale

    var json = Python.import_module("json")
    var py_out: PythonObject = {
        "language": "mojo",
        "mode": "core",
        "scales": {
            "rows_read": rows_read,
            "rows_clean": rows_clean,
            "rows_train": n_train,
            "rows_test": n_test,
        },
        "times_s": {
            "ingestion": t_ingest,
            "cleaning": t_clean,
            "features": t_feat,
            "split_scale": t_split,
            "training": t_train,
            "inference": t_infer,
            "evaluation": t_eval,
            "total": total,
        },
        "inference_throughput_tps": Float64(n_test) / max(t_infer, 1e-9),
        "peak_rss_mb": peak_mb,
        "quality": {"auc": auc, "f1": f1, "log_loss": ll},
        "checksums": {"features": features_sha, "predictions": predictions_sha},
        "versions": {
            "mojo": "1.3.0",
            "python": String(py=sys.version.split()[0]),
            "pyarrow": String(py=pyarrow.__version__),
        },
    }
    var text = String(py=json.dumps(py_out, indent=2)) + "\n"
    print(text, end="")
    if out_path.byte_length() > 0:
        var parent = String(dirname(out_path))
        if parent.byte_length() > 0:
            makedirs(parent, exist_ok=True)
        var file = open(out_path, "w")
        file.write_string(text)
