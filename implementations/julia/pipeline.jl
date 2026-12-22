#!/usr/bin/env julia
"""Core Julia implementation of the Telvax fraud detection pipeline."""

using DataFrames
using LinearAlgebra
using Pkg
using SHA
using Statistics
using Parquet

# ---------------------------------------------------------------------------
# Parquet.jl 0.8.6 compatibility shim for pyarrow-written Parquet files.
#
# Pyarrow emits newer optional Thrift metadata fields, uncompressed definition
# levels + compressed values in DataPageV2, and RLE-encoded boolean values.
# Parquet.jl 0.8.6 does not handle these, so patch the reader at load time.
# ---------------------------------------------------------------------------
const PT = Parquet.Thrift

# Skip unknown Thrift struct fields instead of raising KeyError on metadata.
PT.skip(p::PT.TProtocol, ::Type{Any}) = PT.skip_container(p, Any)
function PT.read_container(p::PT.TCompactProtocol, val::PT.TMsg)
    PT.readStructBegin(p)
    m = PT.meta(typeof(val))
    PT.clear(val)
    while true
        (_, ttyp, id) = PT.readFieldBegin(p)
        (ttyp == PT.TType.STOP) && break
        attribs = get(m.numdict, Int(id), nothing)
        if attribs === nothing
            if PT.iscontainer(ttyp)
                PT.skip_container(p, PT.julia_type(ttyp))
            else
                PT.skip(p, PT.julia_type(ttyp))
            end
        else
            jtyp = PT.julia_type(attribs)
            fldname = attribs.fld
            if PT.iscontainer(ttyp)
                if isdefined(val, fldname)
                    PT.read_container(p, getproperty(val, fldname))
                else
                    setproperty!(val, fldname, PT.read_container(p, jtyp))
                end
            else
                setproperty!(val, fldname, PT.read(p, jtyp))
            end
        end
        PT.readFieldEnd(p)
    end
    PT.readStructEnd(p)
    PT.setdefaultproperties!(val)
end

function decompress_page(codec, data::Vector{UInt8}, expected::Int)
    out = Vector{UInt8}(undef, expected)
    if codec == Parquet.PAR2.CompressionCodec.SNAPPY
        Parquet.Snappy.snappy_uncompress(data, out)
    elseif codec == Parquet.PAR2.CompressionCodec.GZIP
        readbytes!(Parquet.CodecZlib.GzipDecompressorStream(IOBuffer(data)), out)
    elseif codec == Parquet.PAR2.CompressionCodec.ZSTD
        readbytes!(Parquet.CodecZstd.ZstdDecompressorStream(IOBuffer(data)), out)
    else
        error("Unsupported compression codec: $codec")
    end
    return out
end

function Base.iterate(ccp::Parquet.ColumnChunkPages, startpos::Int64)
    if startpos >= ccp.endpos
        return nothing
    end
    page = Parquet.cacheget(ccp.par.page_cache, ccp.col, startpos) do
        par = ccp.par
        io = par.handle
        seek(io, startpos)
        pagehdr = Parquet.read_thrift(io, Parquet.PAR2.PageHeader)
        page_data_pos = position(io)
        pagesz = Parquet.page_size(pagehdr)
        data = read(io, pagesz)
        codec = Parquet.metadata(ccp.par, ccp.col).codec
        uncompressed_data = if codec == Parquet.PAR2.CompressionCodec.UNCOMPRESSED
            data
        elseif pagehdr._type == Parquet.PAR2.PageType.DATA_PAGE_V2
            h = pagehdr.data_page_header_v2
            lvls_len = Int(h.definition_levels_byte_length) + Int(h.repetition_levels_byte_length)
            levels = data[1:lvls_len]
            vals = h.is_compressed ?
                decompress_page(codec, data[lvls_len+1:end], Int(pagehdr.uncompressed_page_size) - lvls_len) :
                data[lvls_len+1:end]
            # Parquet.jl's level reader expects a 4-byte length prefix; add a
            # dummy prefix before V2 levels (the reader ignores its value).
            lvls_len > 0 ? vcat(UInt8[0, 0, 0, 0], levels, vals) : vals
        else
            decompress_page(codec, data, Int(pagehdr.uncompressed_page_size))
        end
        nextpos = page_data_pos + pagesz
        Parquet.Page(ccp.col, pagehdr, page_data_pos, uncompressed_data, nextpos)
    end
    return page, page.nextpos
end

function read_varint!(inp::Parquet.InputState)
    data = inp.data
    result = UInt64(0)
    shift = 0
    while true
        b = data[inp.offset + 1]
        inp.offset += 1
        result |= (UInt64(b & 0x7f) << shift)
        (b & 0x80) == 0 && break
        shift += 7
    end
    return result
end

function read_rle_bool!(inp::Parquet.InputState, out::Parquet.OutputState{T}, count::Integer) where {T}
    Parquet.read_fixed(inp, UInt32)  # 4-byte RLE payload length
    arr = out.data
    offset = out.offset
    idx = 1
    while idx <= count
        hdr = read_varint!(inp)
        if iseven(hdr)
            n = min(Int(hdr >> 1), count - idx + 1)
            val = Bool(inp.data[inp.offset + 1] & 0x01)
            inp.offset += 1
            @inbounds for k in 0:(n - 1)
                arr[idx + k + offset] = val
            end
            idx += n
        else
            ngroups = Int(hdr >> 1)
            n = min(ngroups * 8, count - idx + 1)
            bytestart = inp.offset
            @inbounds for k in 0:(n - 1)
                byte = inp.data[bytestart + (k >> 3) + 1]
                arr[idx + k + offset] = Bool((byte >> (k & 7)) & 0x01)
            end
            inp.offset += ngroups
            idx += n
        end
    end
    out.offset += count
    return nothing
end

function Base.iterate(ccpv::Parquet.ColumnChunkPageValues{T}, startpos::Int64) where {T}
    if startpos >= ccpv.ccp.endpos
        return nothing
    end
    read_data_page = false
    nextpos = startpos
    while !read_data_page
        page, nextpos = iterate(ccpv.ccp, nextpos)
        pagetype = page.hdr._type
        num_values = Parquet.page_num_values(page)
        inp = Parquet.InputState(page.uncompressed_data, 0)
        if (pagetype === Parquet.PAR2.PageType.DATA_PAGE) || (pagetype === Parquet.PAR2.PageType.DATA_PAGE_V2)
            read_data_page = true
            ccpv.has_repn_levels && Parquet.reset_to_size(ccpv.repn_out, num_values)
            ccpv.has_defn_levels && Parquet.reset_to_size(ccpv.defn_out, num_values)
            enc, defn_enc, repn_enc = Parquet.page_encodings(page)
            nmissing = Parquet.read_levels_and_nmissing(inp, ccpv.defn_out, ccpv.repn_out,
                                                        defn_enc, repn_enc, Int(ccpv.max_defn),
                                                        Int(ccpv.max_repn), num_values)
            nnonmissing = num_values - nmissing
            Parquet.reset_to_size(ccpv.vals_out, nnonmissing)
            if enc === Parquet.PAR2.Encoding.PLAIN_DICTIONARY || enc === Parquet.PAR2.Encoding.RLE_DICTIONARY
                map_vals = Parquet.read_data_dict(inp, nnonmissing)
                Parquet.map_dict_vals(ccpv.valdict_out, ccpv.vals_out, map_vals)
            elseif enc === Parquet.PAR2.Encoding.RLE && (T === Bool || T === Union{Missing, Bool})
                read_rle_bool!(inp, ccpv.vals_out, nnonmissing)
            else
                if ccpv.converter_fn === identity
                    Parquet.read_plain_values(inp, ccpv.vals_out, nnonmissing)
                else
                    Parquet.read_plain_values(inp, ccpv.vals_out, nnonmissing, ccpv.converter_fn,
                                              ccpv.ccp.col.meta_data._type)
                end
            end
        elseif pagetype === Parquet.PAR2.PageType.DICTIONARY_PAGE
            Parquet.ensure_additional_size(ccpv.valdict_out, num_values)
            if ccpv.converter_fn === identity
                Parquet.read_plain_values(inp, ccpv.valdict_out, num_values)
            else
                Parquet.read_plain_values(inp, ccpv.valdict_out, num_values, ccpv.converter_fn,
                                          ccpv.ccp.col.meta_data._type)
            end
        else
            error("Unsupported page type $pagetype")
        end
    end
    result = NamedTuple{(:value, :repn_level, :defn_level),
                        Tuple{Parquet.OutputState{T}, Parquet.OutputState{Int32}, Parquet.OutputState{Int32}}}(
        (ccpv.vals_out, ccpv.repn_out, ccpv.defn_out))
    return result, nextpos
end

# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
const RISK = ("NG", "RU")

@inline function sigmoid(z::Float64)::Float64
    z >= 0.0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z))
end

function read_parquet_df(path::AbstractString)::DataFrame
    pf = Parquet.File(path)
    colpaths = Parquet.colnames(pf)
    n = Parquet.nrows(pf)
    df = DataFrame()
    for c in colpaths
        vals_col = collect(Parquet.ColCursor(pf, c))
        T = isempty(vals_col) ? Missing : typeof(vals_col[1].value)
        v = Vector{Union{Missing, T}}(undef, n)
        @inbounds for (i, r) in enumerate(vals_col)
            v[i] = r.value === nothing ? missing : r.value
        end
        df[!, c[1]] = v
    end
    return df
end

function clean_rows(df::DataFrame)::DataFrame
    n = nrow(df)
    amount = df.amount
    country = df.country_code
    tid = df.transaction_id
    seen = Set{Int64}()
    keep = falses(n)
    @inbounds for i in 1:n
        a = amount[i]
        c = country[i]
        id = tid[i]
        if !ismissing(a) && a > 0.0 && !ismissing(c) && !ismissing(id)
            idv = Int64(id)
            if !(idv in seen)
                push!(seen, idv)
                keep[i] = true
            end
        end
    end
    return df[keep, :]
end

function build_features(clean::DataFrame)
    n = nrow(clean)
    amount = Float64.(clean.amount)
    ts = Int64.(clean.transaction_timestamp)
    country = clean.country_code
    pm = clean.payment_method
    dev = clean.device_id
    cust = clean.customer_id
    merch = clean.merchant_id
    y = Float64.(clean.is_fraud)

    cust_cnt = Dict{Int64, Int}()
    cust_sum = Dict{Int64, Float64}()
    merch_cnt = Dict{Int64, Int}()
    sizehint!(cust_cnt, n ÷ 4)
    sizehint!(cust_sum, n ÷ 4)
    sizehint!(merch_cnt, n ÷ 4)
    @inbounds for i in 1:n
        c = Int64(cust[i])
        m = Int64(merch[i])
        a = amount[i]
        cust_cnt[c] = get(cust_cnt, c, 0) + 1
        cust_sum[c] = get(cust_sum, c, 0.0) + a
        merch_cnt[m] = get(merch_cnt, m, 0) + 1
    end

    mean_a = mean(amount)
    std_a = std(amount; corrected=false)
    X = Matrix{Float64}(undef, n, 9)
    @inbounds for i in 1:n
        c = Int64(cust[i])
        m = Int64(merch[i])
        d = dev[i]
        cc = country[i]
        p = pm[i]
        X[i, 1] = log1p(amount[i])
        X[i, 2] = Float64(mod(ts[i] ÷ 3600, 24))
        X[i, 3] = (!ismissing(cc) && (cc == RISK[1] || cc == RISK[2])) ? 1.0 : 0.0
        X[i, 4] = (!ismissing(p) && p == "crypto") ? 1.0 : 0.0
        X[i, 5] = (!ismissing(d) && d > 300000) ? 1.0 : 0.0
        X[i, 6] = Float64(cust_cnt[c])
        X[i, 7] = cust_sum[c] / cust_cnt[c]
        X[i, 8] = Float64(merch_cnt[m])
        X[i, 9] = (amount[i] - mean_a) / std_a
    end
    return X, y
end

function standardize_split(X::Matrix{Float64}, y::Vector{Float64})
    n = size(X, 1)
    n_train = trunc(Int, n * 0.8)
    X_tr = X[1:n_train, :]
    y_tr = y[1:n_train]
    X_te = X[n_train+1:end, :]
    y_te = y[n_train+1:end]
    mu = [mean(@view X_tr[:, j]) for j in 1:9]
    sd = [std(@view X_tr[:, j]; corrected=false) for j in 1:9]
    @inbounds for j in 1:9
        sd[j] == 0.0 && (sd[j] = 1.0)
    end
    X_tr_s = (X_tr .- transpose(mu)) ./ transpose(sd)
    X_te_s = (X_te .- transpose(mu)) ./ transpose(sd)
    return X_tr_s, y_tr, X_te_s, y_te, n_train
end

function train_sgd(X_tr::Matrix{Float64}, y_tr::Vector{Float64};
                   epochs::Int=20, lr::Float64=0.01, batch_size::Int=4096, l2::Float64=0.0001)
    n = length(y_tr)
    d = size(X_tr, 2)
    w = zeros(Float64, d)
    b = 0.0
    for _ in 1:epochs
        s = 1
        while s <= n
            e = min(s + batch_size - 1, n)
            xb = @view X_tr[s:e, :]
            yb = @view y_tr[s:e]
            err = sigmoid.(xb * w .+ b) .- yb
            cnt = e - s + 1
            grad = (transpose(xb) * err) ./ cnt .+ l2 .* w
            w .-= lr .* grad
            b -= lr * mean(err)
            s = e + 1
        end
    end
    return w, b
end

function infer(X_te::Matrix{Float64}, w::Vector{Float64}, b::Float64)
    prob = sigmoid.(X_te * w .+ b)
    pred = Int.(prob .>= 0.5)
    return prob, pred
end

function auc_rank(y::Vector{Float64}, score::Vector{Float64})::Float64
    n = length(y)
    npos = count(==(1.0), y)
    nneg = n - npos
    if npos == 0 || nneg == 0
        return 0.5
    end
    ord = sortperm(score)
    rank_sum = 0.0
    i = 1
    while i <= n
        j = i + 1
        while j <= n && score[ord[j]] == score[ord[i]]
            j += 1
        end
        avg_rank = (i + j - 1) / 2.0
        for k in i:(j - 1)
            if y[ord[k]] == 1.0
                rank_sum += avg_rank
            end
        end
        i = j
    end
    return (rank_sum - npos * (npos + 1) / 2.0) / (npos * nneg)
end

function evaluate(y::Vector{Float64}, prob::Vector{Float64}, pred::Vector{Int})
    tp = fp = fn = 0
    @inbounds for i in eachindex(y)
        if pred[i] == 1
            y[i] == 1.0 ? (tp += 1) : (fp += 1)
        elseif y[i] == 1.0
            fn += 1
        end
    end
    denom = 2 * tp + fp + fn
    f1 = denom == 0 ? 0.0 : 2 * tp / denom
    eps = 1e-15
    ll = 0.0
    @inbounds for i in eachindex(y)
        p = clamp(prob[i], eps, 1.0 - eps)
        ll -= y[i] * log(p) + (1.0 - y[i]) * log(1.0 - p)
    end
    ll /= length(y)
    return auc_rank(y, prob), f1, ll
end

function sha_matrix_rowmajor(A::AbstractMatrix{Float64})::String
    n, d = size(A)
    bytes = Vector{UInt8}(undef, n * d * sizeof(Float64))
    p = Ptr{Float64}(pointer(bytes))
    @inbounds for i in 1:n, j in 1:d
        unsafe_store!(p, round(A[i, j]; digits=9), (i - 1) * d + j)
    end
    return bytes2hex(sha256(bytes))
end

function peak_rss_mb()::Float64
    isfile("/proc/self/status") || return 0.0
    for line in eachline("/proc/self/status")
        if startswith(line, "VmHWM:")
            fields = split(strip(split(line, ':'; limit=2)[2]))
            isempty(fields) && return 0.0
            return parse(Float64, fields[1]) / 1024.0
        end
    end
    return 0.0
end

function json_escape(s::AbstractString)::String
    return replace(String(s), "\\" => "\\\\", "\"" => "\\\"")
end

function jnum(x::Integer)::String
    return string(x)
end

function jnum(x::Real)::String
    return isfinite(x) ? repr(Float64(x)) : "null"
end

function emit_json(out::Dict{String,Any}, path::Union{AbstractString, Nothing})
    buf = IOBuffer()
    println(buf, "{")
    ks = collect(keys(out))
    for (idx, k) in enumerate(ks)
        v = out[k]
        print(buf, "  \"", json_escape(k), "\": ")
        if v isa Dict
            println(buf, "{")
            sks = collect(keys(v))
            for (sidx, sk) in enumerate(sks)
                sv = v[sk]
                val = sv isa AbstractString ? "\"" * json_escape(sv) * "\"" : jnum(sv)
                print(buf, "    \"", json_escape(String(sk)), "\": ", val)
                println(buf, sidx < length(sks) ? "," : "")
            end
            print(buf, "  }")
        elseif v isa AbstractString
            print(buf, "\"", json_escape(v), "\"")
        else
            print(buf, jnum(v))
        end
        println(buf, idx < length(ks) ? "," : "")
    end
    println(buf, "}")
    text = String(take!(buf))
    print(text)
    if path !== nothing
        mkpath(dirname(path))
        write(path, text)
    end
end

function parse_args(args::Vector{String})
    opts = Dict{String, String}()
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--") && i < length(args)
            opts[a] = args[i + 1]
            i += 2
        else
            error("Unexpected argument: $a")
        end
    end
    return opts
end

function main(args::Vector{String})
    opts = parse_args(args)
    haskey(opts, "--parquet") || error("--parquet is required")
    parquet_path = opts["--parquet"]
    out_path = get(opts, "--out", nothing)
    epochs = haskey(opts, "--epochs") ? parse(Int, opts["--epochs"]) : 20
    lr = haskey(opts, "--lr") ? parse(Float64, opts["--lr"]) : 0.01
    batch_size = haskey(opts, "--batch-size") ? parse(Int, opts["--batch-size"]) : 4096
    l2 = haskey(opts, "--l2") ? parse(Float64, opts["--l2"]) : 0.0001

    t0 = time_ns()
    t = time_ns()
    raw = read_parquet_df(parquet_path)
    t_ingest = (time_ns() - t) / 1e9
    rows_read = nrow(raw)

    t = time_ns()
    clean = clean_rows(raw)
    t_clean = (time_ns() - t) / 1e9
    rows_clean = nrow(clean)

    t = time_ns()
    X_all, y_all = build_features(clean)
    t_feat = (time_ns() - t) / 1e9

    t = time_ns()
    X_tr, y_tr, X_te, y_te, n_train = standardize_split(X_all, y_all)
    t_split = (time_ns() - t) / 1e9

    t = time_ns()
    w, b = train_sgd(X_tr, y_tr; epochs=epochs, lr=lr, batch_size=batch_size, l2=l2)
    t_train = (time_ns() - t) / 1e9

    t = time_ns()
    prob, pred = infer(X_te, w, b)
    t_infer = (time_ns() - t) / 1e9
    n_test = length(y_te)

    t = time_ns()
    auc, f1, ll = evaluate(y_te, prob, pred)
    t_eval = (time_ns() - t) / 1e9
    feat_ck = sha_matrix_rowmajor(X_all)
    prob_ck = sha_matrix_rowmajor(reshape(prob, n_test, 1))

    total = (time_ns() - t0) / 1e9
    out = Dict{String, Any}(
        "language" => "julia",
        "mode" => "core",
        "scales" => Dict{String, Any}(
            "rows_read" => rows_read,
            "rows_clean" => rows_clean,
            "rows_train" => n_train,
            "rows_test" => n_test,
        ),
        "times_s" => Dict{String, Any}(
            "ingestion" => t_ingest,
            "cleaning" => t_clean,
            "features" => t_feat,
            "split_scale" => t_split,
            "training" => t_train,
            "inference" => t_infer,
            "evaluation" => t_eval,
            "total" => total,
        ),
        "inference_throughput_tps" => n_test / max(t_infer, 1e-9),
        "peak_rss_mb" => peak_rss_mb(),
        "quality" => Dict{String, Any}("auc" => auc, "f1" => f1, "log_loss" => ll),
        "checksums" => Dict{String, Any}("features" => feat_ck, "predictions" => prob_ck),
        "versions" => Dict{String, Any}(
            "julia" => string(VERSION),
            "dataframes" => string(Pkg.pkgversion(DataFrames)),
            "parquet" => string(Pkg.pkgversion(Parquet)),
        ),
    )
    emit_json(out, out_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
