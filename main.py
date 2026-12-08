import os


def mitm_solve(cap, items, lb):
    vb = sum(v for _, v in items).bit_length() + 1
    mask = (1 << vb) - 1
    items_s = sorted(items, reverse=True)
    mid = len(items_s) >> 1
    halves = []
    for sub in (items_s[:mid], items_s[mid:]):
        arr = [0]
        for w, v in sub:
            delta = (w << vb) | v
            limit = (cap - w + 1) << vb
            if arr[-1] < limit:
                sl = arr
            else:
                lo, hi = 0, len(arr)
                while lo < hi:
                    m = (lo + hi) >> 1
                    if arr[m] < limit:
                        lo = m + 1
                    else:
                        hi = m
                sl = arr[:lo]
            if sl:
                arr.extend([x + delta for x in sl])
                arr.sort()
        halves.append(arr)
    left, right = halves
    pareto_r = [0]
    max_rv = 0
    for x in right:
        val = x & mask
        if val > max_rv:
            max_rv = val
            pareto_r.append(x)
    best = lb
    min_lv = best - max_rv
    idx = len(pareto_r) - 1
    cap_lim = (cap + 1) << vb
    for lx in left:
        lv = lx & mask
        if lv <= min_lv:
            continue
        rj = pareto_r[idx]
        while lx + rj >= cap_lim:
            idx -= 1
            rj = pareto_r[idx]
        cand = lv + (rj & mask)
        if cand > best:
            best = cand
            min_lv = best - max_rv
    return best


def swar_dp(cap, uw, uv, sv, mv, cache):
    bits = (sv + mv).bit_length() + 1
    cfg = cache.get((cap, bits))
    if cfg is None:
        g0 = ((1 << ((cap + 1) * bits)) - 1) // ((1 << bits) - 1)
        sb = (1 << (bits - 1)) * g0
        cache[(cap, bits)] = cfg = (bits, g0, sb)
    bits, g0, sb = cfg
    dp = 0
    sh = bits - 1
    for w, v in zip(uw, uv):
        cand = (dp + v * g0) >> (w * bits)
        win = ((cand | sb) - dp) & sb
        dp ^= (dp ^ cand) & (win - (win >> sh))
    return dp & ((1 << bits) - 1)


def value_dp(cap, items, ub_v, lb):
    buckets = {}
    for w, v in items:
        buckets.setdefault(v, []).append(w)
    kept = []
    tot_w = tot_v = 0
    for v in sorted(buckets):
        acc = 0
        for w in sorted(buckets[v]):
            acc += w
            if acc > cap:
                break
            kept.append((v, w))
            tot_w += w
            tot_v += v
    if tot_w <= cap:
        return max(lb, tot_v)
    top_v = min(ub_v, tot_v)
    dp = [0] + [cap + 1] * top_v
    cur = 0
    for v, w in kept:
        nxt = min(top_v, cur + v)
        for s in range(nxt, v - 1, -1):
            nw = dp[s - v] + w
            if nw < dp[s]:
                dp[s] = nw
        cur = nxt
    for s in range(top_v, lb, -1):
        if dp[s] <= cap:
            return s
    return lb


def bnb_solve(cap, items, lb):
    n = len(items)
    pw, pv = [0] * (n + 1), [0] * (n + 1)
    sw = sv = 0
    for i, (w, v) in enumerate(items):
        sw += w
        sv += v
        pw[i + 1], pv[i + 1] = sw, sv
    best = lb
    nodes = 0
    stk = [(0, 0, 0)]
    while stk:
        idx, cw, cv = stk.pop()
        if cv > best:
            best = cv
        nodes += 1
        if nodes > 250:
            return best, False
        if idx >= n:
            continue
        rem_c = cap - cw
        if pw[n] - pw[idx] <= rem_c:
            best = max(best, cv + pv[n] - pv[idx])
            continue
        lo, hi = idx, n
        target = pw[idx] + rem_c
        while lo < hi:
            m = (lo + hi + 1) >> 1
            if pw[m] <= target:
                lo = m
            else:
                hi = m - 1
        if cv + pv[lo] - pv[idx] + ((target - pw[lo]) * items[lo][1]) // items[lo][0] <= best:
            continue
        w, v = items[idx]
        stk.append((idx + 1, cw, cv))
        if w <= rem_c:
            stk.append((idx + 1, cw + w, cv + v))
    return best, True


def solve(n, cap, ws, vs, cache):
    if n == 0 or cap <= 0:
        return 0
    if n > 40 and max(ws) <= cap and sum(ws) <= cap:
        return sum(vs)
    base = 0
    if n > 4 * cap and cap <= 5000 and n * cap > 4000:
        bkt = [[] for _ in range(cap + 1)]
        for w, v in zip(ws, vs):
            if v > 0:
                if w == 0:
                    base += v
                elif w <= cap:
                    bkt[w].append(v)
        ws, vs = [], []
        for w, lst in enumerate(bkt):
            if lst:
                lim = cap // w
                if len(lst) > lim:
                    lst.sort(reverse=True)
                    del lst[lim:]
                ws.extend([w] * len(lst))
                vs.extend(lst)
    uw, uv = [], []
    sw = sv = mv = 0
    for w, v in zip(ws, vs):
        if v > 0:
            if w == 0:
                base += v
            elif w <= cap:
                uw.append(w)
                uv.append(v)
                sw += w
                sv += v
                if v > mv:
                    mv = v
    if not uw:
        return base
    if sw <= cap:
        return base + sv
    m = len(uw)
    if m * cap <= 4000:
        return base + swar_dp(cap, uw, uv, sv, mv, cache)
    key_fn = (lambda x: x[1] / x[0]) if mv * cap < (1 << 50) else (lambda x: (x[1] << 128) // x[0])
    items = sorted(zip(uw, uv), key=key_fn, reverse=True)
    cw = cv = cw_p = cv_p = 0
    brk = -1
    for i, (w, v) in enumerate(items):
        if cw + w <= cap:
            cw += w
            cv += v
            if brk < 0:
                cw_p += w
                cv_p += v
        elif brk < 0:
            brk = i
    lb = max(cv, mv)
    if m <= 32:
        ans, done = bnb_solve(cap, items, lb)
        return base + (ans if done else mitm_solve(cap, items, ans))
    lam_w, lam_v = items[brk]
    ub_lp = cv_p + ((cap - cw_p) * lam_v) // lam_w
    if lb >= ub_lp:
        return base + lb
    reds = [v * lam_w - w * lam_v for w, v in items]
    gap = sum(r for r in reds if r > 0) + cap * lam_v - lam_w * (lb + 1)
    if gap < 0:
        return base + lb
    fix_w = fix_v = 0
    core = []
    for (w, v), r in zip(items, reds):
        if r > gap:
            fix_w += w
            fix_v += v
        elif r >= -gap:
            core.append((w, v))
    if fix_w > cap:
        return base + lb
    rem_cap = cap - fix_w
    core = [(w, v) for w, v in core if w <= rem_cap]
    if not core or sum(w for w, _ in core) <= rem_cap:
        return base + max(lb, fix_v + sum(v for _, v in core))
    core_sv = sum(v for _, v in core)
    core_mv = max(v for _, v in core)
    sub_lb = max(0, lb - fix_v)
    mc = len(core)
    if rem_cap <= 1200 and mc * rem_cap <= 25000:
        best_sub = swar_dp(rem_cap, [w for w, _ in core], [v for _, v in core], core_sv, core_mv, cache)
    elif mc <= 32:
        ans, done = bnb_solve(rem_cap, core, max(sub_lb, core_mv))
        best_sub = ans if done else mitm_solve(rem_cap, core, ans)
    elif mc * core_sv <= 2_500_000 and rem_cap > core_sv:
        best_sub = value_dp(rem_cap, core, ub_lp - fix_v, sub_lb)
    elif mc * rem_cap <= 2_500_000:
        best_sub = swar_dp(rem_cap, [w for w, _ in core], [v for _, v in core], core_sv, core_mv, cache)
    else:
        best_sub = value_dp(rem_cap, core, ub_lp - fix_v, sub_lb)
    return base + max(lb, fix_v + best_sub)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_name = next(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    with open(os.path.join(in_dir, in_name), "rb") as f:
        tok = list(map(int, f.read().split()))
    t_cnt = tok[0]
    pos = 1
    out = [0] * t_cnt
    cache = {}
    for tc in range(t_cnt):
        n = tok[pos]
        cap = tok[pos + 1]
        pos += 2
        end = pos + (n << 1)
        out[tc] = solve(n, cap, tok[pos:end:2], tok[pos + 1:end:2], cache)
        pos = end
    with open(os.path.join(out_dir, in_name[:-3] + ".out"), "wb") as f:
        f.write(("\n".join(map(str, out)) + "\n").encode())


if __name__ == "__main__":
    main()
