import os


def search_hs(ranked, num, lo, cur, rem, val, state):
    state[1] += 1
    if state[1] > 72:
        return False
    while cur < num and ranked[cur][1] <= rem:
        rem -= ranked[cur][1]
        val += ranked[cur][2]
        cur += 1
    if state[1] == 1:
        state[2:] = [cur, rem, val]
    if val > state[0]:
        state[0] = val
    if cur == num or rem * ranked[cur][2] < (state[0] - val + 1) * ranked[cur][1]:
        return True
    _, wb, vb = ranked[cur]
    for nxt in range(cur + 1, num):
        _, wn, vn = ranked[nxt]
        if rem * vn < (state[0] - val + 1) * wn:
            break
        if wn <= rem:
            if not search_hs(ranked, num, nxt, nxt, rem, val, state):
                return False
            break
    for idx in range(cur - 1, lo - 1, -1):
        _, wk, vk = ranked[idx]
        if (rem + wk) * vb >= (state[0] - val + vk + 1) * wb:
            if not search_hs(ranked, num, idx + 1, cur, rem + wk, val - vk, state):
                return False
    return True


def solve_case(weights, values, capacity):
    if sum(weights) <= capacity:
        return sum(values)
    if capacity <= 2000 and len(weights) > capacity * 2:
        buckets = [[] for _ in range(capacity + 1)]
        for w, v in zip(weights, values):
            if w <= capacity and v:
                buckets[w].append(v)
        items = [(w, v) for w in range(1, capacity + 1) for v in sorted(buckets[w], reverse=True)[: capacity // w]]
    else:
        items = [(w, v) for w, v in zip(weights, values) if w <= capacity and v]
    if not items:
        return 0
    if sum([w for w, _ in items]) <= capacity:
        return sum([v for _, v in items])
    if capacity <= 16384:
        ranked = [(v / w, w, v) for w, v in items]
    else:
        ranked = [((v << 80) // w, w, v) for w, v in items]
    ranked.sort(reverse=True)
    num = len(ranked)
    state = [0, 0, 0, 0, 0]
    if search_hs(ranked, num, 0, 0, capacity, 0, state):
        return state[0]
    best, _, brk, rem0, av = state
    _, bw, bv = ranked[brk]
    thresh = bw * (av - best - 1) + bv * rem0
    if thresh < 0:
        return best
    fix_w = fix_v = 0
    for _, w, v in ranked[:brk]:
        if v * bw - w * bv > thresh:
            fix_w += w
            fix_v += v
    rem_cap = capacity - fix_w
    core = [(w, v) for _, w, v in ranked if w <= rem_cap and abs(v * bw - w * bv) <= thresh]
    m = len(core)
    core_w = sum([w for w, _ in core])
    core_v = sum([v for _, v in core])
    if m == 0 or core_w <= rem_cap:
        return max(best, fix_v + core_v)
    if m * rem_cap <= 60000 or (m > 30 and m * rem_cap <= 2000000):
        sh = core_v.bit_length()
        bits = sh + 1
        ones = ((1 << ((rem_cap + 1) * bits)) - 1) // ((1 << bits) - 1)
        sbit, dp = ones << sh, 0
        for w, v in core:
            cand = (dp + v * ones) >> (w * bits)
            win = ((cand | sbit) - dp) & sbit
            dp ^= (dp ^ cand) & (win - (win >> sh))
        return max(best, fix_v + (dp & ((1 << sh) - 1)))
    vbits = core_v.bit_length()
    vmask = (1 << vbits) - 1
    cap_lim = (rem_cap + 1) << vbits
    packed = sorted([(w << vbits) | v for w, v in core], reverse=True)
    halves = []
    for sub in (packed[::2], packed[1::2]):
        pts = [0]
        for item in sub:
            lim = cap_lim - item
            if lim > 0:
                pts = sorted(pts + [x + item for x in pts if x < lim])
                top = -1
                pts = [x for x in pts if (x & vmask) > top and (top := x & vmask) >= 0]
        halves.append(pts)
    right = halves[1]
    pos, ans = len(right) - 1, 0
    for lcur in halves[0]:
        lval = lcur & vmask
        rlim = cap_lim - lcur + lval
        while right[pos] >= rlim:
            pos -= 1
        ans = max(ans, lval + (right[pos] & vmask))
    return max(best, fix_v + ans)


in_dir = os.getenv("MAKEFUN_INPUT_DIR", "/input")
out_dir = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
for name in os.listdir(in_dir):
    if name.endswith(".in"):
        tokens = list(map(int, open(in_dir + "/" + name, "rb").read().split()))
        pos, answers = 1, []
        for _ in range(tokens[0]):
            cnt, cap = tokens[pos], tokens[pos + 1]
            pos += 2
            end = pos + cnt * 2
            answers.append(str(solve_case(tokens[pos:end:2], tokens[pos + 1 : end : 2], cap)) if cnt and cap else "0")
            pos = end
        open(out_dir + "/" + name[:-3] + ".out", "w").write("\n".join(answers) + "\n")
