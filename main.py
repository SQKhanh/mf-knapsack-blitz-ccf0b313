import os


def solve_mitm(capacity, items, lower_bound):
    count = len(items)
    mid = count >> 1
    total_val = sum(val for _, val in items)
    v_bits = total_val.bit_length() + 1
    v_mask = (1 << v_bits) - 1
    w_limit = (capacity + 1) << v_bits

    def build_half(subset):
        states = [0]
        dense = False
        for step_idx, (weight, val) in enumerate(subset):
            packed = (weight << v_bits) | val
            if dense:
                states += [entry + packed for entry in states]
                continue
            rem_cap = capacity - weight
            shifted = []
            shifted_add = shifted.append
            for entry in states:
                if (entry >> v_bits) > rem_cap:
                    break
                shifted_add(entry + packed)
            merged = []
            merged_add = merged.append
            idx_a = 0
            idx_b = 0
            len_a = len(states)
            len_b = len(shifted)
            best_v = -1
            last_w = -1
            while idx_a < len_a and idx_b < len_b:
                ea = states[idx_a]
                eb = shifted[idx_b]
                if ea <= eb:
                    entry = ea
                    idx_a += 1
                else:
                    entry = eb
                    idx_b += 1
                cur_v = entry & v_mask
                if cur_v > best_v:
                    best_v = cur_v
                    cur_w = entry >> v_bits
                    if cur_w == last_w:
                        merged[-1] = entry
                    else:
                        last_w = cur_w
                        merged_add(entry)
            while idx_a < len_a:
                entry = states[idx_a]
                idx_a += 1
                cur_v = entry & v_mask
                if cur_v > best_v:
                    best_v = cur_v
                    cur_w = entry >> v_bits
                    if cur_w == last_w:
                        merged[-1] = entry
                    else:
                        last_w = cur_w
                        merged_add(entry)
            while idx_b < len_b:
                entry = shifted[idx_b]
                idx_b += 1
                cur_v = entry & v_mask
                if cur_v > best_v:
                    best_v = cur_v
                    cur_w = entry >> v_bits
                    if cur_w == last_w:
                        merged[-1] = entry
                    else:
                        last_w = cur_w
                        merged_add(entry)
            states = merged
            if step_idx == 8 and len(states) >= 256:
                dense = True
        if dense:
            states.sort()
            weights = []
            values = []
            w_add = weights.append
            v_add = values.append
            best_v = -1
            last_w = -1
            for entry in states:
                if entry >= w_limit:
                    break
                cur_v = entry & v_mask
                if cur_v > best_v:
                    best_v = cur_v
                    cur_w = entry >> v_bits
                    if cur_w == last_w:
                        values[-1] = cur_v
                    else:
                        last_w = cur_w
                        w_add(cur_w)
                        v_add(cur_v)
            return weights, values
        return [entry >> v_bits for entry in states], [entry & v_mask for entry in states]

    left_w, left_v = build_half(items[:mid])
    right_w, right_v = build_half(items[mid:])
    best = lower_bound
    pos = len(right_w) - 1
    rw = right_w[pos]
    rv = right_v[pos]
    for lw, lv in zip(left_w, left_v):
        while lw + rw > capacity:
            pos -= 1
            rw = right_w[pos]
            rv = right_v[pos]
        candidate = lv + rv
        if candidate > best:
            best = candidate
    return best


def solve_swar_capacity(capacity, weights, values, max_ub, max_item_val, swar_cache):
    lane_bits = (max_ub + max_item_val).bit_length() + 1
    cache_key = (capacity, lane_bits) if capacity <= 256 else None
    if cache_key is not None and cache_key in swar_cache:
        ones_mask, guard_mask, cell_mask = swar_cache[cache_key]
    else:
        total_bits = (capacity + 1) * lane_bits
        ones_mask = 1
        step = lane_bits
        while step < total_bits:
            ones_mask |= ones_mask << step
            step <<= 1
        ones_mask &= (1 << total_bits) - 1
        guard_mask = ones_mask << (lane_bits - 1)
        cell_mask = (1 << lane_bits) - 1
        if cache_key is not None:
            swar_cache[cache_key] = (ones_mask, guard_mask, cell_mask)

    dp = 0
    val_bits = lane_bits - 1
    for weight, val in zip(weights, values):
        cand = (dp + val * ones_mask) >> (weight * lane_bits)
        borrow = guard_mask ^ (((dp | guard_mask) - cand) & guard_mask)
        dp ^= (dp ^ cand) & (borrow - (borrow >> val_bits))
    return dp & cell_mask


def solve_swar_value(capacity, items, max_target_val, lb_core):
    by_val = {}
    for weight, val in items:
        if val in by_val:
            by_val[val].append(weight)
        else:
            by_val[val] = [weight]
    kept = []
    sum_kept_val = 0
    max_kept_w = 0
    for val, w_list in by_val.items():
        if len(w_list) > 1:
            w_list.sort()
        prefix_w = 0
        for weight in w_list:
            prefix_w += weight
            if prefix_w > capacity:
                break
            kept.append((weight, val))
            sum_kept_val += val
            if weight > max_kept_w:
                max_kept_w = weight
    if not kept:
        return lb_core
    top_val = sum_kept_val if sum_kept_val < max_target_val else max_target_val
    if top_val <= lb_core:
        return lb_core

    inf_w = capacity + 1
    lane_bits = (inf_w + max_kept_w).bit_length() + 1
    total_bits = (top_val + 1) * lane_bits
    all_mask = (1 << total_bits) - 1
    ones_mask = 1
    step = lane_bits
    while step < total_bits:
        ones_mask |= ones_mask << step
        step <<= 1
    ones_mask &= all_mask
    guard_mask = ones_mask << (lane_bits - 1)
    dp = inf_w * (ones_mask ^ 1)
    val_bits = lane_bits - 1
    for weight, val in kept:
        if val > top_val:
            continue
        shift = val * lane_bits
        cur_hi = dp >> shift
        guard_lo = guard_mask >> shift
        cand_lo = (dp & (all_mask >> shift)) + weight * (ones_mask >> shift)
        take = guard_lo ^ (((cand_lo | guard_lo) - cur_hi) & guard_lo)
        dp ^= ((cur_hi ^ cand_lo) & (take - (take >> val_bits))) << shift
    cell_mask = (1 << lane_bits) - 1
    for score in range(top_val, lb_core, -1):
        if ((dp >> (score * lane_bits)) & cell_mask) <= capacity:
            return score
    return lb_core


def bucket_reduce_weights(capacity, weights, values, all_valid):
    buckets = [[] for _ in range(capacity + 1)]
    if all_valid:
        for weight, val in zip(weights, values):
            buckets[weight].append(val)
    else:
        for weight, val in zip(weights, values):
            if weight <= capacity and val:
                buckets[weight].append(val)
    out_w = []
    out_v = []
    sum_w = 0
    sum_v = 0
    half_cap = capacity >> 1
    add_w = out_w.append
    add_v = out_v.append
    for weight in range(1, capacity + 1):
        bucket = buckets[weight]
        if not bucket:
            continue
        if weight > half_cap:
            best_val = max(bucket)
            add_w(weight)
            add_v(best_val)
            sum_w += weight
            sum_v += best_val
        else:
            limit = capacity // weight
            if len(bucket) > limit:
                bucket.sort(reverse=True)
                del bucket[limit:]
            for val in bucket:
                add_w(weight)
                add_v(val)
                sum_w += weight
                sum_v += val
    return out_w, out_v, sum_w, sum_v


def solve_instance(n_items, capacity, weights, values, swar_cache):
    if n_items == 0 or capacity == 0:
        return 0
    if sum(weights) <= capacity:
        return sum(values)

    all_valid = max(weights) <= capacity and min(values) > 0
    if n_items > capacity and capacity <= 512:
        uw, uv, sum_w, sum_v = bucket_reduce_weights(capacity, weights, values, all_valid)
        usable_cnt = len(uw)
        if usable_cnt == 0:
            return 0
        if sum_w <= capacity:
            return sum_v
    elif all_valid:
        uw = weights
        uv = values
        usable_cnt = n_items
        sum_v = sum(uv)
    else:
        uw = []
        uv = []
        sum_w = 0
        sum_v = 0
        add_w = uw.append
        add_v = uv.append
        for weight, val in zip(weights, values):
            if weight <= capacity and val:
                add_w(weight)
                add_v(val)
                sum_w += weight
                sum_v += val
        usable_cnt = len(uw)
        if usable_cnt == 0:
            return 0
        if sum_w <= capacity:
            return sum_v

    if usable_cnt > capacity and capacity <= 2048:
        uw, uv, sum_w, sum_v = bucket_reduce_weights(capacity, uw, uv, True)
        usable_cnt = len(uw)
        if sum_w <= capacity:
            return sum_v

    if usable_cnt == 1:
        return uv[0]
    if usable_cnt == 2:
        return uv[0] if uv[0] > uv[1] else uv[1]
    if usable_cnt == 3:
        best3 = uv[0] if uv[0] > uv[1] else uv[1]
        if uv[2] > best3:
            best3 = uv[2]
        if uw[0] + uw[1] <= capacity and uv[0] + uv[1] > best3:
            best3 = uv[0] + uv[1]
        if uw[0] + uw[2] <= capacity and uv[0] + uv[2] > best3:
            best3 = uv[0] + uv[2]
        if uw[1] + uw[2] <= capacity and uv[1] + uv[2] > best3:
            best3 = uv[1] + uv[2]
        return best3

    if usable_cnt <= 12:
        if usable_cnt * capacity <= 750:
            return solve_swar_capacity(capacity, uw, uv, sum_v, max(uv), swar_cache)
        return solve_mitm(capacity, list(zip(uw, uv)), 0)

    ranked = [(val / weight, weight, val) for weight, val in zip(uw, uv)]
    ranked.sort(reverse=True)

    rem = capacity
    prefix_val = 0
    brk = 0
    while brk < usable_cnt and ranked[brk][1] <= rem:
        rem -= ranked[brk][1]
        prefix_val += ranked[brk][2]
        brk += 1
    if brk == usable_cnt or rem == 0:
        return prefix_val

    _, brk_w, brk_v = ranked[brk]
    rem_fill = rem
    lb = prefix_val
    for _, wj, vj in ranked[brk + 1:]:
        if wj <= rem_fill:
            rem_fill -= wj
            lb += vj
    if brk > 0:
        _, prev_w, prev_v = ranked[brk - 1]
        if rem + prev_w >= brk_w:
            rem_swap = rem + prev_w - brk_w
            lb_swap = prefix_val - prev_v + brk_v
            for _, wj, vj in ranked[brk + 1:]:
                if wj <= rem_swap:
                    rem_swap -= wj
                    lb_swap += vj
            if lb_swap > lb:
                lb = lb_swap
    max_single = max(uv)
    if max_single > lb:
        lb = max_single

    lp_scaled = brk_v * capacity
    reduced_costs = []
    rc_add = reduced_costs.append
    for _, weight, val in ranked:
        rc = val * brk_w - brk_v * weight
        rc_add(rc)
        if rc > 0:
            lp_scaled += rc
    ub = lp_scaled // brk_w
    if lb >= ub:
        return lb

    fix_thresh = lp_scaled - brk_w * (lb + 1)
    core_cap = capacity
    forced_val = 0
    core_w = []
    core_v = []
    cw_add = core_w.append
    cv_add = core_v.append
    for (_, weight, val), rc in zip(ranked, reduced_costs):
        if rc > fix_thresh:
            core_cap -= weight
            forced_val += val
        elif rc >= -fix_thresh:
            cw_add(weight)
            cv_add(val)

    if core_cap < 0:
        return lb
    if not core_w:
        return forced_val if forced_val > lb else lb

    if max(core_w) > core_cap:
        filt_w = []
        filt_v = []
        for weight, val in zip(core_w, core_v):
            if weight <= core_cap:
                filt_w.append(weight)
                filt_v.append(val)
        core_w = filt_w
        core_v = filt_v
        if not core_w:
            return forced_val if forced_val > lb else lb

    sum_cw = sum(core_w)
    sum_cv = sum(core_v)
    if sum_cw <= core_cap:
        total = forced_val + sum_cv
        return total if total > lb else lb

    core_cnt = len(core_w)
    if core_cnt == 1:
        total = forced_val + core_v[0]
        return total if total > lb else lb

    best_core = lb - forced_val
    if best_core < 0:
        best_core = 0
    node_cnt = 0
    timed_out_bnb = False

    def search(idx, rem_cap, acc_val):
        nonlocal best_core, node_cnt, timed_out_bnb
        if acc_val > best_core:
            best_core = acc_val
        if idx == core_cnt or rem_cap == 0:
            return
        node_cnt += 1
        if node_cnt > 400:
            timed_out_bnb = True
            return
        r = rem_cap
        ub_node = acc_val
        j = idx
        while j < core_cnt and core_w[j] <= r:
            r -= core_w[j]
            ub_node += core_v[j]
            j += 1
        if j == core_cnt:
            if ub_node > best_core:
                best_core = ub_node
            return
        ub_node += (r * core_v[j]) // core_w[j]
        if ub_node <= best_core:
            return
        wi = core_w[idx]
        if wi <= rem_cap:
            search(idx + 1, rem_cap - wi, acc_val + core_v[idx])
            if timed_out_bnb:
                return
        search(idx + 1, rem_cap, acc_val)

    search(0, core_cap, 0)
    improved = forced_val + best_core
    if improved > lb:
        lb = improved
    if not timed_out_bnb:
        return lb

    core_pairs = list(zip(core_w, core_v))
    if core_cnt <= 30:
        total = forced_val + solve_mitm(core_cap, core_pairs, lb - forced_val)
        return total if total > lb else lb

    rem_ub = ub - forced_val
    if rem_ub < 0:
        return lb
    if rem_ub > sum_cv:
        rem_ub = sum_cv

    if core_cnt * core_cap <= 2_500_000 and (
        core_cnt * sum_cv > 2_500_000
        or core_cap * (rem_ub.bit_length() + 2) <= sum_cv * (core_cap.bit_length() + 2)
    ):
        total = forced_val + solve_swar_capacity(core_cap, core_w, core_v, rem_ub, max(core_v), swar_cache)
        return total if total > lb else lb
    total = forced_val + solve_swar_value(core_cap, core_pairs, rem_ub, lb - forced_val)
    return total if total > lb else lb


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    swar_cache = {}
    for entry_name in os.listdir(input_dir):
        if entry_name.endswith(".in"):
            with open(input_dir + "/" + entry_name, "rb") as infile:
                tokens = list(map(int, infile.read().split()))
            num_cases = tokens[0]
            cursor = 1
            answers = []
            add_answer = answers.append
            for _ in range(num_cases):
                n_items = tokens[cursor]
                capacity = tokens[cursor + 1]
                cursor += 2
                weights = tokens[cursor : cursor + 2 * n_items : 2]
                values = tokens[cursor + 1 : cursor + 2 * n_items : 2]
                cursor += 2 * n_items
                add_answer(str(solve_instance(n_items, capacity, weights, values, swar_cache)))
            payload = ("\n".join(answers) + "\n").encode() if answers else b""
            with open(output_dir + "/" + entry_name[:-3] + ".out", "wb") as outfile:
                outfile.write(payload)


if __name__ == "__main__":
    main()
