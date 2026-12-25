import os

BIT = [1 << i for i in range(40)]


def solve_one(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # dedupe, drop empty, largest first
    masks = sorted({m for m in masks if m}, key=int.bit_count, reverse=True)
    sizes = list(map(int.bit_count, masks))
    # cumulative-size lower bound: pref[r] = total size of r largest subsets
    pref = [0]
    s = 0
    for z in sizes:
        s += z
        pref.append(s)
    lb = 1
    while pref[lb] < U:
        lb += 1
    # greedy upper bound, then drop redundant picks
    unc = full
    chosen = []
    while unc:
        best_gain = 0
        best_mask = 0
        for m, z in zip(masks, sizes):
            if z <= best_gain:
                break
            g = (m & unc).bit_count()
            if g > best_gain:
                best_gain = g
                best_mask = m
        chosen.append(best_mask)
        unc &= ~best_mask
    i = 0
    while i < len(chosen):
        u = 0
        for j, m in enumerate(chosen):
            if j != i:
                u |= m
        if u == full:
            chosen.pop(i)
        else:
            i += 1
    ub = len(chosen)
    if ub == lb:
        return ub
    # Relabel elements hardest-first: sumsize[e] is the total size of the
    # subsets covering e; small means e is hard to cover.  After relabeling
    # the branching element is always the lowest set bit of the uncovered
    # mask.  Candidate subsets are ordered by a hardness score (sum of
    # 1/sumsize over their elements, scaled to ints).
    sumsize = [0] * U
    for m, z in zip(masks, sizes):
        x = m
        while x:
            b = x & -x
            sumsize[b.bit_length() - 1] += z
            x ^= b
    order = sorted(range(U), key=sumsize.__getitem__)
    rank = [0] * U
    for i, e in enumerate(order):
        rank[e] = i
    bitr = [1 << rank[e] for e in range(U)]
    hard = [100000 // s if s else 0 for s in sumsize]
    relabeled = []
    score = []
    for m in masks:
        r = 0
        sc = 0
        x = m
        while x:
            b = x & -x
            e = b.bit_length() - 1
            r |= bitr[e]
            sc += hard[e]
            x ^= b
        relabeled.append(r)
        score.append(sc)
    by_score = sorted(range(len(masks)), key=score.__getitem__, reverse=True)
    cover = [[] for _ in range(U)]
    for idx in by_score:
        r = relabeled[idx]
        x = r
        while x:
            b = x & -x
            cover[b.bit_length() - 1].append(r)
            x ^= b
    cover = [tuple(c) for c in cover]
    pref = tuple(pref)
    # Beam search for a better upper bound: level by level, branch on the
    # hardest uncovered element, keep the states with fewest elements left.
    width = 32 if ub - lb >= 2 else 16
    states = [full]
    for level in range(1, ub):
        children = {}
        maxcnt = pref[ub - 1 - level]
        for unc in states:
            e = (unc & -unc).bit_length() - 1
            for m in cover[e]:
                rem = unc & ~m
                if not rem:
                    ub = level
                    states = None
                    break
                if rem not in children:
                    c = rem.bit_count()
                    if c <= maxcnt:
                        children[rem] = c
            if states is None:
                break
        if states is None or not children:
            break
        states = sorted(children, key=children.__getitem__)[:width]
    if ub == lb:
        return ub
    failed = set()

    # Decision search: can `unc` be covered with r more subsets?
    # A pick must gain at least cnt - pref[r-1] new elements, else the
    # remaining r-1 subsets (largest sizes) cannot finish.  The r <= 5
    # cases are unrolled into nested loops to avoid call/memo overhead at
    # the bottom of the tree; above that, candidate gains that are subsets
    # of another candidate's gain are dominated and skipped.
    def dfs(unc, r, cover=cover, pref=pref, failed=failed):
        if not unc:
            return True
        cnt = unc.bit_count()
        if cnt > pref[r]:
            return False
        if r == 1:
            e = (unc & -unc).bit_length() - 1
            for m in cover[e]:
                if m & unc == unc:
                    return True
            return False
        key = unc << 6 | r  # r can reach 40, needs 6 bits
        if key in failed:
            return False
        if r == 2:
            e0 = (unc & -unc).bit_length() - 1
            need0 = cnt - pref[1]
            for m0 in cover[e0]:
                gm0 = m0 & unc
                if gm0.bit_count() >= need0:
                    rem0 = unc ^ gm0
                    if not rem0:
                        return True
                    e1 = (rem0 & -rem0).bit_length() - 1
                    for m1 in cover[e1]:
                        if m1 & rem0 == rem0:
                            return True
            failed.add(key)
            return False
        if r == 3:
            e0 = (unc & -unc).bit_length() - 1
            need0 = cnt - pref[2]
            for m0 in cover[e0]:
                gm0 = m0 & unc
                g0 = gm0.bit_count()
                if g0 >= need0:
                    rem0 = unc ^ gm0
                    if not rem0:
                        return True
                    e1 = (rem0 & -rem0).bit_length() - 1
                    need1 = cnt - g0 - pref[1]
                    for m1 in cover[e1]:
                        gm1 = m1 & rem0
                        if gm1.bit_count() >= need1:
                            rem1 = rem0 ^ gm1
                            if not rem1:
                                return True
                            e2 = (rem1 & -rem1).bit_length() - 1
                            for m2 in cover[e2]:
                                if m2 & rem1 == rem1:
                                    return True
            failed.add(key)
            return False
        if r == 4:
            e0 = (unc & -unc).bit_length() - 1
            need0 = cnt - pref[3]
            for m0 in cover[e0]:
                gm0 = m0 & unc
                g0 = gm0.bit_count()
                if g0 >= need0:
                    rem0 = unc ^ gm0
                    if not rem0:
                        return True
                    e1 = (rem0 & -rem0).bit_length() - 1
                    need1 = cnt - g0 - pref[2]
                    for m1 in cover[e1]:
                        gm1 = m1 & rem0
                        g1 = gm1.bit_count()
                        if g1 >= need1:
                            rem1 = rem0 ^ gm1
                            if not rem1:
                                return True
                            e2 = (rem1 & -rem1).bit_length() - 1
                            need2 = cnt - g0 - g1 - pref[1]
                            for m2 in cover[e2]:
                                gm2 = m2 & rem1
                                if gm2.bit_count() >= need2:
                                    rem2 = rem1 ^ gm2
                                    if not rem2:
                                        return True
                                    e3 = (rem2 & -rem2).bit_length() - 1
                                    for m3 in cover[e3]:
                                        if m3 & rem2 == rem2:
                                            return True
            failed.add(key)
            return False
        if r == 5:
            e0 = (unc & -unc).bit_length() - 1
            need0 = cnt - pref[4]
            for m0 in cover[e0]:
                gm0 = m0 & unc
                g0 = gm0.bit_count()
                if g0 >= need0:
                    rem0 = unc ^ gm0
                    if not rem0:
                        return True
                    e1 = (rem0 & -rem0).bit_length() - 1
                    need1 = cnt - g0 - pref[3]
                    for m1 in cover[e1]:
                        gm1 = m1 & rem0
                        g1 = gm1.bit_count()
                        if g1 >= need1:
                            rem1 = rem0 ^ gm1
                            if not rem1:
                                return True
                            e2 = (rem1 & -rem1).bit_length() - 1
                            need2 = cnt - g0 - g1 - pref[2]
                            for m2 in cover[e2]:
                                gm2 = m2 & rem1
                                g2 = gm2.bit_count()
                                if g2 >= need2:
                                    rem2 = rem1 ^ gm2
                                    if not rem2:
                                        return True
                                    e3 = (rem2 & -rem2).bit_length() - 1
                                    need3 = cnt - g0 - g1 - g2 - pref[1]
                                    for m3 in cover[e3]:
                                        gm3 = m3 & rem2
                                        if gm3.bit_count() >= need3:
                                            rem3 = rem2 ^ gm3
                                            if not rem3:
                                                return True
                                            e4 = (rem3 & -rem3).bit_length() - 1
                                            for m4 in cover[e4]:
                                                if m4 & rem3 == rem3:
                                                    return True
            failed.add(key)
            return False
        e = (unc & -unc).bit_length() - 1
        need = cnt - pref[r - 1]
        cand = []
        for m in cover[e]:
            gm = m & unc
            gg = gm.bit_count()
            if gg >= need:
                cand.append((gg, gm))
        cand.sort(reverse=True)
        kept = []
        for gg, gm in cand:
            if any(gm & ~kg == 0 for kg in kept):
                continue
            kept.append(gm)
        for gm in kept:
            if dfs(unc ^ gm, r - 1):
                return True
        failed.add(key)
        return False

    k = lb
    while k < ub:
        if dfs(full, k):
            return k
        k += 1
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for n in os.listdir(in_dir):
        if n.endswith(".in"):
            name = n
            break
    with open(os.path.join(in_dir, name), "rb") as f:
        data = list(map(int, f.read().split()))
    out = []
    i = 1
    for _ in range(data[0]):
        U = data[i]
        M = data[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = data[i]
            i += 1
            m = 0
            for e in data[i:i + k]:
                m |= BIT[e]
            i += k
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


main()
