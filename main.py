import heapq
import os
import sys
sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1
    seen = set()
    ms = []
    union = 0
    for m in masks:
        union |= m
        if m and m not in seen:
            seen.add(m)
            ms.append(m)
    if union != full:
        return -1
    ms.sort(key=int.bit_count, reverse=True)
    kept = []
    for m in ms:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    ms = kept
    if ms[0] == full:
        return 1
    sizes = [m.bit_count() for m in ms]
    # prefix sums of largest subset sizes: max elements coverable by s subsets
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)

    coverers = [[] for _ in range(U)]
    for i, m in enumerate(ms):
        mm = m
        while mm:
            b = mm & -mm
            coverers[b.bit_length() - 1].append(i)
            mm ^= b
    co = [0] * U
    for e in range(U):
        u = 0
        for i in coverers[e]:
            u |= ms[i]
        co[e] = u
    pack_order = sorted(range(U), key=lambda e: co[e].bit_count())

    pack_cache = {}

    def packing(uncovered):
        hit = pack_cache.get(uncovered)
        if hit is not None:
            return hit
        blocked = 0
        cnt = 0
        for e in pack_order:
            bit = 1 << e
            if uncovered & bit and not blocked & bit:
                cnt += 1
                blocked |= co[e]
        pack_cache[uncovered] = cnt
        return cnt

    def greedy(seed, cap=None):
        uncovered = full
        cnt = 0
        x = seed
        while uncovered:
            if cap is not None and cnt >= cap:
                return cnt
            bi = -1
            bg = -1
            for i, m in enumerate(ms):
                g = (m & uncovered).bit_count()
                if seed:
                    x = (x * 1103515245 + 12345) & 0x7fffffff
                    g = g * 32 + (x % 7)
                if g > bg:
                    bg = g
                    bi = i
            uncovered &= ~ms[bi]
            cnt += 1
        return cnt

    best = greedy(0)
    lb = packing(full)
    s = 0
    while pref[s] < U:
        s += 1
    if s > lb:
        lb = s
    if lb >= best:
        return best
    # A few randomized greedy runs to tighten the upper bound.
    for seed in range(1, 9):
        c = greedy(seed * 2654435761 & 0x7fffffff, cap=best)
        if c < best:
            best = c
            if best <= lb:
                return best

    fail = {}

    def dfs(uncovered, slots):
        while True:
            if not uncovered:
                return True
            if slots <= 0:
                return False
            if uncovered.bit_count() > pref[slots if slots < len(pref) else -1]:
                return False
            prev = fail.get(uncovered)
            if prev is not None and prev >= slots:
                return False
            # MRV element
            chosen = None
            mm = uncovered
            while mm:
                b = mm & -mm
                c = coverers[b.bit_length() - 1]
                if chosen is None or len(c) < len(chosen):
                    chosen = c
                    if len(c) <= 1:
                        break
                mm ^= b
            if len(chosen) == 1:
                uncovered &= ~ms[chosen[0]]
                slots -= 1
                continue
            break
        if packing(uncovered) > slots:
            fail[uncovered] = slots
            return False
        top = heapq.nlargest(slots, ((m & uncovered).bit_count() for m in ms))
        if sum(top) < uncovered.bit_count():
            fail[uncovered] = slots
            return False
        # Candidate resulting masks, best (smallest) first, dominated removed.
        results = []
        for i in chosen:
            r = uncovered & ~ms[i]
            results.append(r)
        results.sort(key=int.bit_count)
        uniq = []
        for r in results:
            dominated = False
            for q in uniq:
                if r & ~q == 0 or q & ~r == 0:
                    # q is at least as good as r (q subset of r) since sorted
                    if q & ~r == 0:
                        dominated = True
                        break
            if not dominated:
                uniq.append(r)
        for r in uniq:
            if dfs(r, slots - 1):
                return True
        if fail.get(uncovered, -1) < slots:
            fail[uncovered] = slots
        return False

    for k in range(lb, best):
        if dfs(full, k):
            return k
    return best


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = None
    for f in os.listdir(in_dir):
        if f.endswith('.in'):
            name = f
            break
    with open(os.path.join(in_dir, name), 'rb') as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 1
    answers = []
    for _ in range(nums[0]):
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for j in range(k):
                m |= 1 << nums[pos + j]
            pos += k
            masks.append(m)
        answers.append(str(solve_one(U, masks)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
