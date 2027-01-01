"""Bounded LRU prefix cache for pre-tokenized post-image prompts and serialized GENI payloads."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import threading

_COARSE_STEP = 16384
_TAIL_CUTS = 6
_KEEP_ALL_CUTS = 8
_MAX_BOUNDS = 48


class CachedTokenIds(list):
    """A list[int] carrying its exact comma-separated GENI payload string.

    Operations that construct a new list (concatenation, slicing, [*ids, *out])
    produce a plain list without `geni_str`, preventing stale serialized payloads.
    """

    def __init__(self, ids, geni_str: str | None = None):
        super().__init__(ids)
        self.geni_str = geni_str


@dataclass
class _Entry:
    prompt: str
    plain: tuple[tuple[int, int], ...]
    cuts: tuple[int, ...]
    bounds: tuple[int, ...]
    counts: tuple[int, ...]
    img_spec: tuple | None
    tail_ids: tuple[int, ...]
    # Cumulative token count, image count, geni_str char length, and last raw token after each segment bounds[i]..bounds[i+1].
    seg_tok_ends: tuple[int, ...]
    seg_img_ends: tuple[int, ...]
    seg_geni_ends: tuple[int, ...] | None
    seg_last_raw: tuple[int | None, ...]
    ids: list[int] | None
    geni_str: str | None
    seg_spec_cut: tuple[bool, ...] = ()


def _join_ids(ids: list[int]) -> str:
    return ",".join(map(str, ids))


def _norm_plain(plain, plen: int) -> tuple[tuple[int, int], ...]:
    if not plain:
        return ()
    prev_a = -1
    prev_b = 0
    ok = True
    for s in plain:
        if len(s) != 2:
            ok = False
            break
        a, b = s
        if type(a) is not int or type(b) is not int or a < 0 or b > plen or a >= b or (a, b) < (prev_a, prev_b):
            ok = False
            break
        prev_a, prev_b = a, b
    if ok:
        return tuple(plain)
    return tuple(sorted((max(0, int(a)), min(plen, int(b))) for a, b in plain if max(0, int(a)) < min(plen, int(b))))


def _norm_cuts(cuts, plen: int) -> tuple[int, ...]:
    if not cuts:
        return ()
    prev = 0
    ok = True
    for c in cuts:
        if type(c) is not int or c <= prev or c >= plen:
            ok = False
            break
        prev = c
    if ok:
        return tuple(cuts)
    return tuple(sorted({int(c) for c in cuts if 0 < c < plen}))


def _special_info(tok):
    pat = getattr(tok, "_special_re", None)
    specials = getattr(tok, "special_tokens", None)
    if pat is None or not specials:
        return None, 0
    max_len = max((len(k) for k in specials), default=0)
    if max_len < 2:
        return None, 0
    return pat, max_len


def _no_special_at(pat, max_len: int, prompt: str, c: int) -> bool:
    if pat is None or max_len < 2:
        return True
    lo = max(0, c - max_len + 1)
    hi = min(len(prompt), c + max_len - 1)
    for m in pat.finditer(prompt, lo, hi):
        if m.start() < c < m.end():
            return False
    return True


def _no_special_crossing(pat, max_len: int, prompt: str, c: int) -> bool:
    if pat is None or max_len < 2 or c <= 0 or c >= len(prompt):
        return True
    lo = max(0, c - max_len + 1)
    for s in range(lo, c):
        m = pat.match(prompt, s)
        if m is not None and m.end() > c:
            return False
    return True


def _cut_is_clean(pat, max_len: int, prompt: str, plain: tuple[tuple[int, int], ...], c: int) -> bool:
    if c <= 0 or c >= len(prompt):
        return True
    for a, b in plain:
        if a >= c:
            break
        if b > c:
            return False
    return _no_special_at(pat, max_len, prompt, c)


def _spec_bound_is_clean(pat, max_len: int, prompt: str, plain: tuple[tuple[int, int], ...], c: int) -> bool:
    if pat is None or max_len < 2 or c <= 0 or c > len(prompt):
        return False
    for a, b in plain:
        if a >= c:
            break
        if b > c:
            return False
    return _no_special_crossing(pat, max_len, prompt, c)


def _collect_special_ends(pat, prompt: str, plain: tuple[tuple[int, int], ...],
                          cuts: tuple[int, ...], prefix_end: int, plen: int) -> list[int]:
    """Unmasked special-token end offsets in (prefix_end, plen] for templates without segment cuts."""
    if pat is None or prefix_end >= plen or len(cuts) > 1:
        return []
    only_cut = cuts[0] if cuts else -1
    out: list[int] = []
    p_idx = 0
    n_plain = len(plain)
    max_end = 0
    for m in pat.finditer(prompt, prefix_end, plen):
        st = m.start()
        end = m.end()
        if st < only_cut < end:
            break
        while p_idx < n_plain and plain[p_idx][0] <= st:
            b = plain[p_idx][1]
            if b > max_end:
                max_end = b
            p_idx += 1
        if max_end > st:
            continue
        if p_idx < n_plain and plain[p_idx][0] < end:
            continue
        if end > prefix_end:
            out.append(end)
    return out


def _select_suffix_cuts(cuts: tuple[int, ...], prefix_end: int, plen: int) -> list[int]:
    lo = bisect_right(cuts, prefix_end)
    hi = bisect_left(cuts, plen)
    n = hi - lo
    if n <= 0:
        return []
    if n <= _KEEP_ALL_CUTS:
        return list(cuts[lo:hi])
    picked: list[int] = []
    last = prefix_end
    tail_lo = max(lo, hi - _TAIL_CUTS)
    for idx in range(lo, tail_lo):
        c = cuts[idx]
        if c - last >= _COARSE_STEP:
            picked.append(c)
            last = c
    picked.extend(cuts[tail_lo:hi])
    return picked


def _filter_clean_bounds(pat, max_len: int, prompt: str, plain: tuple[tuple[int, int], ...],
                         candidates: list[int]) -> list[int]:
    if not candidates:
        return []
    out: list[int] = []
    p_idx = 0
    n_plain = len(plain)
    active_max_end = 0
    for c in candidates:
        while p_idx < n_plain and plain[p_idx][0] < c:
            b = plain[p_idx][1]
            if b > active_max_end:
                active_max_end = b
            p_idx += 1
        if active_max_end > c:
            continue
        if _no_special_at(pat, max_len, prompt, c):
            out.append(c)
    return out


def _keep_bound_indices(n: int) -> list[int]:
    tail_start = max(1, n - 1 - _TAIL_CUTS)
    old_interior = range(1, tail_start)
    budget = max(0, _MAX_BOUNDS - 2 - (n - 1 - tail_start))
    if budget <= 0 or not old_interior:
        kept_old: list[int] = []
    elif len(old_interior) <= budget:
        kept_old = list(old_interior)
    else:
        m = len(old_interior)
        kept_old = [old_interior[(i * m) // budget] for i in range(budget)]
    return [0, *kept_old, *range(tail_start, n)]


def _thin_bounds(bounds: tuple[int, ...], tok_ends: list[int], img_ends: list[int],
                 geni_ends: list[int], last_raw: list[int | None]):
    n = len(bounds)
    if n <= _MAX_BOUNDS:
        return bounds, tuple(tok_ends), tuple(img_ends), tuple(geni_ends), tuple(last_raw)
    keep_idx = _keep_bound_indices(n)
    return (
        tuple(bounds[i] for i in keep_idx),
        tuple(tok_ends[i - 1] for i in keep_idx[1:]),
        tuple(img_ends[i - 1] for i in keep_idx[1:]),
        tuple(geni_ends[i - 1] for i in keep_idx[1:]),
        tuple(last_raw[i - 1] for i in keep_idx[1:]),
    )


def _expand_segment(ids: list[int], counts: tuple[int, ...], img_k: int, img_spec: tuple | None,
                    expand_fn, refuse_fn, prev_tok: int | None = None) -> tuple[list[int], int]:
    if img_spec is None:
        return ids, img_k
    pad, start, literal = img_spec
    out: list[int] = []
    k = img_k
    prev = prev_tok
    for t in ids:
        if t == pad and (start is None or prev == start):
            if k == len(counts):
                refuse_fn("the prompt and its images do not match")
            out.extend(expand_fn(pad, counts[k]))
            k += 1
        elif t == pad:
            out.extend(literal)
        else:
            out.append(t)
        prev = t
    return out, k


def _common_prefix_len(a: str, b: str, limit: int) -> int:
    """Return the first index in [0, limit] where a and b differ."""
    if limit <= 0:
        return 0
    if len(a) == limit and len(b) == limit:
        if a == b:
            return limit
    elif len(b) == limit and a.startswith(b):
        return limit
    elif len(a) == limit and b.startswith(a):
        return limit
    lo = 0
    step = 256
    while lo < limit:
        hi = min(limit, lo + step)
        if a[lo:hi] != b[lo:hi]:
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if a[lo:mid] == b[lo:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            return lo
        lo = hi
        step *= 2
    return limit


def _plain_prefix_limit(a: tuple[tuple[int, int], ...], b: tuple[tuple[int, int], ...], limit: int) -> int:
    """Return an exclusive upper bound on cut_pos where spans ending <= cut_pos match."""
    bound = limit + 1
    if a == b:
        return bound
    na, nb = len(a), len(b)
    n = min(na, nb)
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    for s in a[i:]:
        if s[0] >= bound:
            break
        if s[1] < bound:
            bound = s[1]
    for s in b[i:]:
        if s[0] >= bound:
            break
        if s[1] < bound:
            bound = s[1]
    return bound


def _cuts_prefix_limit(a: tuple[int, ...], b: tuple[int, ...], limit: int) -> int:
    """Return the maximum cut position c <= limit where interior cuts < c match in a and b."""
    if a == b:
        return limit
    na, nb = len(a), len(b)
    n = min(na, nb)
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    if i < na and a[i] < limit:
        limit = a[i]
    if i < nb and b[i] < limit:
        limit = b[i]
    return limit


def _in_sorted(seq: tuple[int, ...], val: int) -> bool:
    idx = bisect_left(seq, val)
    return idx < len(seq) and seq[idx] == val


def _first_diff_idx(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Return the smallest index where a and b differ (or min(len(a), len(b)))."""
    if a == b:
        return len(a)
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PromptPrefixCache:
    """Thread-safe bounded LRU caching coarse clean-cut tokenized prefixes and GENI strings."""

    def __init__(self, max_entries: int = 8):
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._next_id = 1
        self._tok = None
        self._gen = 0
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._gen += 1

    def _find_best_prefix(self, tok, prompt: str, plain: tuple[tuple[int, int], ...],
                          cuts: tuple[int, ...], counts: tuple[int, ...],
                          img_spec: tuple | None, *, need_ids: bool = True) -> tuple[_Entry | None, int]:
        """Return (best_entry, seg_idx) where best_entry.bounds[seg_idx] is the deepest exact shared prefix."""
        best_entry: _Entry | None = None
        best_end = 0
        best_seg = 0
        plen = len(prompt)
        if plen == 0:
            return None, 0
        pat, max_len = _special_info(tok)
        for entry in reversed(self._entries.values()):
            if (need_ids and entry.ids is None) or entry.img_spec != img_spec or not entry.prompt:
                continue
            ebounds = entry.bounds
            n_eb = len(ebounds) - 1
            if n_eb <= 0 or ebounds[n_eb] <= best_end:
                continue
            # Bound by the first differing character once per entry.
            limit = min(plen, len(entry.prompt))
            if limit <= best_end:
                continue
            lcp = _common_prefix_len(prompt, entry.prompt, limit)
            if lcp <= best_end:
                continue
            # Bound by the first differing plain span, interior cut, and image count once per entry.
            max_pos = lcp
            plim = _plain_prefix_limit(plain, entry.plain, max_pos)
            if plim <= max_pos:
                max_pos = plim - 1
            clim = _cuts_prefix_limit(cuts, entry.cuts, max_pos)
            if clim < max_pos:
                max_pos = clim
            if max_pos <= best_end:
                continue
            k = bisect_right(ebounds, max_pos, 1, n_eb + 1) - 1
            if img_spec is not None and k >= 1:
                cnt_diff = _first_diff_idx(counts, entry.counts)
                k = bisect_right(entry.seg_img_ends, cnt_diff, 0, k)
            esig = entry.seg_spec_cut
            while k >= 1 and ebounds[k] > best_end:
                c = ebounds[k]
                if ((c == plen or _in_sorted(cuts, c)) and _cut_is_clean(pat, max_len, prompt, plain, c)) or (
                    k - 1 < len(esig) and esig[k - 1] and _spec_bound_is_clean(pat, max_len, prompt, plain, c)
                ):
                    best_entry = entry
                    best_seg = k
                    best_end = c
                    break
                k -= 1
        return best_entry, best_seg

    def count(self, tok, prompt: str, plain, cuts, tail_ids: tuple[int, ...] = (),
              img_counts: tuple[int, ...] | None = None,
              img_spec: tuple | None = None,
              expand_fn=None, refuse_fn=None) -> int:
        return self._encode_core(
            tok, prompt, plain, cuts, tail_ids=tail_ids,
            img_counts=img_counts, img_spec=img_spec,
            expand_fn=expand_fn, refuse_fn=refuse_fn, count_only=True,
        )

    def encode(self, tok, prompt: str, plain, cuts, tail_ids: tuple[int, ...] = (),
               img_counts: tuple[int, ...] | None = None,
               img_spec: tuple | None = None,
               expand_fn=None, refuse_fn=None) -> CachedTokenIds:
        return self._encode_core(
            tok, prompt, plain, cuts, tail_ids=tail_ids,
            img_counts=img_counts, img_spec=img_spec,
            expand_fn=expand_fn, refuse_fn=refuse_fn, count_only=False,
        )

    def _encode_core(self, tok, prompt: str, plain, cuts, tail_ids: tuple[int, ...] = (),
                     img_counts: tuple[int, ...] | None = None,
                     img_spec: tuple | None = None,
                     expand_fn=None, refuse_fn=None, *, count_only: bool = False):
        plen = len(prompt)
        plain_t = _norm_plain(plain, plen)
        cuts_t = _norm_cuts(cuts, plen)
        counts_t = tuple(img_counts) if img_counts is not None else ()

        with self._lock:
            if self._tok is not tok:
                self._entries.clear()
                self._tok = tok
                self._gen += 1
            gen = self._gen
            hit_found = False
            hit_count = 0
            hit_ids: list[int] | None = None
            hit_geni: str | None = None
            # Exact-hit fast path before any boundary splitting or special-token scanning.
            for eid, entry in reversed(self._entries.items()):
                if ((count_only or entry.ids is not None)
                        and len(entry.prompt) == plen
                        and entry.img_spec == img_spec
                        and entry.counts == counts_t
                        and entry.cuts == cuts_t
                        and entry.plain == plain_t
                        and entry.prompt == prompt):
                    self.hits += 1
                    self._entries.move_to_end(eid)
                    hit_found = True
                    hit_count = entry.seg_tok_ends[-1] if entry.seg_tok_ends else 0
                    hit_ids = entry.ids
                    hit_geni = entry.geni_str
                    break
            if not hit_found:
                best_entry, best_seg = self._find_best_prefix(
                    tok, prompt, plain_t, cuts_t, counts_t, img_spec, need_ids=not count_only
                )
                if best_entry is not None:
                    self.hits += 1
                else:
                    self.misses += 1

        if hit_found:
            if count_only:
                return hit_count + len(tail_ids)
            assert hit_ids is not None
            if hit_geni is None:
                hit_geni = _join_ids(hit_ids)
            if tail_ids:
                t_str = _join_ids(list(tail_ids))
                full_geni = (hit_geni + "," + t_str) if hit_geni else t_str
                return CachedTokenIds(hit_ids + list(tail_ids), full_geni)
            return CachedTokenIds(hit_ids, hit_geni)

        if best_entry is not None:
            prefix_end = best_entry.bounds[best_seg]
            prefix_bounds = best_entry.bounds[:best_seg + 1]
            tok_cut = best_entry.seg_tok_ends[best_seg - 1]
            tok_ends = list(best_entry.seg_tok_ends[:best_seg])
            img_ends = list(best_entry.seg_img_ends[:best_seg])
            last_raw = list(best_entry.seg_last_raw[:best_seg])
            spec_cuts = (list(best_entry.seg_spec_cut[:best_seg])
                         if best_entry.seg_spec_cut else [False] * best_seg)
            prev_tok = best_entry.seg_last_raw[best_seg - 1]
            img_k = best_entry.seg_img_ends[best_seg - 1]
            start_seg = best_seg
            if count_only:
                prefix_geni = ""
                geni_ends: list[int] = []
            else:
                assert best_entry.geni_str is not None and best_entry.seg_geni_ends is not None
                prefix_geni = best_entry.geni_str[:best_entry.seg_geni_ends[best_seg - 1]]
                geni_ends = list(best_entry.seg_geni_ends[:best_seg])
        else:
            prefix_end = 0
            prefix_bounds = (0,)
            tok_cut = 0
            prefix_geni = ""
            tok_ends = []
            img_ends = []
            geni_ends = []
            last_raw = []
            spec_cuts = []
            prev_tok = None
            img_k = 0
            start_seg = 0

        spec_set: set[int] = set()
        if best_entry is not None and prefix_end == plen:
            all_bounds = prefix_bounds
        elif plen == 0:
            all_bounds = (0, 0)
        else:
            pat, max_len = _special_info(tok)
            if len(cuts_t) <= 1 and pat is not None:
                spec_ends = _collect_special_ends(pat, prompt, plain_t, cuts_t, prefix_end, plen)
                spec_set = set(spec_ends)
                interior_spec = [c for c in spec_ends if c < plen]
                explicit_cand = [c for c in cuts_t if prefix_end < c < plen]
                clean_explicit = _filter_clean_bounds(pat, max_len, prompt, plain_t, explicit_cand)
                merged = (tuple(sorted(set(interior_spec) | set(clean_explicit)))
                          if clean_explicit else tuple(interior_spec))
                suffix_bounds = _select_suffix_cuts(merged, prefix_end, plen)
            else:
                candidates = _select_suffix_cuts(cuts_t, prefix_end, plen)
                suffix_bounds = _filter_clean_bounds(pat, max_len, prompt, plain_t, candidates)
            all_bounds = (*prefix_bounds, *suffix_bounds, plen)

        new_ids: list[int] = []
        new_count = 0
        geni_parts: list[str] = [prefix_geni] if (not count_only and prefix_geni) else []
        geni_len = len(prefix_geni) if not count_only else 0
        p_idx = bisect_left(plain_t, (prefix_end, 0)) if plain_t else 0
        c_idx = bisect_right(cuts_t, prefix_end) if cuts_t else 0
        n_plain = len(plain_t)
        n_cuts = len(cuts_t)
        for j in range(start_seg, len(all_bounds) - 1):
            b0 = all_bounds[j]
            b1 = all_bounds[j + 1]
            seg_text = prompt[b0:b1]
            sp: list[tuple[int, int]] = []
            while p_idx < n_plain and plain_t[p_idx][1] <= b1:
                a, b = plain_t[p_idx]
                sp.append((a - b0, b - b0))
                p_idx += 1
            sc: list[int] = []
            while c_idx < n_cuts and cuts_t[c_idx] < b1:
                sc.append(cuts_t[c_idx] - b0)
                c_idx += 1
            if sp and sc:
                seg_raw = tok.encode(seg_text, parse_special=True, plain=sp, cuts=sc)
            elif sp:
                seg_raw = tok.encode(seg_text, parse_special=True, plain=sp)
            elif sc:
                seg_raw = tok.encode(seg_text, parse_special=True, cuts=sc)
            else:
                seg_raw = tok.encode(seg_text, parse_special=True)
            seg_exp, img_k = _expand_segment(seg_raw, counts_t, img_k, img_spec, expand_fn, refuse_fn, prev_tok=prev_tok)
            if seg_raw:
                prev_tok = seg_raw[-1]
            if seg_exp:
                new_count += len(seg_exp)
                if not count_only:
                    new_ids.extend(seg_exp)
                    s_str = _join_ids(seg_exp)
                    if geni_len > 0:
                        geni_parts.append(",")
                        geni_len += 1
                    geni_parts.append(s_str)
                    geni_len += len(s_str)
            tok_ends.append(tok_cut + new_count)
            img_ends.append(img_k)
            if not count_only:
                geni_ends.append(geni_len)
            last_raw.append(prev_tok)
            spec_cuts.append(b1 in spec_set)

        if img_spec is not None and img_k != len(counts_t):
            refuse_fn("the prompt and its images do not match")

        total_count = tok_cut + new_count
        if count_only:
            base_ids: list[int] | None = None
        elif best_entry is not None:
            assert best_entry.ids is not None
            if new_ids:
                base_ids = best_entry.ids[:tok_cut]
                base_ids.extend(new_ids)
            elif tok_cut == len(best_entry.ids):
                base_ids = best_entry.ids
            else:
                base_ids = best_entry.ids[:tok_cut]
        else:
            base_ids = new_ids

        base_geni = None if count_only else "".join(geni_parts)
        n_bounds = len(all_bounds)
        if n_bounds <= _MAX_BOUNDS:
            e_bounds = all_bounds
            e_tok = tuple(tok_ends)
            e_img = tuple(img_ends)
            e_geni = None if count_only else tuple(geni_ends)
            e_last = tuple(last_raw)
            e_spec = tuple(spec_cuts)
        else:
            keep_idx = _keep_bound_indices(n_bounds)
            e_bounds = tuple(all_bounds[i] for i in keep_idx)
            e_tok = tuple(tok_ends[i - 1] for i in keep_idx[1:])
            e_img = tuple(img_ends[i - 1] for i in keep_idx[1:])
            e_geni = None if count_only else tuple(geni_ends[i - 1] for i in keep_idx[1:])
            e_last = tuple(last_raw[i - 1] for i in keep_idx[1:])
            e_spec = tuple(spec_cuts[i - 1] for i in keep_idx[1:])

        entry = _Entry(
            prompt=prompt,
            plain=plain_t,
            cuts=cuts_t,
            bounds=e_bounds,
            counts=counts_t,
            img_spec=img_spec,
            tail_ids=(),
            seg_tok_ends=e_tok,
            seg_img_ends=e_img,
            seg_geni_ends=e_geni,
            seg_last_raw=e_last,
            ids=base_ids,
            geni_str=base_geni,
            seg_spec_cut=e_spec,
        )
        with self._lock:
            if self._tok is tok and self._gen == gen:
                dup_id = None
                existing = None
                for eid, cur in reversed(self._entries.items()):
                    if (len(cur.prompt) == plen
                            and cur.img_spec == img_spec
                            and cur.counts == counts_t
                            and cur.cuts == cuts_t
                            and cur.plain == plain_t
                            and cur.prompt == prompt):
                        dup_id = eid
                        existing = cur
                        break
                if dup_id is not None:
                    if existing is not None and existing.ids is None and base_ids is not None:
                        self._entries[dup_id] = entry
                    self._entries.move_to_end(dup_id)
                else:
                    eid = self._next_id
                    self._next_id += 1
                    self._entries[eid] = entry
                    while len(self._entries) > self._max_entries:
                        self._entries.popitem(last=False)

        if count_only:
            return total_count + len(tail_ids)
        assert base_ids is not None and base_geni is not None
        if tail_ids:
            full_ids = base_ids + list(tail_ids)
            t_str = _join_ids(list(tail_ids))
            full_geni = (base_geni + "," + t_str) if base_geni else t_str
            return CachedTokenIds(full_ids, full_geni)
        return CachedTokenIds(base_ids, base_geni)
