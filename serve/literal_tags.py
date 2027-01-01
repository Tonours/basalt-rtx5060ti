"""Protect quoted control tokens during chat rendering and recover their plain-text spans."""
from __future__ import annotations

import functools
import re


# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _common_prefix(words: list[str]) -> str:
    prefix = words[0]
    for w in words[1:]:
        while prefix and not w.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _trie_regex(words: list[str]) -> re.Pattern[str]:
    """Compile a prefix-factored regex matching any non-empty literal in `words`."""
    trie: dict = {}
    for w in words:
        cur = trie
        for ch in w:
            cur = cur.setdefault(ch, {})
        cur[""] = None

    def emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch, sub in node.items():
            if ch == "":
                continue
            s = ch
            while len(sub) == 1 and "" not in sub:
                c2, sub = next(iter(sub.items()))
                s += c2
            alts.append(re.escape(s) + emit(sub))
        if "" in node:
            return "(?:" + "|".join(alts) + ")?"
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    return re.compile(emit(trie))


def _can_single_pass(items: tuple[tuple[str, str], ...]) -> bool:
    """True when single-pass greedy trie substitution is guaranteed identical to sequential str.replace for `items`."""
    tags = [t for t, _ in items]
    marks = [m for _, m in items]
    if any(not t for t in tags) or any(not m for m in marks):
        return False
    tag_chars = set("".join(tags))
    if any(ch in tag_chars for m in marks for ch in m):
        return False
    # For single-pass leftmost-longest matching to match sequential replacement in `items` order:
    # 1. No earlier tag may be a substring (prefix or interior) of a later tag.
    # 2. No proper non-empty suffix of a later tag may equal a proper non-empty prefix of an earlier tag.
    # Longer prefixes appearing before shorter ones (e.g. `<|start|>` before `<|`) satisfy both rules.
    earlier_tags: set[str] = set()
    earlier_lens: set[int] = set()
    earlier_prefixes: set[str] = set()
    for t in tags:
        lt = len(t)
        for l in earlier_lens:
            if l <= lt:
                for p in range(lt - l + 1):
                    if t[p:p + l] in earlier_tags:
                        return False
        for k in range(1, lt):
            if t[k:] in earlier_prefixes:
                return False
        earlier_tags.add(t)
        earlier_lens.add(lt)
        for k in range(1, lt):
            earlier_prefixes.add(t[:k])
    return True


def _chars_regex(chars: list[str]) -> re.Pattern[str]:
    """Build a compact character-class regex with contiguous codepoint ranges for single-char marks."""
    ords = sorted(ord(c) for c in chars)
    parts: list[str] = []
    i = 0
    n = len(ords)
    while i < n:
        lo = hi = ords[i]
        while i + 1 < n and ords[i + 1] == hi + 1:
            i += 1
            hi = ords[i]
        if hi >= lo + 2:
            parts.append(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
        elif hi == lo + 1:
            parts.append(re.escape(chr(lo)) + re.escape(chr(hi)))
        else:
            parts.append(re.escape(chr(lo)))
        i += 1
    return re.compile("[" + "".join(parts) + "]")


@functools.lru_cache(maxsize=64)
def _tag_matcher(items: tuple[tuple[str, str], ...]):
    if not items:
        return None, "", True
    tags = [t for t, _ in items]
    if any(not t for t in tags):
        return re.compile("|".join(re.escape(t) for t in tags)), "", False
    return _trie_regex(tags), _common_prefix(tags), _can_single_pass(items)


@functools.lru_cache(maxsize=64)
def _unmark_matcher(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    if not marks:
        return marks, None, False
    keys = list(marks)
    if all(len(m) == 1 for m in keys):
        return marks, _chars_regex(keys), all(ord(m) > 127 for m in keys)
    return marks, re.compile("|".join(map(re.escape, keys))), all(not m.isascii() for m in keys)


_LITERAL_MATCHER = _tag_matcher(tuple(LITERAL_TAGS.items()))
_LITERAL_UNMARK = _unmark_matcher(tuple(LITERAL_TAGS.items()))


def _matcher_for(tags: dict[str, str]):
    return _LITERAL_MATCHER if tags is LITERAL_TAGS else _tag_matcher(tuple(tags.items()))


def _mark_with(text: str, tags: dict[str, str], pat, prefix: str, single_pass: bool) -> str:
    if pat is None or (prefix and prefix not in text):
        return text
    if single_pass:
        return pat.sub(lambda m: tags[m.group(0)], text)
    if pat.search(text) is None:
        return text
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_with(text, tags, pat, prefix, single_pass)


def _mark_deep_with(v, tags: dict[str, str], pat, prefix: str, single_pass: bool):
    if isinstance(v, str):
        return _mark_with(v, tags, pat, prefix, single_pass)
    if isinstance(v, dict):
        out = None
        for k, x in v.items():
            if _is_source(v, k):
                continue
            nx = _mark_deep_with(x, tags, pat, prefix, single_pass)
            if nx is not x:
                if out is None:
                    out = dict(v)
                out[k] = nx
        return v if out is None else out
    if isinstance(v, list):
        out = None
        for i, x in enumerate(v):
            nx = _mark_deep_with(x, tags, pat, prefix, single_pass)
            if nx is not x:
                if out is None:
                    out = list(v)
                out[i] = nx
        return v if out is None else out
    return v


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_deep_with(v, tags, pat, prefix, single_pass)


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _has_tag_with(v, pat, prefix: str) -> bool:
    if isinstance(v, str):
        return (not prefix or prefix in v) and pat.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag_with(x, pat, prefix) for k, x in v.items() if not _is_source(v, k))
    if isinstance(v, list):
        return any(_has_tag_with(x, pat, prefix) for x in v)
    return False


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    pat, prefix, _ = _matcher_for(tags)
    if pat is None:
        return False
    return _has_tag_with(v, pat, prefix)


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], matcher=None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE
    lo, lc = len(o), len(c)
    pat, prefix, single_pass = matcher if matcher is not None else _matcher_for(tags)

    def wrapped(text: str) -> bool:
        n = len(text)
        if n < lo + lc:
            return False
        i = 0
        while i < n and text[i].isspace():
            i += 1
        if not text.startswith(o, i):
            return False
        j = n
        while j > i and text[j - 1].isspace():
            j -= 1
        return j - i >= lo + lc and text.endswith(c, i, j)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + lo if first else 0
        j = text.rindex(c) if last else len(text)
        mid = text[i:j]
        m_mid = _mark_with(mid, tags, pat, prefix, single_pass)
        pre = text[:i - lo] if first else ""
        m_pre = _mark_with(pre, tags, pat, prefix, single_pass) if first else ""
        suf = text[j + lc:] if last else ""
        m_suf = _mark_with(suf, tags, pat, prefix, single_pass) if last else ""
        if m_mid is mid and m_pre is pre and m_suf is suf:
            return text
        head = (m_pre + o) if first else ""
        tail = (c + m_suf) if last else ""
        return head + m_mid + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    first_t = content[0].get("text", "")
    last_t = content[-1].get("text", "")
    if not (first_t.lstrip().startswith(o) and last_t.rstrip().endswith(c)):
        return None
    if len(content) == 1:
        if not wrapped(first_t):
            return None
        nw = wrap(first_t, True, True)
        return content if nw is first_t else [{**content[0], "text": nw}]
    if not wrapped("".join(x.get("text", "") for x in content)):
        return None          # the pair is split inside a part: mark it all
    n0 = wrap(first_t, True, False)
    n_last = wrap(last_t, False, True)
    out = None
    if n0 is not first_t:
        out = list(content)
        out[0] = {**content[0], "text": n0}
    for idx in range(1, len(content) - 1):
        nx = _mark_deep_with(content[idx], tags, pat, prefix, single_pass)
        if nx is not content[idx]:
            if out is None:
                out = list(content)
            out[idx] = nx
    if n_last is not last_t:
        if out is None:
            out = list(content)
        out[-1] = {**content[-1], "text": n_last}
    return content if out is None else out


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. An assistant message opening with a whole <think>...</think> block keeps it, and its
    answer keeps the tool tags of a call a client replays; its thinking keeps every tag as text."""
    tags_m = _matcher_for(tags)
    pat, prefix, single_pass = tags_m
    if pat is None:
        return messages, tools, False
    out_msgs = None
    own = None
    own_m = None
    for idx, m in enumerate(messages):
        role = m.get("role")
        assistant = role == "assistant"
        if assistant:
            if own is None:
                own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
                own_m = _matcher_for(own)
            mine, m_pat, m_pref, m_sp = own, *own_m
        else:
            mine, m_pat, m_pref, m_sp = tags, pat, prefix, single_pass
        new_m = None
        content = m.get("content")
        handled_content = False
        if role == "user" and content is not None:
            kept = _keep_tool_result_wrap(content, tags, tags_m)
            if kept is not None:
                handled_content = True
                if kept is not content:
                    new_m = dict(m)
                    new_m["content"] = kept
        elif assistant and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            handled_content = True
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            mid = content[i:j]
            tail = content[j + len("</think>"):]
            m_mid = _mark_with(mid, own, m_pat, m_pref, m_sp)
            m_tail = _mark_with(tail, own, m_pat, m_pref, m_sp)
            if m_mid is not mid or m_tail is not tail:
                new_m = dict(m)
                new_m["content"] = content[:i] + m_mid + "</think>" + m_tail
        for k, v in m.items():
            if k == "role" or (k == "content" and handled_content):
                continue
            if assistant and k == "reasoning_content":      # its thinking is private text, never markup
                nv = _mark_deep_with(v, tags, pat, prefix, single_pass)
            else:
                nv = _mark_deep_with(v, mine, m_pat, m_pref, m_sp)
            if nv is not v:
                if new_m is None:
                    new_m = dict(m)
                new_m[k] = nv
        if new_m is not None:
            if out_msgs is None:
                out_msgs = list(messages)
            out_msgs[idx] = new_m
    out_tools = _mark_deep_with(tools, tags, pat, prefix, single_pass) if tools is not None else tools
    changed = out_msgs is not None or out_tools is not tools
    return (messages if out_msgs is None else out_msgs), out_tools, changed


_THINK_MARK_RE = _LITERAL_UNMARK[1]


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text."""
    marks, mark_re, all_non_ascii = _LITERAL_UNMARK if tags is LITERAL_TAGS else _unmark_matcher(tuple(tags.items()))
    if mark_re is None or (all_non_ascii and prompt.isascii()):
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans
