// src/program/grammar/grammar_pattern_set.hpp - the compiled trigger patterns of a grammar state.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <algorithm>
#include <cstddef>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::grammar {

// Static upper bound on the byte length of any match of an unanchored ECMAScript regex.
// Returns 0 (unbounded) for anchors, word boundaries, lookarounds, backreferences, open-ended quantifiers, or
// anything exceeding kMaxBound, so the caller falls back to scanning the full tail.
inline size_t pattern_max_match_bytes(std::string_view p) {
    constexpr size_t kMaxBound = 4096;
    struct Parser {
        std::string_view s;
        size_t i = 0;

        bool disj(size_t& out) {
            size_t best = 0;
            for (;;) {
                size_t cur = 0;
                if (!alt(cur)) return false;
                best = (std::max)(best, cur);
                if (i < s.size() && s[i] == '|') { ++i; continue; }
                break;
            }
            out = best;
            return true;
        }

        bool alt(size_t& out) {
            size_t total = 0;
            while (i < s.size() && s[i] != '|' && s[i] != ')') {
                size_t atom_len = 0;
                if (!atom(atom_len)) return false;
                if (!quant(atom_len)) return false;
                if (atom_len > kMaxBound - total) return false;
                total += atom_len;
            }
            out = total;
            return true;
        }

        bool atom(size_t& out) {
            const char c = s[i++];
            if (c == '^' || c == '$' || c == '*' || c == '+' || c == '?' || c == '{') return false;
            if (c == '.') { out = 1; return true; }
            if (c == '\\') {
                if (i >= s.size()) return false;
                const char e = s[i++];
                if (e == 'b' || e == 'B' || e == 'k' || (e >= '1' && e <= '9')) return false;
                if (e == '0') {
                    if (i < s.size() && s[i] >= '0' && s[i] <= '9') return false;
                    out = 1;
                    return true;
                }
                if (e == 'x') {
                    if (i + 2 > s.size()) return false;
                    for (int k = 0; k < 2; ++k) {
                        const char h = s[i++];
                        const bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                    out = 1;
                    return true;
                }
                if (e == 'u') {
                    if (i + 4 > s.size()) return false;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[i++];
                        const bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                    out = 1;
                    return true;
                }
                if (e == 'c') {
                    if (i >= s.size()) return false;
                    const char ch = s[i++];
                    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))) return false;
                    out = 1;
                    return true;
                }
                out = 1;
                return true;
            }
            if (c == '[') {
                if (i < s.size() && s[i] == '^') ++i;
                while (i < s.size() && s[i] != ']') {
                    if (s[i] == '\\') {
                        if (i + 1 >= s.size()) return false;
                        i += 2;
                        continue;
                    }
                    if (s[i] == '[' && i + 1 < s.size() && (s[i + 1] == ':' || s[i + 1] == '.' || s[i + 1] == '='))
                        return false;
                    ++i;
                }
                if (i >= s.size()) return false;
                ++i;
                out = 1;
                return true;
            }
            if (c == '(') {
                if (i < s.size() && s[i] == '?') {
                    if (i + 1 >= s.size() || s[i + 1] != ':') return false;
                    i += 2;
                }
                if (!disj(out)) return false;
                if (i >= s.size() || s[i] != ')') return false;
                ++i;
                return true;
            }
            out = 1;
            return true;
        }

        bool parse_uint(size_t& v) {
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            size_t n = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                const size_t d = (size_t) (s[i++] - '0');
                if (n > (kMaxBound - d) / 10) return false;
                n = n * 10 + d;
            }
            v = n;
            return true;
        }

        bool quant(size_t& len) {
            if (i >= s.size()) return true;
            const char q = s[i];
            if (q == '*' || q == '+') return false;
            if (q == '?') {
                ++i;
                if (i < s.size() && s[i] == '?') ++i;
            } else if (q == '{') {
                ++i;
                size_t lo = 0, hi = 0;
                if (!parse_uint(lo)) return false;
                hi = lo;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    if (i >= s.size() || s[i] == '}') return false;
                    if (!parse_uint(hi) || hi < lo) return false;
                }
                if (i >= s.size() || s[i] != '}') return false;
                ++i;
                if (i < s.size() && s[i] == '?') ++i;
                if (hi > 0 && len > kMaxBound / hi) return false;
                len *= hi;
            } else {
                return true;
            }
            if (i < s.size() && (s[i] == '*' || s[i] == '+' || s[i] == '?' || s[i] == '{')) return false;
            return true;
        }
    };
    Parser parser{p, 0};
    size_t bound = 0;
    if (!parser.disj(bound) || parser.i != p.size()) return 0;
    return bound;
}

// Longest leading literal byte prefix required at the start of every match of `p`, or empty if none is guaranteed
// (e.g. top-level alternation, leading character class, or optional first byte).
inline std::string pattern_literal_prefix(std::string_view p) {
    int depth = 0;
    bool in_cls = false;
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == '\\') {
            if (i + 1 >= p.size()) return {};
            ++i;
            continue;
        }
        if (in_cls) {
            if (c == ']') in_cls = false;
            continue;
        }
        if (c == '[') in_cls = true;
        else if (c == '(') ++depth;
        else if (c == ')') {
            if (depth > 0) --depth;
        } else if (c == '|' && depth == 0) {
            return {};
        }
    }
    std::string out;
    size_t i = (!p.empty() && p.front() == '^') ? 1 : 0;
    while (i < p.size()) {
        char ch = 0;
        size_t next = i + 1;
        const char c = p[i];
        if (c == '\\') {
            if (i + 1 >= p.size()) break;
            const char e = p[i + 1];
            next = i + 2;
            if (e == 'n') ch = '\n';
            else if (e == 'r') ch = '\r';
            else if (e == 't') ch = '\t';
            else if (e == 'f') ch = '\f';
            else if (e == 'v') ch = '\v';
            else if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') || (e >= '0' && e <= '9')) break;
            else ch = e;
        } else if (c == '.' || c == '[' || c == ']' || c == '(' || c == ')' || c == '{' || c == '}' ||
                   c == '*' || c == '+' || c == '?' || c == '^' || c == '$' || c == '|') {
            break;
        } else {
            ch = c;
        }
        if (next < p.size()) {
            const char q = p[next];
            if (q == '?' || q == '*' || q == '{') break;
        }
        out.push_back(ch);
        i = next;
    }
    return out;
}

struct GrammarState::PatternSet {
    std::vector<std::regex> re;
    std::vector<std::string> src;
    std::vector<std::string> literal_prefix;
    std::vector<size_t> max_bytes;   ///< 0: unbounded; else any match has length <= max_bytes[i]
    bool all_bounded = true;
    bool all_have_prefix = true;
    size_t max_keep = 0;             ///< max(max_bytes[i] - 1) across bounded patterns

    // Where the grammar starts in `input` for pattern i: the first non-empty capture group, else the match itself.
    size_t find(size_t i, const std::string& input, size_t lo) const {
        auto start_of = [lo](const std::smatch& m) {
            for (size_t g = 1; g < m.size(); ++g) {
                if (m.length(g) > 0) return lo + (size_t) m.position(g);
            }
            return lo + (size_t) m.position(0);
        };
        const std::string& p = src[i];
        std::smatch m;
        if (lo == 0 && !p.empty() && p.front() == '^' && p.back() == '$' && std::regex_match(input, m, re[i]))
            return start_of(m);
        if (std::regex_search(input.cbegin() + (std::ptrdiff_t) lo, input.cend(), m, re[i]))
            return start_of(m);
        return std::string::npos;
    }
};

}  // namespace basalt::program::grammar
