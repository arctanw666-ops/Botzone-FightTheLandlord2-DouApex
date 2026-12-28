#pragma once
// Botzone FightTheLandlord2 严格 C++17 规则引擎与极速合法动作生成器
// 与官方裁判 checkPokerType 及 botzone_env 100% 等价

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ddz {

enum MoveType : uint8_t {
    MT_PASS = 0,
    MT_SINGLE = 1,
    MT_PAIR = 2,
    MT_TRIPLE = 3,
    MT_TRIPLE_SINGLE = 4,
    MT_TRIPLE_PAIR = 5,
    MT_STRAIGHT = 6,
    MT_PAIR_STRAIGHT = 7,
    MT_PLANE = 8,
    MT_PLANE_SINGLES = 9,
    MT_PLANE_PAIRS = 10,
    MT_FOUR_TWO_SINGLES = 11,
    MT_FOUR_TWO_PAIRS = 12,
    MT_SHUTTLE = 13,
    MT_SHUTTLE_SINGLES = 14,
    MT_SHUTTLE_PAIRS = 15,
    MT_BOMB = 16,
    MT_ROCKET = 17,
    MT_INVALID = 255
};

struct Move {
    uint8_t c[15];
    uint8_t type;
    uint8_t rank;
    uint8_t len;
    uint8_t cnt;

    Move() : type(MT_PASS), rank(0), len(0), cnt(0) {
        std::memset(c, 0, sizeof(c));
    }

    bool operator==(const Move& o) const {
        return cnt == o.cnt && std::memcmp(c, o.c, 15) == 0;
    }
};

struct Hand {
    uint8_t c[15];
    uint8_t total;

    Hand() : total(0) {
        std::memset(c, 0, sizeof(c));
    }

    inline void add(int r, int n = 1) {
        c[r] += static_cast<uint8_t>(n);
        total += static_cast<uint8_t>(n);
    }

    inline void apply_move(const Move& m) {
        for (int r = 0; r < 15; ++r) c[r] -= m.c[r];
        total -= m.cnt;
    }

    inline void undo_move(const Move& m) {
        for (int r = 0; r < 15; ++r) c[r] += m.c[r];
        total += m.cnt;
    }
};

inline int card_id_to_rank(int cid) {
    if (cid == 53) return 14;
    if (cid == 52) return 13;
    return cid >> 2;
}

inline int move_priority(uint8_t mt) {
    if (mt == MT_ROCKET) return 3;
    if (mt == MT_BOMB) return 2;
    return 1;
}

inline Move identify_move_from_counts(const uint8_t cnts[15]) {
    Move m;
    std::memcpy(m.c, cnts, 15);
    int total = 0;
    int g1[15], n1 = 0;
    int g2[15], n2 = 0;
    int g3[15], n3 = 0;
    int g4[15], n4 = 0;

    for (int r = 0; r < 15; ++r) {
        int c = cnts[r];
        if (c == 0) continue;
        if (c > 4 || (r >= 13 && c > 1)) {
            m.type = MT_INVALID;
            return m;
        }
        total += c;
        if (c == 1) g1[n1++] = r;
        else if (c == 2) g2[n2++] = r;
        else if (c == 3) g3[n3++] = r;
        else g4[n4++] = r;
    }
    m.cnt = static_cast<uint8_t>(total);
    if (total == 0) {
        m.type = MT_PASS; m.rank = 0; m.len = 0;
        return m;
    }
    if (total == 1) {
        m.type = MT_SINGLE; m.rank = static_cast<uint8_t>(g1[0]); m.len = 1;
        return m;
    }
    if (total == 2) {
        if (cnts[13] == 1 && cnts[14] == 1) {
            m.type = MT_ROCKET; m.rank = 13; m.len = 1;
            return m;
        }
        if (n2 == 1) {
            m.type = MT_PAIR; m.rank = static_cast<uint8_t>(g2[0]); m.len = 1;
            return m;
        }
        m.type = MT_INVALID;
        return m;
    }
    if (total == 4 && n4 == 1) {
        m.type = MT_BOMB; m.rank = static_cast<uint8_t>(g4[0]); m.len = 1;
        return m;
    }
    if (total >= 5 && n1 == total && g1[n1 - 1] <= 11 && g1[n1 - 1] - g1[0] == total - 1) {
        m.type = MT_STRAIGHT; m.rank = static_cast<uint8_t>(g1[0]); m.len = static_cast<uint8_t>(total);
        return m;
    }
    if (total >= 6 && (total & 1) == 0 && n2 * 2 == total && g2[n2 - 1] <= 11 && g2[n2 - 1] - g2[0] == n2 - 1) {
        m.type = MT_PAIR_STRAIGHT; m.rank = static_cast<uint8_t>(g2[0]); m.len = static_cast<uint8_t>(n2);
        return m;
    }
    if (total <= 5 && n3 == 1) {
        m.rank = static_cast<uint8_t>(g3[0]); m.len = 1;
        if (total == 3) { m.type = MT_TRIPLE; return m; }
        if (total == 4 && n1 == 1) { m.type = MT_TRIPLE_SINGLE; return m; }
        if (total == 5 && n2 == 1) { m.type = MT_TRIPLE_PAIR; return m; }
        m.type = MT_INVALID; return m;
    }
    if (total == 6 && n4 == 1 && n1 == 2) {
        m.type = MT_FOUR_TWO_SINGLES; m.rank = static_cast<uint8_t>(g4[0]); m.len = 1;
        return m;
    }
    if (total == 8 && n4 == 1 && n2 == 2) {
        m.type = MT_FOUR_TWO_PAIRS; m.rank = static_cast<uint8_t>(g4[0]); m.len = 1;
        return m;
    }
    if (n3 >= 2 && g3[n3 - 1] <= 11 && g3[n3 - 1] - g3[0] == n3 - 1) {
        m.rank = static_cast<uint8_t>(g3[0]); m.len = static_cast<uint8_t>(n3);
        if (n3 * 3 == total) { m.type = MT_PLANE; return m; }
        if (n1 == n3 && n3 * 4 == total) { m.type = MT_PLANE_SINGLES; return m; }
        if (n2 == n3 && n3 * 5 == total) { m.type = MT_PLANE_PAIRS; return m; }
    }
    if (n4 >= 2 && n3 == 0 && g4[n4 - 1] <= 11 && g4[n4 - 1] - g4[0] == n4 - 1) {
        m.rank = static_cast<uint8_t>(g4[0]); m.len = static_cast<uint8_t>(n4);
        if (n4 * 4 == total) { m.type = MT_SHUTTLE; return m; }
        if (n1 == n4 * 2 && n4 * 6 == total) { m.type = MT_SHUTTLE_SINGLES; return m; }
        if (n2 == n4 * 2 && n4 * 8 == total) { m.type = MT_SHUTTLE_PAIRS; return m; }
    }
    m.type = MT_INVALID;
    return m;
}

inline Move identify_move_from_ids(const std::vector<int>& ids) {
    uint8_t cnts[15] = {0};
    for (int id : ids) cnts[card_id_to_rank(id)]++;
    return identify_move_from_counts(cnts);
}

// 递归枚举组合 (用于飞机/航天飞机带翼)
inline void emit_wing_combos(
    const Move& base,
    const int* cand,
    int n_cand,
    int k,
    int wing_cnt,
    uint8_t mt,
    int start_idx,
    int chosen,
    Move& cur,
    std::vector<Move>& out
) {
    if (chosen == k) {
        cur.type = mt;
        cur.cnt = static_cast<uint8_t>(base.cnt + k * wing_cnt);
        out.push_back(cur);
        return;
    }
    for (int i = start_idx; i <= n_cand - (k - chosen); ++i) {
        cur.c[cand[i]] = static_cast<uint8_t>(wing_cnt);
        emit_wing_combos(base, cand, n_cand, k, wing_cnt, mt, i + 1, chosen + 1, cur, out);
        cur.c[cand[i]] = 0;
    }
}

inline void generate_free_moves(const uint8_t cnts[15], std::vector<Move>& out, bool compact_wings = false) {
    out.clear();
    int singles[15], ns = 0;
    int pairs[15], np = 0;
    int triples[15], nt = 0;
    int quads[15], nq = 0;

    for (int r = 0; r < 15; ++r) {
        if (cnts[r] >= 1) singles[ns++] = r;
        if (r < 13) {
            if (cnts[r] >= 2) pairs[np++] = r;
            if (cnts[r] >= 3) triples[nt++] = r;
            if (cnts[r] == 4) quads[nq++] = r;
        }
    }

    // 1. 单张
    for (int i = 0; i < ns; ++i) {
        Move m; m.c[singles[i]] = 1; m.type = MT_SINGLE; m.rank = singles[i]; m.len = 1; m.cnt = 1;
        out.push_back(m);
    }
    // 2. 一对
    for (int i = 0; i < np; ++i) {
        Move m; m.c[pairs[i]] = 2; m.type = MT_PAIR; m.rank = pairs[i]; m.len = 1; m.cnt = 2;
        out.push_back(m);
    }
    // 3. 火箭
    if (cnts[13] == 1 && cnts[14] == 1) {
        Move m; m.c[13] = 1; m.c[14] = 1; m.type = MT_ROCKET; m.rank = 13; m.len = 1; m.cnt = 2;
        out.push_back(m);
    }
    // 4. 炸弹
    for (int i = 0; i < nq; ++i) {
        Move m; m.c[quads[i]] = 4; m.type = MT_BOMB; m.rank = quads[i]; m.len = 1; m.cnt = 4;
        out.push_back(m);
    }
    // 5. 三带
    for (int i = 0; i < nt; ++i) {
        int r = triples[i];
        Move base; base.c[r] = 3; base.type = MT_TRIPLE; base.rank = r; base.len = 1; base.cnt = 3;
        out.push_back(base);
        for (int j = 0; j < ns; ++j) {
            if (singles[j] == r) continue;
            Move m = base; m.c[singles[j]] = 1; m.type = MT_TRIPLE_SINGLE; m.cnt = 4;
            out.push_back(m);
        }
        for (int j = 0; j < np; ++j) {
            if (pairs[j] == r) continue;
            Move m = base; m.c[pairs[j]] = 2; m.type = MT_TRIPLE_PAIR; m.cnt = 5;
            out.push_back(m);
        }
    }
    // 6. 单顺
    for (int s = 0; s <= 7; ++s) {
        if (cnts[s] < 1) continue;
        Move m; m.type = MT_STRAIGHT; m.rank = s;
        for (int e = s; e < 12 && cnts[e] >= 1; ++e) {
            m.c[e] = 1;
            int len = e - s + 1;
            if (len >= 5) {
                m.len = static_cast<uint8_t>(len);
                m.cnt = static_cast<uint8_t>(len);
                out.push_back(m);
            }
        }
    }
    // 7. 双顺
    for (int s = 0; s <= 9; ++s) {
        if (cnts[s] < 2) continue;
        Move m; m.type = MT_PAIR_STRAIGHT; m.rank = s;
        for (int e = s; e < 12 && cnts[e] >= 2; ++e) {
            m.c[e] = 2;
            int len = e - s + 1;
            if (len >= 3) {
                m.len = static_cast<uint8_t>(len);
                m.cnt = static_cast<uint8_t>(len * 2);
                out.push_back(m);
            }
        }
    }
    // 8. 四带两只 / 四带两对
    for (int i = 0; i < nq; ++i) {
        int r = quads[i];
        Move base; base.c[r] = 4; base.rank = r; base.len = 1; base.cnt = 4;
        int cs[15], ncs = 0;
        for (int j = 0; j < ns; ++j) if (singles[j] != r) cs[ncs++] = singles[j];
        int lim_s = compact_wings ? std::min(ncs, 4) : ncs;
        for (int a = 0; a < lim_s; ++a) {
            for (int b = a + 1; b < lim_s; ++b) {
                Move m = base; m.c[cs[a]] = 1; m.c[cs[b]] = 1; m.type = MT_FOUR_TWO_SINGLES; m.cnt = 6;
                out.push_back(m);
            }
        }
        int cp[15], ncp = 0;
        for (int j = 0; j < np; ++j) if (pairs[j] != r) cp[ncp++] = pairs[j];
        int lim_p = compact_wings ? std::min(ncp, 4) : ncp;
        for (int a = 0; a < lim_p; ++a) {
            for (int b = a + 1; b < lim_p; ++b) {
                Move m = base; m.c[cp[a]] = 2; m.c[cp[b]] = 2; m.type = MT_FOUR_TWO_PAIRS; m.cnt = 8;
                out.push_back(m);
            }
        }
    }
    // 9. 飞机
    for (int s = 0; s <= 10; ++s) {
        if (cnts[s] < 3) continue;
        Move base; base.rank = s;
        for (int e = s; e < 12 && cnts[e] >= 3; ++e) {
            base.c[e] = 3;
            int k = e - s + 1;
            if (k >= 2) {
                base.type = MT_PLANE; base.len = k; base.cnt = static_cast<uint8_t>(k * 3);
                out.push_back(base);
                int cs[15], ncs = 0;
                for (int j = 0; j < ns; ++j) if (singles[j] < s || singles[j] > e) cs[ncs++] = singles[j];
                if (compact_wings && ncs > k + 2) ncs = k + 2;
                if (ncs >= k) {
                    Move cur = base;
                    emit_wing_combos(base, cs, ncs, k, 1, MT_PLANE_SINGLES, 0, 0, cur, out);
                }
                int cp[15], ncp = 0;
                for (int j = 0; j < np; ++j) if (pairs[j] < s || pairs[j] > e) cp[ncp++] = pairs[j];
                if (compact_wings && ncp > k + 2) ncp = k + 2;
                if (ncp >= k) {
                    Move cur = base;
                    emit_wing_combos(base, cp, ncp, k, 2, MT_PLANE_PAIRS, 0, 0, cur, out);
                }
            }
        }
    }
    // 10. 航天飞机
    for (int s = 0; s <= 10; ++s) {
        if (cnts[s] < 4) continue;
        Move base; base.rank = s;
        for (int e = s; e < 12 && cnts[e] >= 4; ++e) {
            base.c[e] = 4;
            int k = e - s + 1;
            if (k >= 2) {
                base.type = MT_SHUTTLE; base.len = k; base.cnt = static_cast<uint8_t>(k * 4);
                out.push_back(base);
                int cs[15], ncs = 0;
                for (int j = 0; j < ns; ++j) if (singles[j] < s || singles[j] > e) cs[ncs++] = singles[j];
                if (compact_wings && ncs > 2 * k + 1) ncs = 2 * k + 1;
                if (ncs >= 2 * k) {
                    Move cur = base;
                    emit_wing_combos(base, cs, ncs, 2 * k, 1, MT_SHUTTLE_SINGLES, 0, 0, cur, out);
                }
                int cp[15], ncp = 0;
                for (int j = 0; j < np; ++j) if (pairs[j] < s || pairs[j] > e) cp[ncp++] = pairs[j];
                if (compact_wings && ncp > 2 * k + 1) ncp = 2 * k + 1;
                if (ncp >= 2 * k) {
                    Move cur = base;
                    emit_wing_combos(base, cp, ncp, 2 * k, 2, MT_SHUTTLE_PAIRS, 0, 0, cur, out);
                }
            }
        }
    }
}

inline void generate_legal_moves(
    const uint8_t cnts[15],
    uint8_t last_type,
    uint8_t last_rank,
    uint8_t last_len,
    std::vector<Move>& out,
    bool compact_wings = false
) {
    if (last_type == MT_PASS) {
        generate_free_moves(cnts, out, compact_wings);
        return;
    }
    out.clear();
    out.push_back(Move()); // PASS
    if (last_type == MT_ROCKET) return;

    int singles[15], ns = 0;
    int pairs[15], np = 0;
    int triples[15], nt = 0;
    int quads[15], nq = 0;
    for (int r = 0; r < 15; ++r) {
        if (cnts[r] >= 1) singles[ns++] = r;
        if (r < 13) {
            if (cnts[r] >= 2) pairs[np++] = r;
            if (cnts[r] >= 3) triples[nt++] = r;
            if (cnts[r] == 4) quads[nq++] = r;
        }
    }

    switch (last_type) {
        case MT_SINGLE:
            for (int i = 0; i < ns; ++i) if (singles[i] > last_rank) {
                Move m; m.c[singles[i]] = 1; m.type = MT_SINGLE; m.rank = singles[i]; m.len = 1; m.cnt = 1;
                out.push_back(m);
            }
            break;
        case MT_PAIR:
            for (int i = 0; i < np; ++i) if (pairs[i] > last_rank) {
                Move m; m.c[pairs[i]] = 2; m.type = MT_PAIR; m.rank = pairs[i]; m.len = 1; m.cnt = 2;
                out.push_back(m);
            }
            break;
        case MT_TRIPLE:
            for (int i = 0; i < nt; ++i) if (triples[i] > last_rank) {
                Move m; m.c[triples[i]] = 3; m.type = MT_TRIPLE; m.rank = triples[i]; m.len = 1; m.cnt = 3;
                out.push_back(m);
            }
            break;
        case MT_TRIPLE_SINGLE:
            for (int i = 0; i < nt; ++i) if (triples[i] > last_rank) {
                int r = triples[i];
                Move base; base.c[r] = 3; base.type = MT_TRIPLE_SINGLE; base.rank = r; base.len = 1; base.cnt = 4;
                for (int j = 0; j < ns; ++j) if (singles[j] != r) {
                    Move m = base; m.c[singles[j]] = 1; out.push_back(m);
                }
            }
            break;
        case MT_TRIPLE_PAIR:
            for (int i = 0; i < nt; ++i) if (triples[i] > last_rank) {
                int r = triples[i];
                Move base; base.c[r] = 3; base.type = MT_TRIPLE_PAIR; base.rank = r; base.len = 1; base.cnt = 5;
                for (int j = 0; j < np; ++j) if (pairs[j] != r) {
                    Move m = base; m.c[pairs[j]] = 2; out.push_back(m);
                }
            }
            break;
        case MT_STRAIGHT:
            for (int s = last_rank + 1; s <= 12 - last_len; ++s) {
                bool ok = true;
                for (int r = s; r < s + last_len; ++r) if (cnts[r] < 1) { ok = false; break; }
                if (ok) {
                    Move m; m.type = MT_STRAIGHT; m.rank = s; m.len = last_len; m.cnt = last_len;
                    for (int r = s; r < s + last_len; ++r) m.c[r] = 1;
                    out.push_back(m);
                }
            }
            break;
        case MT_PAIR_STRAIGHT:
            for (int s = last_rank + 1; s <= 12 - last_len; ++s) {
                bool ok = true;
                for (int r = s; r < s + last_len; ++r) if (cnts[r] < 2) { ok = false; break; }
                if (ok) {
                    Move m; m.type = MT_PAIR_STRAIGHT; m.rank = s; m.len = last_len; m.cnt = static_cast<uint8_t>(last_len * 2);
                    for (int r = s; r < s + last_len; ++r) m.c[r] = 2;
                    out.push_back(m);
                }
            }
            break;
        case MT_FOUR_TWO_SINGLES:
            for (int i = 0; i < nq; ++i) if (quads[i] > last_rank) {
                int r = quads[i];
                Move base; base.c[r] = 4; base.type = MT_FOUR_TWO_SINGLES; base.rank = r; base.len = 1; base.cnt = 6;
                int cs[15], ncs = 0;
                for (int j = 0; j < ns; ++j) if (singles[j] != r) cs[ncs++] = singles[j];
                int lim = compact_wings ? std::min(ncs, 4) : ncs;
                for (int a = 0; a < lim; ++a)
                    for (int b = a + 1; b < lim; ++b) {
                        Move m = base; m.c[cs[a]] = 1; m.c[cs[b]] = 1; out.push_back(m);
                    }
            }
            break;
        case MT_FOUR_TWO_PAIRS:
            for (int i = 0; i < nq; ++i) if (quads[i] > last_rank) {
                int r = quads[i];
                Move base; base.c[r] = 4; base.type = MT_FOUR_TWO_PAIRS; base.rank = r; base.len = 1; base.cnt = 8;
                int cp[15], ncp = 0;
                for (int j = 0; j < np; ++j) if (pairs[j] != r) cp[ncp++] = pairs[j];
                int lim = compact_wings ? std::min(ncp, 4) : ncp;
                for (int a = 0; a < lim; ++a)
                    for (int b = a + 1; b < lim; ++b) {
                        Move m = base; m.c[cp[a]] = 2; m.c[cp[b]] = 2; out.push_back(m);
                    }
            }
            break;
        case MT_PLANE:
        case MT_PLANE_SINGLES:
        case MT_PLANE_PAIRS:
            for (int s = last_rank + 1; s <= 12 - last_len; ++s) {
                bool ok = true;
                for (int r = s; r < s + last_len; ++r) if (cnts[r] < 3) { ok = false; break; }
                if (!ok) continue;
                Move base; base.rank = s; base.len = last_len; base.cnt = static_cast<uint8_t>(last_len * 3);
                for (int r = s; r < s + last_len; ++r) base.c[r] = 3;
                if (last_type == MT_PLANE) {
                    base.type = MT_PLANE; out.push_back(base);
                } else if (last_type == MT_PLANE_SINGLES) {
                    int cs[15], ncs = 0;
                    for (int j = 0; j < ns; ++j) if (singles[j] < s || singles[j] >= s + last_len) cs[ncs++] = singles[j];
                    if (compact_wings && ncs > last_len + 2) ncs = last_len + 2;
                    if (ncs >= last_len) {
                        Move cur = base;
                        emit_wing_combos(base, cs, ncs, last_len, 1, MT_PLANE_SINGLES, 0, 0, cur, out);
                    }
                } else {
                    int cp[15], ncp = 0;
                    for (int j = 0; j < np; ++j) if (pairs[j] < s || pairs[j] >= s + last_len) cp[ncp++] = pairs[j];
                    if (compact_wings && ncp > last_len + 2) ncp = last_len + 2;
                    if (ncp >= last_len) {
                        Move cur = base;
                        emit_wing_combos(base, cp, ncp, last_len, 2, MT_PLANE_PAIRS, 0, 0, cur, out);
                    }
                }
            }
            break;
        case MT_SHUTTLE:
        case MT_SHUTTLE_SINGLES:
        case MT_SHUTTLE_PAIRS:
            for (int s = last_rank + 1; s <= 12 - last_len; ++s) {
                bool ok = true;
                for (int r = s; r < s + last_len; ++r) if (cnts[r] < 4) { ok = false; break; }
                if (!ok) continue;
                Move base; base.rank = s; base.len = last_len; base.cnt = static_cast<uint8_t>(last_len * 4);
                for (int r = s; r < s + last_len; ++r) base.c[r] = 4;
                if (last_type == MT_SHUTTLE) {
                    base.type = MT_SHUTTLE; out.push_back(base);
                } else if (last_type == MT_SHUTTLE_SINGLES) {
                    int cs[15], ncs = 0;
                    for (int j = 0; j < ns; ++j) if (singles[j] < s || singles[j] >= s + last_len) cs[ncs++] = singles[j];
                    if (compact_wings && ncs > 2 * last_len + 1) ncs = 2 * last_len + 1;
                    if (ncs >= 2 * last_len) {
                        Move cur = base;
                        emit_wing_combos(base, cs, ncs, 2 * last_len, 1, MT_SHUTTLE_SINGLES, 0, 0, cur, out);
                    }
                } else {
                    int cp[15], ncp = 0;
                    for (int j = 0; j < np; ++j) if (pairs[j] < s || pairs[j] >= s + last_len) cp[ncp++] = pairs[j];
                    if (compact_wings && ncp > 2 * last_len + 1) ncp = 2 * last_len + 1;
                    if (ncp >= 2 * last_len) {
                        Move cur = base;
                        emit_wing_combos(base, cp, ncp, 2 * last_len, 2, MT_SHUTTLE_PAIRS, 0, 0, cur, out);
                    }
                }
            }
            break;
        default:
            break;
    }

    // 炸弹压制
    for (int i = 0; i < nq; ++i) {
        if (last_type != MT_BOMB || quads[i] > last_rank) {
            Move m; m.c[quads[i]] = 4; m.type = MT_BOMB; m.rank = quads[i]; m.len = 1; m.cnt = 4;
            out.push_back(m);
        }
    }
    // 火箭压制
    if (cnts[13] == 1 && cnts[14] == 1) {
        Move m; m.c[13] = 1; m.c[14] = 1; m.type = MT_ROCKET; m.rank = 13; m.len = 1; m.cnt = 2;
        out.push_back(m);
    }
}

} // namespace ddz
