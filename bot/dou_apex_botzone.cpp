// ==========================================================================
// DouApex: Botzone FightTheLandlord2 RL + Equilibrium Bid + Endgame Solver
// Auto-bundled single-file C++17 source for Botzone cpp17 (G++ 7.2.0 -O2)
// ==========================================================================


// ---------- rules.hpp ----------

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


// ---------- mini_json.hpp ----------

// 极简零依赖 JSON 解析器（专为 Botzone FightTheLandlord2 协议定制，支持任意嵌套对象/数组/整数/字符串）

#include <cctype>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace mjson {

struct Value {
    enum Type { NUL, BOOL, INT, DOUBLE, STR, ARR, OBJ } type = NUL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    bool is_null() const { return type == NUL; }
    bool is_arr() const { return type == ARR; }
    bool is_obj() const { return type == OBJ; }
    bool has(const std::string& k) const { return type == OBJ && obj.find(k) != obj.end(); }
    const Value& operator[](const std::string& k) const {
        static const Value empty;
        if (type != OBJ) return empty;
        auto it = obj.find(k);
        return it == obj.end() ? empty : it->second;
    }
    const Value& operator[](size_t idx) const {
        static const Value empty;
        if (type != ARR || idx >= arr.size()) return empty;
        return arr[idx];
    }
    size_t size() const {
        if (type == ARR) return arr.size();
        if (type == OBJ) return obj.size();
        return 0;
    }
    int as_int(int def = 0) const {
        if (type == INT) return static_cast<int>(i);
        if (type == DOUBLE) return static_cast<int>(d);
        if (type == STR && !s.empty()) return std::stoi(s);
        return def;
    }
    std::vector<int> as_int_vec() const {
        std::vector<int> res;
        if (type != ARR) return res;
        res.reserve(arr.size());
        for (const auto& v : arr) res.push_back(v.as_int());
        return res;
    }
};

class Parser {
    const std::string& src_;
    size_t p_ = 0;

    void skip_ws() {
        while (p_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[p_]))) ++p_;
    }

    char peek() {
        skip_ws();
        return p_ < src_.size() ? src_[p_] : '\0';
    }

    std::string parse_string() {
        ++p_; // skip '"'
        std::string out;
        while (p_ < src_.size()) {
            char c = src_[p_++];
            if (c == '"') break;
            if (c == '\\' && p_ < src_.size()) {
                char e = src_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    Value parse_number() {
        size_t start = p_;
        bool is_float = false;
        if (src_[p_] == '-') ++p_;
        while (p_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[p_]))) ++p_;
        if (p_ < src_.size() && src_[p_] == '.') {
            is_float = true;
            ++p_;
            while (p_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[p_]))) ++p_;
        }
        if (p_ < src_.size() && (src_[p_] == 'e' || src_[p_] == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < src_.size() && (src_[p_] == '+' || src_[p_] == '-')) ++p_;
            while (p_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[p_]))) ++p_;
        }
        Value v;
        std::string sub = src_.substr(start, p_ - start);
        if (is_float) {
            v.type = Value::DOUBLE;
            v.d = std::stod(sub);
            v.i = static_cast<int64_t>(v.d);
        } else {
            v.type = Value::INT;
            v.i = std::stoll(sub);
            v.d = static_cast<double>(v.i);
        }
        return v;
    }

public:
    explicit Parser(const std::string& s) : src_(s) {}

    Value parse() {
        char c = peek();
        if (c == '{') {
            ++p_;
            Value v; v.type = Value::OBJ;
            if (peek() == '}') { ++p_; return v; }
            while (p_ < src_.size()) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (p_ < src_.size() && src_[p_] == ':') ++p_;
                v.obj[key] = parse();
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == '}') { ++p_; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            Value v; v.type = Value::ARR;
            if (peek() == ']') { ++p_; return v; }
            while (p_ < src_.size()) {
                v.arr.push_back(parse());
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == ']') { ++p_; break; }
                break;
            }
            return v;
        }
        if (c == '"') {
            Value v; v.type = Value::STR; v.s = parse_string(); return v;
        }
        if (c == 't') { p_ += 4; Value v; v.type = Value::BOOL; v.b = true; return v; }
        if (c == 'f') { p_ += 5; Value v; v.type = Value::BOOL; v.b = false; return v; }
        if (c == 'n') { p_ += 4; Value v; v.type = Value::NUL; return v; }
        return parse_number();
    }
};

inline Value parse(const std::string& s) {
    Parser p(s);
    return p.parse();
}

inline std::string escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

} // namespace mjson


// ---------- nn_engine.hpp ----------

// DouApex C++17 极速深度学习推理引擎
// 支持:
// 1. Conv1D + BatchNorm1D 无损融合推理 + Shared Prefix Conv1 优化（39 个公共状态通道仅卷积 1 次！）
// 2. #ifdef _BOTZONE_ONLINE 自动使用 Botzone 内置 Eigen/Dense SIMD GEMM；离线环境零依赖纯 C++ 展开 GEMM
// 3. 完整支持 3 x ResnetCardNet (含双头 WP+ADP 融合) + BotzoneBidNet + BeliefNet
// 4. IEEE 754 FP16 查表极速解码（总权重文件仅 ~23 MB，加载耗时 < 50ms）

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>


#ifdef _BOTZONE_ONLINE
#include <Eigen/Dense>
#define DOU_USE_EIGEN 1
#else
#define DOU_USE_EIGEN 0
#endif

namespace ddz {

// 预计算 IEEE 754 FP16 -> FP32 查表 (65536 项, 256KB)
inline const float* fp16_lut() {
    static float lut[65536];
    static bool inited = false;
    if (!inited) {
        for (uint32_t h = 0; h < 65536; ++h) {
            uint32_t sign = (h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t f_bits = 0;
            if (exp == 0) {
                if (mant == 0) {
                    f_bits = sign;
                } else {
                    exp = 1;
                    while ((mant & 0x0400u) == 0) {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x03FFu;
                    f_bits = sign | ((exp + 112) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                f_bits = sign | 0x7F800000u | (mant << 13);
            } else {
                f_bits = sign | ((exp + 112) << 23) | (mant << 13);
            }
            float val;
            std::memcpy(&val, &f_bits, 4);
            lut[h] = val;
        }
        inited = true;
    }
    return lut;
}

inline void read_tensor(std::ifstream& in, std::vector<float>& dst, size_t count, bool is_fp16) {
    dst.resize(count);
    if (is_fp16) {
        std::vector<uint16_t> tmp(count);
        in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(count * 2));
        const float* lut = fp16_lut();
        for (size_t i = 0; i < count; ++i) dst[i] = lut[tmp[i]];
    } else {
        in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * 4));
    }
}

struct Conv1DLayer {
    int out_c = 0, in_c = 0, k = 0, stride = 1, pad = 0;
    std::vector<float> w; // (out_c, in_c * k) 行优先存储
    std::vector<float> b; // (out_c,)

    void load(std::ifstream& in, bool is_fp16) {
        int meta[5];
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        out_c = meta[0]; in_c = meta[1]; k = meta[2]; stride = meta[3]; pad = meta[4];
        read_tensor(in, w, static_cast<size_t>(out_c) * in_c * k, is_fp16);
        read_tensor(in, b, static_cast<size_t>(out_c), false);
    }
};

struct LinearLayer {
    int out_f = 0, in_f = 0;
    std::vector<float> w; // (out_f, in_f) 行优先
    std::vector<float> b; // (out_f,)

    void load(std::ifstream& in, bool is_fp16) {
        int meta[2];
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        out_f = meta[0]; in_f = meta[1];
        read_tensor(in, w, static_cast<size_t>(out_f) * in_f, is_fp16);
        read_tensor(in, b, static_cast<size_t>(out_f), false);
    }
};

struct ResBlock1D {
    Conv1DLayer conv1;
    Conv1DLayer conv2;
    bool has_sc = false;
    Conv1DLayer sc;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        conv2.load(in, is_fp16);
        int flag = 0;
        in.read(reinterpret_cast<char*>(&flag), sizeof(flag));
        has_sc = (flag != 0);
        if (has_sc) sc.load(in, is_fp16);
    }
};

// =========================================================================
// 核心矩阵乘法与 1D 卷积算子（Eigen SIMD 或手写 4 路展开）
// =========================================================================

// Y(M, N) = X(M, K) * W^T(K, N) + b(N)
// 其中 X 是行优先 (M, K)，W 是行优先 (N, K)，Y 是行优先 (M, N)
inline void gemm_nt_bias(const float* X, const float* W, const float* b, float* Y, int M, int K, int N) {
#if DOU_USE_EIGEN
    using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMat> mX(X, M, K);
    Eigen::Map<const RowMat> mW(W, N, K);
    Eigen::Map<RowMat> mY(Y, M, N);
    mY.noalias() = mX * mW.transpose();
    Eigen::Map<const Eigen::RowVectorXf> vb(b, N);
    mY.rowwise() += vb;
#else
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* w_row = W + static_cast<size_t>(n) * K;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                acc0 += x_row[k] * w_row[k];
                acc1 += x_row[k + 1] * w_row[k + 1];
                acc2 += x_row[k + 2] * w_row[k + 2];
                acc3 += x_row[k + 3] * w_row[k + 3];
            }
            float acc = b[n] + (acc0 + acc1) + (acc2 + acc3);
            for (; k < K; ++k) acc += x_row[k] * w_row[k];
            y_row[n] = acc;
        }
    }
#endif
}

// 批量 Conv1D: 输入 X 布局为 (B, in_c, L_in)，输出 Y 布局为 (B, out_c, L_out)
// 通过 im2col 将单个 batch 或全部 batch 转为 GEMM：
// col 布局为 (B * L_out, in_c * k)，则 out_tmp = col * W^T + b -> (B * L_out, out_c)，再转置回 (B, out_c, L_out)
inline void conv1d_batch(
    const Conv1DLayer& layer,
    const float* X,
    int B,
    int L_in,
    std::vector<float>& Y_out,
    std::vector<float>& col_buf,
    std::vector<float>& tmp_out
) {
    const int L_out = (L_in + 2 * layer.pad - layer.k) / layer.stride + 1;
    const int K_dim = layer.in_c * layer.k;
    const int M = B * L_out;
    col_buf.resize(static_cast<size_t>(M) * K_dim);
    tmp_out.resize(static_cast<size_t>(M) * layer.out_c);
    Y_out.resize(static_cast<size_t>(B) * layer.out_c * L_out);

    // 构建 im2col 矩阵: 对每个 (b, lo) 收集 in_c * k 个值
    for (int b = 0; b < B; ++b) {
        const float* xb = X + static_cast<size_t>(b) * layer.in_c * L_in;
        for (int lo = 0; lo < L_out; ++lo) {
            float* col_row = col_buf.data() + static_cast<size_t>(b * L_out + lo) * K_dim;
            int base_in = lo * layer.stride - layer.pad;
            for (int ic = 0; ic < layer.in_c; ++ic) {
                const float* xic = xb + static_cast<size_t>(ic) * L_in;
                float* dst = col_row + ic * layer.k;
                for (int ki = 0; ki < layer.k; ++ki) {
                    int pos = base_in + ki;
                    dst[ki] = (pos >= 0 && pos < L_in) ? xic[pos] : 0.0f;
                }
            }
        }
    }

    gemm_nt_bias(col_buf.data(), layer.w.data(), layer.b.data(), tmp_out.data(), M, K_dim, layer.out_c);

    // 转置 (B, L_out, out_c) -> (B, out_c, L_out)
    for (int b = 0; b < B; ++b) {
        float* yb = Y_out.data() + static_cast<size_t>(b) * layer.out_c * L_out;
        const float* tb = tmp_out.data() + static_cast<size_t>(b * L_out) * layer.out_c;
        for (int lo = 0; lo < L_out; ++lo) {
            const float* trow = tb + static_cast<size_t>(lo) * layer.out_c;
            for (int oc = 0; oc < layer.out_c; ++oc) {
                yb[static_cast<size_t>(oc) * L_out + lo] = trow[oc];
            }
        }
    }
}

inline void relu_inplace(std::vector<float>& v) {
    for (float& x : v) if (x < 0.0f) x = 0.0f;
}

inline void leaky_relu_inplace(std::vector<float>& v, float slope = 0.01f) {
    for (float& x : v) if (x < 0.0f) x *= slope;
}

inline float gelu_scalar(float x) {
    // 精确 erf GELU (与 PyTorch F.gelu 默认完全一致)
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

inline float sigmoid_scalar(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = std::exp(x);
        return e / (1.0f + e);
    }
}

inline float logit_scalar(float p) {
    if (p < 1e-4f) p = 1e-4f;
    if (p > 1.0f - 1e-4f) p = 1.0f - 1e-4f;
    return std::log(p / (1.0f - p));
}

// =========================================================================
// 三个网络定义: ResnetCardModel / BidModel / BeliefModel
// =========================================================================

struct ResnetCardModel {
    Conv1DLayer conv1;
    ResBlock1D blocks[6]; // layer1(0,1), layer2(2,3), layer3(4,5)
    LinearLayer linear1, linear2, linear3, linear4;
    bool has_wp = false;
    float wp_alpha = 0.0f;
    LinearLayer wp_head;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        for (int i = 0; i < 6; ++i) blocks[i].load(in, is_fp16);
        linear1.load(in, is_fp16);
        linear2.load(in, is_fp16);
        linear3.load(in, is_fp16);
        linear4.load(in, false);
        int hw = 0;
        in.read(reinterpret_cast<char*>(&hw), sizeof(hw));
        in.read(reinterpret_cast<char*>(&wp_alpha), sizeof(wp_alpha));
        has_wp = (hw != 0);
        if (has_wp) wp_head.load(in, false);
    }

    // 高效批量前向：
    // z_base: (39, 54) 公共状态特征 (对应 Python z[:, 1:40, :])
    // actions_54: (B, 54) B 个候选动作编码 (对应 Python z[:, 0, :])
    // x_base: (15,) 角色固定特征
    // 输出: out_score (融合得分), out_wp (校准后胜率概率 [0,1])
    void forward_batch(
        const float* z_base39,
        const float* actions_54,
        const float* x_base15,
        int B,
        std::vector<float>& out_score,
        std::vector<float>& out_wp,
        float alpha_override = -1.0f
    ) const {
        // Shared Prefix Conv1 优化：对公共的 39 通道 (ic = 1..39) 仅卷积 1 次，得到 base_c1(80, 27)！
        const int L1 = 27;
        float base_c1[80 * 27];
        for (int oc = 0; oc < 80; ++oc) {
            const float* w_oc = conv1.w.data() + static_cast<size_t>(oc) * (40 * 3);
            float bias = conv1.b[oc];
            for (int lo = 0; lo < L1; ++lo) {
                int base_in = lo * 2 - 1;
                float acc = bias;
                for (int ic = 1; ic < 40; ++ic) {
                    const float* xic = z_base39 + static_cast<size_t>(ic - 1) * 54;
                    const float* w_ic = w_oc + ic * 3;
                    if (base_in >= 0) acc += xic[base_in] * w_ic[0];
                    acc += xic[base_in + 1] * w_ic[1];
                    if (base_in + 2 < 54) acc += xic[base_in + 2] * w_ic[2];
                }
                base_c1[oc * L1 + lo] = acc;
            }
        }

        // 加上每个动作独有的 ic=0 通道并 ReLU，得到 h(B, 80, 27)
        std::vector<float> h(static_cast<size_t>(B) * 80 * L1);
        for (int b = 0; b < B; ++b) {
            const float* act = actions_54 + static_cast<size_t>(b) * 54;
            float* hb = h.data() + static_cast<size_t>(b) * 80 * L1;
            for (int oc = 0; oc < 80; ++oc) {
                const float* w0 = conv1.w.data() + static_cast<size_t>(oc) * (40 * 3);
                const float* bc_row = base_c1 + oc * L1;
                float* dst = hb + oc * L1;
                for (int lo = 0; lo < L1; ++lo) {
                    int base_in = lo * 2 - 1;
                    float acc = bc_row[lo];
                    if (base_in >= 0) acc += act[base_in] * w0[0];
                    acc += act[base_in + 1] * w0[1];
                    if (base_in + 2 < 54) acc += act[base_in + 2] * w0[2];
                    dst[lo] = acc > 0.0f ? acc : 0.0f;
                }
            }
        }

        std::vector<float> buf1, buf2, sc_buf, col_buf, tmp_out;
        int cur_L = 27;
        const int next_L[6] = {14, 14, 7, 7, 4, 4};

        for (int bi = 0; bi < 6; ++bi) {
            const ResBlock1D& blk = blocks[bi];
            conv1d_batch(blk.conv1, h.data(), B, cur_L, buf1, col_buf, tmp_out);
            relu_inplace(buf1);
            conv1d_batch(blk.conv2, buf1.data(), B, next_L[bi], buf2, col_buf, tmp_out);
            if (blk.has_sc) {
                conv1d_batch(blk.sc, h.data(), B, cur_L, sc_buf, col_buf, tmp_out);
                for (size_t i = 0; i < buf2.size(); ++i) {
                    float v = buf2[i] + sc_buf[i];
                    buf2[i] = v > 0.0f ? v : 0.0f;
                }
            } else {
                for (size_t i = 0; i < buf2.size(); ++i) {
                    float v = buf2[i] + h[i];
                    buf2[i] = v > 0.0f ? v : 0.0f;
                }
            }
            h.swap(buf2);
            cur_L = next_L[bi];
        }

        // 拼接 [x, x, x, x, h_flat] -> (B, 1340)
        const int feat_dim = 320 * 4;
        const int fc_in_dim = feat_dim + 60;
        std::vector<float> fc_in(static_cast<size_t>(B) * fc_in_dim);
        for (int b = 0; b < B; ++b) {
            float* dst = fc_in.data() + static_cast<size_t>(b) * fc_in_dim;
            for (int rep = 0; rep < 4; ++rep) {
                std::memcpy(dst + rep * 15, x_base15, 15 * sizeof(float));
            }
            std::memcpy(dst + 60, h.data() + static_cast<size_t>(b) * feat_dim, feat_dim * sizeof(float));
        }

        std::vector<float> f1(static_cast<size_t>(B) * 1024);
        gemm_nt_bias(fc_in.data(), linear1.w.data(), linear1.b.data(), f1.data(), B, fc_in_dim, 1024);
        leaky_relu_inplace(f1, 0.01f);

        std::vector<float> f2(static_cast<size_t>(B) * 512);
        gemm_nt_bias(f1.data(), linear2.w.data(), linear2.b.data(), f2.data(), B, 1024, 512);
        leaky_relu_inplace(f2, 0.01f);

        std::vector<float> f3(static_cast<size_t>(B) * 256);
        gemm_nt_bias(f2.data(), linear3.w.data(), linear3.b.data(), f3.data(), B, 512, 256);
        leaky_relu_inplace(f3, 0.01f);

        std::vector<float> adp(static_cast<size_t>(B));
        gemm_nt_bias(f3.data(), linear4.w.data(), linear4.b.data(), adp.data(), B, 256, 1);
        leaky_relu_inplace(adp, 0.01f);

        out_score.resize(B);
        out_wp.resize(B);

        if (has_wp) {
            std::vector<float> wp_logit(static_cast<size_t>(B));
            gemm_nt_bias(f3.data(), wp_head.w.data(), wp_head.b.data(), wp_logit.data(), B, 256, 1);
            float eff_a = (alpha_override >= 0.0f) ? alpha_override : wp_alpha;
            for (int b = 0; b < B; ++b) {
                float wp = sigmoid_scalar(wp_logit[b]);
                float adp_p = sigmoid_scalar(adp[b] * 8.0f);
                out_wp[b] = wp;
                out_score[b] = eff_a * wp + (1.0f - eff_a) * adp_p;
            }
        } else {
            for (int b = 0; b < B; ++b) {
                out_score[b] = adp[b];
                out_wp[b] = sigmoid_scalar(adp[b] * 8.0f);
            }
        }
    }
};

struct BidModel {
    bool loaded = false;
    LinearLayer in_proj, res1_a, res1_b, res2_a, res2_b, head_elo, head_wp;

    void load(std::ifstream& in) {
        int present = 0;
        in.read(reinterpret_cast<char*>(&present), sizeof(present));
        loaded = (present != 0);
        if (!loaded) return;
        in_proj.load(in, false);
        res1_a.load(in, false);
        res1_b.load(in, false);
        res2_a.load(in, false);
        res2_b.load(in, false);
        head_elo.load(in, false);
        head_wp.load(in, false);
    }

    void forward(const float feat92[92], float elo_q[4], float wp_probs[2]) const {
        const int H = in_proj.out_f;
        std::vector<float> h(H), t1(H), t2(H);
        gemm_nt_bias(feat92, in_proj.w.data(), in_proj.b.data(), h.data(), 1, 92, H);
        for (float& v : h) v = gelu_scalar(v);

        gemm_nt_bias(h.data(), res1_a.w.data(), res1_a.b.data(), t1.data(), 1, H, H);
        for (float& v : t1) v = gelu_scalar(v);
        gemm_nt_bias(t1.data(), res1_b.w.data(), res1_b.b.data(), t2.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += gelu_scalar(t2[i]);

        gemm_nt_bias(h.data(), res2_a.w.data(), res2_a.b.data(), t1.data(), 1, H, H);
        for (float& v : t1) v = gelu_scalar(v);
        gemm_nt_bias(t1.data(), res2_b.w.data(), res2_b.b.data(), t2.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += gelu_scalar(t2[i]);

        gemm_nt_bias(h.data(), head_elo.w.data(), head_elo.b.data(), elo_q, 1, H, 4);
        float wp_logits[2];
        gemm_nt_bias(h.data(), head_wp.w.data(), head_wp.b.data(), wp_logits, 1, H, 2);
        wp_probs[0] = sigmoid_scalar(wp_logits[0]);
        wp_probs[1] = sigmoid_scalar(wp_logits[1]);
    }
};

struct BeliefModel {
    bool loaded = false;
    LinearLayer fc1, fc2, fc3, fc4;

    void load(std::ifstream& in) {
        int present = 0;
        in.read(reinterpret_cast<char*>(&present), sizeof(present));
        loaded = (present != 0);
        if (!loaded) return;
        fc1.load(in, false);
        fc2.load(in, false);
        fc3.load(in, false);
        fc4.load(in, false);
    }

    void forward(const float feat408[408], float probs15[15]) const {
        const int H = fc1.out_f;
        std::vector<float> h(H), t(H), h3(128);
        gemm_nt_bias(feat408, fc1.w.data(), fc1.b.data(), h.data(), 1, 408, H);
        relu_inplace(h);
        gemm_nt_bias(h.data(), fc2.w.data(), fc2.b.data(), t.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += (t[i] > 0.0f ? t[i] : 0.0f);
        gemm_nt_bias(h.data(), fc3.w.data(), fc3.b.data(), h3.data(), 1, H, 128);
        relu_inplace(h3);
        float logits[15];
        gemm_nt_bias(h3.data(), fc4.w.data(), fc4.b.data(), logits, 1, 128, 15);
        for (int r = 0; r < 15; ++r) probs15[r] = sigmoid_scalar(logits[r]);
    }
};

struct DouApexWeights {
    ResnetCardModel card[3];   // 主模型 A: 0=landlord, 1=landlord_down, 2=landlord_up
    BidModel bid;
    BeliefModel belief;

    // v2/v3 扩展: 通用多模型异构集成 (支持双模型或三模型: WP-ResNet + VRPO-v2 + VRPO-r1)
    float ens_w_a = 1.0f;
    std::vector<float> extra_w;
    std::vector<std::array<ResnetCardModel, 3>> extra_cards;

    // v2/v3 扩展: 去偏置标定蒙特卡洛底牌叫分参数 (Debiased MC Auction)
    bool has_mc_cal = false;
    float mc_c0 = 0.0f, mc_cbid = 1.0f, mc_cmcwp = 0.0f, mc_cmcsc = 0.0f;
    float mc_gamma = 0.0f, mc_delta0 = 0.0f;
    int mc_num = 12;

    bool load_from_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return false;
        char magic[8];
        in.read(magic, 8);
        if (std::memcmp(magic, "DOUAPEX1", 8) != 0) return false;
        uint32_t ver = 0, flags = 0;
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&flags), 4);
        bool is_fp16 = (flags & 1u) != 0;
        for (int i = 0; i < 3; ++i) card[i].load(in, is_fp16);
        bid.load(in);
        belief.load(in);
        ens_w_a = 1.0f;
        extra_w.clear();
        extra_cards.clear();
        has_mc_cal = false;
        if (ver == 2 && in.good()) {
            int hcb = 0;
            float wb = 0.0f;
            in.read(reinterpret_cast<char*>(&hcb), 4);
            in.read(reinterpret_cast<char*>(&wb), 4);
            if (hcb != 0) {
                ens_w_a = 1.0f - wb;
                extra_w.push_back(wb);
                extra_cards.emplace_back();
                for (int i = 0; i < 3; ++i) extra_cards.back()[i].load(in, is_fp16);
            }
            int hmc = 0;
            in.read(reinterpret_cast<char*>(&hmc), 4);
            has_mc_cal = (hmc != 0);
            if (has_mc_cal) {
                float params[6];
                in.read(reinterpret_cast<char*>(params), sizeof(params));
                in.read(reinterpret_cast<char*>(&mc_num), 4);
                mc_c0 = params[0]; mc_cbid = params[1];
                mc_cmcwp = params[2]; mc_cmcsc = params[3];
                mc_gamma = params[4]; mc_delta0 = params[5];
            }
        } else if (ver >= 3 && in.good()) {
            int num_extra = 0;
            in.read(reinterpret_cast<char*>(&num_extra), 4);
            in.read(reinterpret_cast<char*>(&ens_w_a), 4);
            for (int e = 0; e < num_extra; ++e) {
                float we = 0.0f;
                in.read(reinterpret_cast<char*>(&we), 4);
                extra_w.push_back(we);
                extra_cards.emplace_back();
                for (int i = 0; i < 3; ++i) extra_cards.back()[i].load(in, is_fp16);
            }
            int hmc = 0;
            in.read(reinterpret_cast<char*>(&hmc), 4);
            has_mc_cal = (hmc != 0);
            if (has_mc_cal) {
                float params[6];
                in.read(reinterpret_cast<char*>(params), sizeof(params));
                in.read(reinterpret_cast<char*>(&mc_num), 4);
                mc_c0 = params[0]; mc_cbid = params[1];
                mc_cmcwp = params[2]; mc_cmcsc = params[3];
                mc_gamma = params[4]; mc_delta0 = params[5];
            }
        }
        return in.good() || in.eof();
    }
};

// =========================================================================
// 特征编码工具函数（与 Python ml/features.py 100% 比特级对齐）
// =========================================================================

inline void counts_to_54(const uint8_t cnts[15], float out[54]) {
    std::memset(out, 0, 54 * sizeof(float));
    for (int r = 0; r < 13; ++r) {
        int c = cnts[r];
        for (int k = 0; k < c; ++k) out[r * 4 + k] = 1.0f;
    }
    if (cnts[13]) out[52] = 1.0f;
    if (cnts[14]) out[53] = 1.0f;
}

inline void encode_bid_features_cpp(
    const uint8_t hand_cnt[15],
    int seat,
    const std::vector<int>& bid_history,
    float out[92]
) {
    std::memset(out, 0, 92 * sizeof(float));
    counts_to_54(hand_cnt, out);
    float* f = out + 54;
    int total = 0;
    for (int r = 0; r < 15; ++r) total += hand_cnt[r];
    f[0] = total / 20.0f;
    f[1] = static_cast<float>(hand_cnt[14]);
    f[2] = static_cast<float>(hand_cnt[13]);
    f[3] = (hand_cnt[13] && hand_cnt[14]) ? 1.0f : 0.0f;
    f[4] = hand_cnt[12] / 4.0f;
    f[5] = hand_cnt[11] / 4.0f;
    f[6] = hand_cnt[10] / 4.0f;
    f[7] = hand_cnt[9] / 4.0f;

    int num_bombs = 0, num_triples = 0, num_pairs = 0, num_singles = 0;
    for (int r = 0; r < 15; ++r) {
        if (r < 13) {
            if (hand_cnt[r] == 4) num_bombs++;
            else if (hand_cnt[r] == 3) num_triples++;
            else if (hand_cnt[r] == 2) num_pairs++;
            else if (hand_cnt[r] == 1) num_singles++;
        } else if (hand_cnt[r] == 1) {
            num_singles++;
        }
    }
    f[8] = num_bombs / 3.0f;
    f[9] = num_triples / 4.0f;
    f[10] = num_pairs / 6.0f;
    f[11] = num_singles / 10.0f;

    float control = hand_cnt[14] * 3.0f + hand_cnt[13] * 2.2f + hand_cnt[12] * 1.4f +
                    hand_cnt[11] * 0.7f + num_bombs * 3.5f + ((hand_cnt[13] && hand_cnt[14]) ? 2.5f : 0.0f);
    f[12] = control / 15.0f;

    int max_st = 0, cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 1) { if (++cur > max_st) max_st = cur; } else cur = 0; }
    f[13] = max_st / 12.0f;

    int max_ps = 0; cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 2) { if (++cur > max_ps) max_ps = cur; } else cur = 0; }
    f[14] = max_ps / 8.0f;

    int max_pl = 0; cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 3) { if (++cur > max_pl) max_pl = cur; } else cur = 0; }
    f[15] = max_pl / 4.0f;

    int small_s = 0, small_c = 0;
    for (int r = 0; r < 5; ++r) {
        if (hand_cnt[r] == 1) small_s++;
        small_c += hand_cnt[r];
    }
    f[16] = small_s / 5.0f;
    f[17] = small_c / 10.0f;

    int present = 0, rsum = 0;
    for (int r = 0; r < 15; ++r) {
        if (hand_cnt[r] > 0) present++;
        rsum += r * hand_cnt[r];
    }
    f[18] = present / 15.0f;
    if (total > 0) f[19] = rsum / (14.0f * total);

    uint8_t rem[15];
    std::memcpy(rem, hand_cnt, 15);
    int turns = 0;
    if (rem[13] && rem[14]) { rem[13] = rem[14] = 0; turns++; }
    for (int r = 0; r < 13; ++r) if (rem[r] == 4) { rem[r] = 0; turns++; }
    while (true) {
        int best_s = -1, best_l = 0, s = 0;
        while (s < 12) {
            if (rem[s] >= 1) {
                int e = s;
                while (e < 12 && rem[e] >= 1) e++;
                if (e - s >= 5 && e - s > best_l) { best_s = s; best_l = e - s; }
                s = e;
            } else s++;
        }
        if (best_l >= 5) {
            for (int r = best_s; r < best_s + best_l; ++r) rem[r]--;
            turns++;
        } else break;
    }
    int rt = 0, rp = 0, rs = 0;
    for (int r = 0; r < 15; ++r) {
        if (r < 13 && rem[r] == 3) rt++;
        else if (r < 13 && rem[r] == 2) rp++;
        else if (rem[r] == 1) rs++;
    }
    int absorb = std::min(rt, rs + rp);
    turns += rt + rp + rs - absorb;
    f[20] = turns / 12.0f;
    f[21] = (hand_cnt[12] >= 2) ? 1.0f : 0.0f;
    f[22] = (hand_cnt[11] >= 2) ? 1.0f : 0.0f;
    f[23] = (hand_cnt[14] && hand_cnt[12] >= 2) ? 1.0f : 0.0f;

    float* seat_oh = out + 78;
    seat_oh[seat] = 1.0f;

    float* bv = out + 81;
    int max_b = 0;
    if (bid_history.size() >= 1) { bv[bid_history[0]] = 1.0f; max_b = std::max(max_b, bid_history[0]); }
    if (bid_history.size() >= 2) { bv[4 + bid_history[1]] = 1.0f; max_b = std::max(max_b, bid_history[1]); }
    bv[8] = max_b / 3.0f;
    bv[9] = (!bid_history.empty() && max_b == 0) ? 1.0f : 0.0f;
    bv[10] = (max_b < 3) ? ((max_b + 1) / 3.0f) : 1.0f;
}

} // namespace ddz


// ---------- endgame_solver.hpp ----------

// DouApex 必胜锁死求解器 (Guaranteed-Win Lock) + 零分配共享置换表高速残局 Alpha-Beta 求解器

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>


namespace ddz {

// =========================================================================
// Layer 1: 绝对必胜锁死检测 (Guaranteed-Win Lock Solver, 零假阳性!)
// =========================================================================

inline bool is_unbeatable_against_union(
    const Move& m,
    const uint8_t opp_union[15],
    int max_enemy_cards
) {
    if (m.type == MT_PASS) return false;
    if (m.type == MT_ROCKET) return true;

    if (max_enemy_cards >= 2 && opp_union[13] >= 1 && opp_union[14] >= 1) return false;

    if (max_enemy_cards >= 4) {
        int start_r = (m.type == MT_BOMB) ? (m.rank + 1) : 0;
        for (int r = start_r; r < 13; ++r) {
            if (opp_union[r] == 4) return false;
        }
    }
    if (m.type == MT_BOMB) return true;

    if (max_enemy_cards < m.cnt) return true;

    switch (m.type) {
        case MT_SINGLE:
            for (int r = m.rank + 1; r < 15; ++r) if (opp_union[r] >= 1) return false;
            return true;
        case MT_PAIR:
            for (int r = m.rank + 1; r < 13; ++r) if (opp_union[r] >= 2) return false;
            return true;
        case MT_TRIPLE:
        case MT_TRIPLE_SINGLE:
        case MT_TRIPLE_PAIR: {
            for (int r = m.rank + 1; r < 13; ++r) {
                if (opp_union[r] >= 3) {
                    if (m.type == MT_TRIPLE) return false;
                    if (m.type == MT_TRIPLE_SINGLE) {
                        for (int s = 0; s < 15; ++s) if (s != r && opp_union[s] >= 1) return false;
                    } else {
                        for (int p = 0; p < 13; ++p) if (p != r && opp_union[p] >= 2) return false;
                    }
                }
            }
            return true;
        }
        case MT_STRAIGHT: {
            for (int s = m.rank + 1; s <= 12 - m.len; ++s) {
                bool ok = true;
                for (int r = s; r < s + m.len; ++r) if (opp_union[r] < 1) { ok = false; break; }
                if (ok) return false;
            }
            return true;
        }
        case MT_PAIR_STRAIGHT: {
            for (int s = m.rank + 1; s <= 12 - m.len; ++s) {
                bool ok = true;
                for (int r = s; r < s + m.len; ++r) if (opp_union[r] < 2) { ok = false; break; }
                if (ok) return false;
            }
            return true;
        }
        case MT_PLANE:
        case MT_PLANE_SINGLES:
        case MT_PLANE_PAIRS: {
            for (int s = m.rank + 1; s <= 12 - m.len; ++s) {
                bool ok = true;
                for (int r = s; r < s + m.len; ++r) if (opp_union[r] < 3) { ok = false; break; }
                if (ok) return false;
            }
            return true;
        }
        case MT_FOUR_TWO_SINGLES:
        case MT_FOUR_TWO_PAIRS:
            for (int r = m.rank + 1; r < 13; ++r) if (opp_union[r] == 4) return false;
            return true;
        case MT_SHUTTLE:
        case MT_SHUTTLE_SINGLES:
        case MT_SHUTTLE_PAIRS: {
            for (int s = m.rank + 1; s <= 12 - m.len; ++s) {
                bool ok = true;
                for (int r = s; r < s + m.len; ++r) if (opp_union[r] < 4) { ok = false; break; }
                if (ok) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

class GuaranteedLockSolver {
    uint64_t hand_key(const uint8_t c[15]) const {
        uint64_t h = 1469598103934665603ULL;
        for (int r = 0; r < 15; ++r) {
            h ^= static_cast<uint64_t>(c[r] + 1);
            h *= 1099511628211ULL;
        }
        return h;
    }

    int dfs_free(
        uint8_t hand[15],
        int total,
        const uint8_t opp_union[15],
        int max_enemy,
        int max_depth,
        int& calls,
        std::unordered_map<uint64_t, int>& memo
    ) {
        if (total == 0) return 0;
        Move all = identify_move_from_counts(hand);
        if (all.type != MT_INVALID && all.type != MT_PASS) return 1;
        if (max_depth <= 1 || calls >= 1200) return 0;

        uint64_t hk = hand_key(hand);
        auto it = memo.find(hk);
        if (it != memo.end()) return it->second;

        calls++;
        std::vector<Move> moves;
        generate_free_moves(hand, moves, true);

        std::vector<const Move*> unbeat;
        for (const auto& m : moves) {
            if (is_unbeatable_against_union(m, opp_union, max_enemy)) {
                unbeat.push_back(&m);
            }
        }
        std::sort(unbeat.begin(), unbeat.end(), [](const Move* a, const Move* b) {
            return a->cnt > b->cnt;
        });

        int best_d = 0;
        for (const Move* pm : unbeat) {
            for (int r = 0; r < 15; ++r) hand[r] -= pm->c[r];
            int sub = dfs_free(hand, total - pm->cnt, opp_union, max_enemy, max_depth - 1, calls, memo);
            for (int r = 0; r < 15; ++r) hand[r] += pm->c[r];
            if (sub > 0) {
                best_d = sub + 1;
                break;
            }
        }
        memo[hk] = best_d;
        return best_d;
    }

public:
    int find_lock_move(
        const uint8_t my_cnt[15],
        int my_total,
        const uint8_t opp_union[15],
        int max_enemy_cards,
        const std::vector<Move>& legal_moves,
        Move& best_move
    ) {
        for (const auto& m : legal_moves) {
            if (m.cnt == my_total && m.type != MT_PASS) {
                best_move = m;
                return 1;
            }
        }
        if (my_total > 17) return 0;

        uint8_t hand[15];
        std::memcpy(hand, my_cnt, 15);
        std::unordered_map<uint64_t, int> memo;
        int calls = 0;

        int best_steps = 99;
        bool found = false;
        for (const auto& m : legal_moves) {
            if (m.type == MT_PASS) continue;
            if (!is_unbeatable_against_union(m, opp_union, max_enemy_cards)) continue;
            for (int r = 0; r < 15; ++r) hand[r] -= m.c[r];
            int sub = dfs_free(hand, my_total - m.cnt, opp_union, max_enemy_cards, 6, calls, memo);
            for (int r = 0; r < 15; ++r) hand[r] += m.c[r];
            if (sub > 0 && sub + 1 < best_steps) {
                best_steps = sub + 1;
                best_move = m;
                found = true;
                if (best_steps == 2) return 2;
            }
        }
        return found ? best_steps : 0;
    }
};

// =========================================================================
// Layer 2: 零堆分配 + 跨候选共享 Zobrist 置换表 高速双明牌 Alpha-Beta 残局求解器
// =========================================================================

struct ZobristTable {
    uint64_t card_hash[3][15][5];
    uint64_t turn_hash[3];
    uint64_t last_type_hash[20];
    uint64_t last_rank_hash[16];
    uint64_t last_len_hash[16];
    uint64_t pass_hash[3];

    ZobristTable() {
        std::mt19937_64 rng(0xD0AD123456789ABCULL);
        for (int s = 0; s < 3; ++s)
            for (int r = 0; r < 15; ++r)
                for (int c = 0; c < 5; ++c)
                    card_hash[s][r][c] = rng();
        for (int s = 0; s < 3; ++s) turn_hash[s] = rng();
        for (int t = 0; t < 20; ++t) last_type_hash[t] = rng();
        for (int r = 0; r < 16; ++r) last_rank_hash[r] = rng();
        for (int l = 0; l < 16; ++l) last_len_hash[l] = rng();
        for (int p = 0; p < 3; ++p) pass_hash[p] = rng();
    }
};

struct TTEntry {
    uint64_t key;
    uint16_t gen;
    int8_t val; // +1 = 地主胜, -1 = 农民胜, 0 = 空
    uint8_t pad;
};

class ExactEndgameSolver {
    static constexpr size_t TT_SIZE = 1 << 20; // 1,048,576 slots (~16 MB，低碰撞高命中！)
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    static constexpr int MAX_PLY = 96;

    ZobristTable zob_;
    std::vector<TTEntry> tt_;
    std::vector<Move> move_pool_[MAX_PLY]; // 预分配按深度复用的动作池，搜索零堆分配！
    uint16_t killer_[MAX_PLY][2];          // 同层杀手着法缓存 (引发剪枝动作优先尝试!)
    int hist_[18][16];                     // History Heuristic 历史剪枝启发表 (type x rank)
    uint16_t gen_ = 0;

    int landlord_ = 0;
    int node_limit_ = 120000;
    int nodes_ = 0;
    bool aborted_ = false;
    std::chrono::steady_clock::time_point deadline_;

    static inline uint16_t encode_move_sig(const Move& m) {
        return static_cast<uint16_t>((static_cast<uint16_t>(m.type) << 8) |
                                     (static_cast<uint16_t>(m.rank & 0x0F) << 4) |
                                     static_cast<uint16_t>(m.len & 0x0F));
    }

    inline uint64_t compute_cards_hash(const Hand hands[3]) const {
        uint64_t h = 0;
        for (int s = 0; s < 3; ++s)
            for (int r = 0; r < 15; ++r)
                h ^= zob_.card_hash[s][r][hands[s].c[r]];
        return h;
    }

    int ab_search(
        Hand hands[3],
        int curr,
        uint8_t lt,
        uint8_t lr,
        uint8_t ll,
        int last_seat,
        int pass_streak,
        int ply,
        uint64_t cards_hash
    ) {
        if ((++nodes_ & 1023) == 0) {
            if (nodes_ >= node_limit_ || std::chrono::steady_clock::now() >= deadline_) {
                aborted_ = true;
                return 0;
            }
        }
        if (aborted_ || ply >= MAX_PLY - 1) return 0;

        bool is_max = (curr == landlord_);
        uint8_t eff_lt = (pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : lt;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : lr;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : ll;
        int eff_ps = (eff_lt == MT_PASS) ? 0 : pass_streak;

        // 1. 自由出牌时快速检测：一手出完 OR 火箭+一手出完 OR 无敌大炸弹/最大单对+一手出完！
        if (eff_lt == MT_PASS) {
            Move all = identify_move_from_counts(hands[curr].c);
            if (all.type != MT_INVALID && all.type != MT_PASS) {
                return is_max ? 1 : -1;
            }
            if (hands[curr].c[13] == 1 && hands[curr].c[14] == 1 && hands[curr].total > 2) {
                uint8_t rem[15];
                std::memcpy(rem, hands[curr].c, 15);
                rem[13] = 0; rem[14] = 0;
                Move rem_all = identify_move_from_counts(rem);
                if (rem_all.type != MT_INVALID && rem_all.type != MT_PASS) {
                    return is_max ? 1 : -1;
                }
            }
            if (hands[curr].total > 2) {
                int o1 = (curr + 1) % 3, o2 = (curr + 2) % 3;
                bool opp_rocket = (hands[o1].c[13] && hands[o1].c[14]) || (hands[o2].c[13] && hands[o2].c[14]);
                if (!opp_rocket) {
                    int max_opp_bomb = -1;
                    for (int r = 12; r >= 0; --r) {
                        if (hands[o1].c[r] == 4 || hands[o2].c[r] == 4) { max_opp_bomb = r; break; }
                    }
                    if (hands[curr].total > 4) {
                        for (int r = 12; r > max_opp_bomb; --r) {
                            if (hands[curr].c[r] == 4) {
                                uint8_t rem[15];
                                std::memcpy(rem, hands[curr].c, 15);
                                rem[r] = 0;
                                Move rem_all = identify_move_from_counts(rem);
                                if (rem_all.type != MT_INVALID && rem_all.type != MT_PASS) {
                                    return is_max ? 1 : -1;
                                }
                            }
                        }
                    }
                    if (max_opp_bomb < 0) {
                        int max_opp_s = -1, max_opp_p = -1;
                        for (int r = 14; r >= 0; --r) {
                            if (hands[o1].c[r] >= 1 || hands[o2].c[r] >= 1) { max_opp_s = r; break; }
                        }
                        for (int r = 12; r >= 0; --r) {
                            if (hands[o1].c[r] >= 2 || hands[o2].c[r] >= 2) { max_opp_p = r; break; }
                        }
                        for (int r = 14; r > max_opp_s; --r) {
                            if (hands[curr].c[r] >= 1) {
                                uint8_t rem[15];
                                std::memcpy(rem, hands[curr].c, 15);
                                rem[r] -= 1;
                                Move rem_all = identify_move_from_counts(rem);
                                if (rem_all.type != MT_INVALID && rem_all.type != MT_PASS) {
                                    return is_max ? 1 : -1;
                                }
                            }
                        }
                        if (hands[curr].total > 2) {
                            for (int r = 12; r > max_opp_p; --r) {
                                if (hands[curr].c[r] >= 2) {
                                    uint8_t rem[15];
                                    std::memcpy(rem, hands[curr].c, 15);
                                    rem[r] -= 2;
                                    Move rem_all = identify_move_from_counts(rem);
                                    if (rem_all.type != MT_INVALID && rem_all.type != MT_PASS) {
                                        return is_max ? 1 : -1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. O(1) 增量查共享 Zobrist 世代置换表
        uint64_t hkey = cards_hash ^ zob_.turn_hash[curr];
        if (eff_lt != MT_PASS) {
            hkey ^= zob_.last_type_hash[eff_lt] ^ zob_.last_rank_hash[eff_lr] ^ zob_.last_len_hash[eff_ll] ^ zob_.pass_hash[eff_ps];
        }
        TTEntry& slot = tt_[hkey & TT_MASK];
        if (slot.gen == gen_ && slot.val != 0 && slot.key == hkey) {
            return slot.val;
        }

        // 3. 零分配生成合法动作
        std::vector<Move>& moves = move_pool_[ply];
        generate_legal_moves(hands[curr].c, eff_lt, eff_lr, eff_ll, moves, true);
        const size_t M = moves.size();

        // 4. 极速检查一步出完
        for (size_t i = 0; i < M; ++i) {
            if (moves[i].cnt == hands[curr].total && moves[i].type != MT_PASS) {
                int res = is_max ? 1 : -1;
                slot.key = hkey;
                slot.gen = gen_;
                slot.val = static_cast<int8_t>(res);
                return res;
            }
        }

        // 5. 单次预计算启发式分 + 同层 Killer Move 优先 + 惰性选择排序 (Lazy Move Picking, 剪枝零冗余排序!)
        bool teammate_leading = (!is_max && eff_lt != MT_PASS && last_seat != landlord_);
        int enemy_min_cards = is_max
            ? std::min(hands[(landlord_ + 1) % 3].total, hands[(landlord_ + 2) % 3].total)
            : hands[landlord_].total;
        int mate_cards = 99;
        if (!is_max) {
            int mate = (curr == (landlord_ + 1) % 3) ? (landlord_ + 2) % 3 : (landlord_ + 1) % 3;
            mate_cards = hands[mate].total;
        }
        const uint16_t k0 = killer_[ply][0];
        const uint16_t k1 = killer_[ply][1];

        int score_arr[512];
        const bool use_stack = (M <= 512);
        std::vector<int> score_heap;
        int* sc_ptr = score_arr;
        if (!use_stack) {
            score_heap.resize(M);
            sc_ptr = score_heap.data();
        }

        for (size_t i = 0; i < M; ++i) {
            const Move& m = moves[i];
            int score = 0;
            if (m.type == MT_PASS) {
                if (teammate_leading) score = 650;
                else if (enemy_min_cards <= 2) score = -650;
                else score = -50;
            } else {
                score = static_cast<int>(m.cnt) * 45;
                if (m.type == MT_BOMB || m.type == MT_ROCKET) {
                    score -= (enemy_min_cards <= 4 ? 10 : 140);
                }
                if (eff_lt == MT_PASS) {
                    score -= static_cast<int>(m.rank) * 3;
                    if (enemy_min_cards == 1 && m.type == MT_SINGLE) score -= 240;
                    if (mate_cards == 1 && m.type == MT_SINGLE && m.rank <= 7) score += 500 - static_cast<int>(m.rank) * 15;
                } else {
                    if (enemy_min_cards <= 2) score += static_cast<int>(m.rank) * 6;
                    else score -= static_cast<int>(m.rank) * 2;
                }
            }
            if (m.type != MT_PASS) {
                uint16_t sig = encode_move_sig(m);
                if (sig == k0) score += 450;
                else if (sig == k1) score += 280;
                if (m.type < 18 && m.rank < 16) score += std::min(300, hist_[m.type][m.rank]);
            }
            sc_ptr[i] = score;
        }

        int nxt = (curr + 1) % 3;
        bool has_unknown = false;

        for (size_t i = 0; i < M; ++i) {
            // 惰性选择第 i 优动作（仅 O(M-i) 扫描，一旦前 1~2 步剪枝直接返回，省去全量排序！）
            size_t best_j = i;
            int best_s = sc_ptr[i];
            for (size_t j = i + 1; j < M; ++j) {
                if (sc_ptr[j] > best_s) {
                    best_s = sc_ptr[j];
                    best_j = j;
                }
            }
            if (best_j != i) {
                std::swap(moves[i], moves[best_j]);
                std::swap(sc_ptr[i], sc_ptr[best_j]);
            }

            const Move m = moves[i];
            int val = 0;
            if (m.type == MT_PASS) {
                val = ab_search(hands, nxt, eff_lt, eff_lr, eff_ll, last_seat, eff_ps + 1, ply + 1, cards_hash);
            } else {
                uint64_t next_ch = cards_hash;
                for (int r = 0; r < 15; ++r) {
                    if (m.c[r] > 0) {
                        uint8_t oc = hands[curr].c[r];
                        uint8_t nc = static_cast<uint8_t>(oc - m.c[r]);
                        next_ch ^= zob_.card_hash[curr][r][oc] ^ zob_.card_hash[curr][r][nc];
                    }
                }
                hands[curr].apply_move(m);
                val = ab_search(hands, nxt, m.type, m.rank, m.len, curr, 0, ply + 1, next_ch);
                hands[curr].undo_move(m);
            }
            if (aborted_) return 0;
            if (val == 0) {
                has_unknown = true;
            } else if ((is_max && val == 1) || (!is_max && val == -1)) {
                if (m.type != MT_PASS) {
                    uint16_t sig = encode_move_sig(m);
                    if (sig != killer_[ply][0]) {
                        killer_[ply][1] = killer_[ply][0];
                        killer_[ply][0] = sig;
                    }
                    if (m.type < 18 && m.rank < 16) hist_[m.type][m.rank] += 8;
                }
                slot.key = hkey;
                slot.gen = gen_;
                slot.val = static_cast<int8_t>(val);
                return val;
            }
        }

        if (has_unknown) return 0;
        int lose_val = is_max ? -1 : 1;
        slot.key = hkey;
        slot.gen = gen_;
        slot.val = static_cast<int8_t>(lose_val);
        return lose_val;
    }

public:
    ExactEndgameSolver() : tt_(TT_SIZE) {
        std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
        std::memset(killer_, 0xFF, sizeof(killer_));
        std::memset(hist_, 0, sizeof(hist_));
        for (int i = 0; i < MAX_PLY; ++i) move_pool_[i].reserve(128);
    }

    // 世代号零清零开销切换世界（省去每世界 16MB memset！跨候选共享全部已解子树！）
    void begin_world(int landlord_seat) {
        if (++gen_ == 0) {
            std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
            gen_ = 1;
        }
        std::memset(killer_, 0xFF, sizeof(killer_));
        // 历史启发表轻量衰减（保留同一局内跨世界的强着法排序记忆！）
        for (int t = 0; t < 18; ++t)
            for (int r = 0; r < 16; ++r)
                hist_[t][r] >>= 1;
        landlord_ = landlord_seat;
    }

    int eval_move_in_current_world(
        const Hand init_hands[3],
        int my_seat,
        uint8_t last_t,
        uint8_t last_r,
        uint8_t last_l,
        int last_seat,
        int pass_streak,
        const Move& cand_move,
        int node_limit,
        std::chrono::steady_clock::time_point deadline
    ) {
        node_limit_ = node_limit;
        nodes_ = 0;
        aborted_ = false;
        deadline_ = deadline;

        Hand hands[3] = {init_hands[0], init_hands[1], init_hands[2]};
        if (cand_move.cnt == hands[my_seat].total && cand_move.type != MT_PASS) return 1;

        int nxt = (my_seat + 1) % 3;
        int raw = 0;
        if (cand_move.type == MT_PASS) {
            uint64_t ch = compute_cards_hash(hands);
            raw = ab_search(hands, nxt, last_t, last_r, last_l, last_seat, pass_streak + 1, 0, ch);
        } else {
            hands[my_seat].apply_move(cand_move);
            uint64_t ch = compute_cards_hash(hands);
            raw = ab_search(hands, nxt, cand_move.type, cand_move.rank, cand_move.len, my_seat, 0, 0, ch);
        }
        if (raw == 0) return 0;
        bool i_am_ll = (my_seat == landlord_);
        return (i_am_ll ? raw : -raw);
    }
};

// 基于 BeliefNet 概率 + 亮明底牌硬约束 的精确计数约束确定化采样器 (Gumbel-Top-K)
inline void sample_opponent_hands(
    const uint8_t other_cnt[15],
    const uint8_t pub_rem_ll[15],
    int my_seat,
    int landlord_seat,
    int nxt_left,
    int prv_left,
    const float p_nxt[15],
    std::mt19937& rng,
    Hand& out_nxt,
    Hand& out_prv
) {
    out_nxt = Hand();
    out_prv = Hand();
    int nxt_seat = (my_seat + 1) % 3;
    int prv_seat = (my_seat + 2) % 3;

    uint8_t rem_pool[15];
    std::memcpy(rem_pool, other_cnt, 15);
    int need_nxt = nxt_left;
    int need_prv = prv_left;

    if (nxt_seat == landlord_seat) {
        for (int r = 0; r < 15; ++r) {
            int lock_c = std::min(static_cast<int>(pub_rem_ll[r]), static_cast<int>(rem_pool[r]));
            lock_c = std::min(lock_c, need_nxt);
            if (lock_c > 0) {
                out_nxt.add(r, lock_c);
                rem_pool[r] -= static_cast<uint8_t>(lock_c);
                need_nxt -= lock_c;
            }
        }
    } else if (prv_seat == landlord_seat) {
        for (int r = 0; r < 15; ++r) {
            int lock_c = std::min(static_cast<int>(pub_rem_ll[r]), static_cast<int>(rem_pool[r]));
            lock_c = std::min(lock_c, need_prv);
            if (lock_c > 0) {
                out_prv.add(r, lock_c);
                rem_pool[r] -= static_cast<uint8_t>(lock_c);
                need_prv -= lock_c;
            }
        }
    }

    struct CardKey {
        float key;
        int rank;
    };
    std::vector<CardKey> pool;
    pool.reserve(40);
    std::uniform_real_distribution<float> uni(1e-5f, 1.0f - 1e-5f);

    for (int r = 0; r < 15; ++r) {
        float p = std::min(0.985f, std::max(0.015f, p_nxt[r]));
        float logit = std::log(p / (1.0f - p));
        for (int k = 0; k < rem_pool[r]; ++k) {
            float u = uni(rng);
            float gumbel = -std::log(-std::log(u));
            pool.push_back({logit + gumbel, r});
        }
    }

    if (need_nxt > 0 && need_nxt < static_cast<int>(pool.size())) {
        std::nth_element(pool.begin(), pool.begin() + need_nxt, pool.end(),
            [](const CardKey& a, const CardKey& b) { return a.key > b.key; });
    }
    for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
        if (i < need_nxt) out_nxt.add(pool[i].rank, 1);
        else out_prv.add(pool[i].rank, 1);
    }
}

} // namespace ddz


// ---------- main.cpp ----------

// DouApex — Botzone FightTheLandlord2 C++17 混合智能体主程序
// 架构：
// 1. 强化学习微调的双头 WP-ResNet 动作价值网络 (Conv-BN 融合 + Shared Prefix Conv1 极速推理)
// 2. Botzone 专属均衡叫分网络 BotzoneBidNet + 首回合蒙特卡洛底牌模拟 (LandlordResNet 校准)
// 3. 对手手牌信念网络 BeliefNet + 必胜锁死求解器 (Guaranteed-Win Lock) + 信念采样残局精确 Alpha-Beta 求解器
// 4. 完整支持 Botzone 长时运行模式 (>>>BOTZONE_REQUEST_KEEP_RUNNING<<<) 与常规回放模式

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>


using namespace ddz;

namespace {

static const float X_LANDLORD[15] = {
    1.0f, 0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 5.0f, -4.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};
static const float X_FARMER[15] = {
    1.0f, 0.2f, 1.0f, 1.0f, 3.5f, 1.0f, 1.0f, 5.0f, 4.0f, 1.035f, 1.0f, 0.15f, 1.0f, 2.5f, 1.2f
};
static const uint8_t FULL_DECK[15] = {4,4,4,4,4,4,4,4,4,4,4,4,4,1,1};

struct PlayState {
    int my_seat = -1;
    int landlord = -1;
    int final_bid = 1;
    std::vector<int> bid_history; // 仅在已知部分填入
    std::vector<int> my_card_ids;
    uint8_t my_cnt[15] = {0};
    uint8_t pub_cnt[15] = {0};
    uint8_t played_cnt[3][15] = {{0}};
    int cards_left[3] = {17, 17, 17};
    int bomb_count = 0;

    std::vector<std::pair<int, Move>> history;
    uint8_t last_type = MT_PASS;
    uint8_t last_rank = 0;
    uint8_t last_len = 0;
    int last_seat = -1;
    int pass_streak = 0;

    bool play_inited = false;

    int role_idx(int seat) const {
        if (seat == landlord) return 0;                 // landlord
        if (seat == (landlord + 1) % 3) return 1;       // landlord_down
        return 2;                                        // landlord_up
    }

    void init_play_phase(
        int pos,
        int ll,
        int fbid,
        const std::vector<int>& own_ids,
        const std::vector<int>& pub_ids
    ) {
        my_seat = pos;
        landlord = ll;
        final_bid = fbid;
        std::memset(my_cnt, 0, 15);
        std::memset(pub_cnt, 0, 15);
        std::memset(played_cnt, 0, sizeof(played_cnt));
        cards_left[0] = cards_left[1] = cards_left[2] = 17;
        cards_left[ll] = 20;
        bomb_count = 0;
        history.clear();
        last_type = MT_PASS; last_rank = 0; last_len = 0; last_seat = -1; pass_streak = 0;

        my_card_ids = own_ids;
        for (int cid : pub_ids) pub_cnt[card_id_to_rank(cid)]++;
        if (my_seat == landlord) {
            my_card_ids.insert(my_card_ids.end(), pub_ids.begin(), pub_ids.end());
        }
        std::sort(my_card_ids.begin(), my_card_ids.end());
        for (int cid : my_card_ids) my_cnt[card_id_to_rank(cid)]++;
        play_inited = true;
    }

    void record_play(int seat, const std::vector<int>& ids) {
        Move m = identify_move_from_ids(ids);
        history.push_back({seat, m});
        if (m.type == MT_PASS) {
            pass_streak++;
        } else {
            pass_streak = 0;
            last_type = m.type;
            last_rank = m.rank;
            last_len = m.len;
            last_seat = seat;
            if (m.type == MT_BOMB || m.type == MT_ROCKET) bomb_count++;
            for (int r = 0; r < 15; ++r) played_cnt[seat][r] += m.c[r];
            cards_left[seat] -= m.cnt;
            if (seat == my_seat) {
                for (int r = 0; r < 15; ++r) my_cnt[r] -= m.c[r];
                for (int cid : ids) {
                    auto it = std::find(my_card_ids.begin(), my_card_ids.end(), cid);
                    if (it != my_card_ids.end()) my_card_ids.erase(it);
                }
            }
        }
    }

    void get_other_cnt(uint8_t out[15]) const {
        for (int r = 0; r < 15; ++r) {
            int rem = FULL_DECK[r] - my_cnt[r] - played_cnt[0][r] - played_cnt[1][r] - played_cnt[2][r];
            out[r] = static_cast<uint8_t>(std::max(0, rem));
        }
    }

    void encode_resnet_base_for(
        int view_seat,
        const uint8_t view_hand[15],
        const uint8_t view_other[15],
        float z_base39[39 * 54]
    ) const {
        std::memset(z_base39, 0, 39 * 54 * sizeof(float));
        int ll = landlord;
        int ld = (ll + 1) % 3;
        int lu = (ll + 2) % 3;

        if (cards_left[ll] >= 1 && cards_left[ll] <= 20) z_base39[cards_left[ll] - 1] = 1.0f;
        if (cards_left[lu] >= 1 && cards_left[lu] <= 17) z_base39[20 + cards_left[lu] - 1] = 1.0f;
        if (cards_left[ld] >= 1 && cards_left[ld] <= 17) z_base39[37 + cards_left[ld] - 1] = 1.0f;

        counts_to_54(view_hand, z_base39 + 1 * 54);
        counts_to_54(view_other, z_base39 + 2 * 54);
        counts_to_54(pub_cnt, z_base39 + 3 * 54);
        counts_to_54(played_cnt[ll], z_base39 + 4 * 54);
        counts_to_54(played_cnt[lu], z_base39 + 5 * 54);
        counts_to_54(played_cnt[ld], z_base39 + 6 * 54);

        for (int i = 7 * 54; i < 39 * 54; ++i) z_base39[i] = -1.0f;
        int h_total = static_cast<int>(history.size());
        int h_len = std::min(32, h_total);
        int start_slot = 32 - h_len;
        for (int idx = 0; idx < h_len; ++idx) {
            const Move& mv = history[h_total - 1 - idx].second;
            counts_to_54(mv.c, z_base39 + (7 + start_slot + idx) * 54);
        }
        (void)view_seat;
    }

    void encode_resnet_base(float z_base39[39 * 54]) const {
        uint8_t other_cnt[15];
        get_other_cnt(other_cnt);
        encode_resnet_base_for(my_seat, my_cnt, other_cnt, z_base39);
    }

    // 在模拟世界中推进一步规范动作（无需维护具体花色 card_ids，极速！）
    void record_sim_move(int seat, const Move& m, uint8_t sim_hands[3][15]) {
        history.push_back({seat, m});
        if (m.type == MT_PASS) {
            pass_streak++;
        } else {
            pass_streak = 0;
            last_type = m.type;
            last_rank = m.rank;
            last_len = m.len;
            last_seat = seat;
            if (m.type == MT_BOMB || m.type == MT_ROCKET) bomb_count++;
            for (int r = 0; r < 15; ++r) {
                played_cnt[seat][r] += m.c[r];
                sim_hands[seat][r] -= m.c[r];
            }
            cards_left[seat] -= m.cnt;
        }
    }

    void encode_belief_feat(float feat[408]) const {
        std::memset(feat, 0, 408 * sizeof(float));
        int nxt = (my_seat + 1) % 3;
        int prv = (my_seat + 2) % 3;
        uint8_t other_cnt[15];
        get_other_cnt(other_cnt);

        counts_to_54(my_cnt, feat + 0 * 54);
        counts_to_54(other_cnt, feat + 1 * 54);
        counts_to_54(pub_cnt, feat + 2 * 54);
        counts_to_54(played_cnt[my_seat], feat + 3 * 54);
        counts_to_54(played_cnt[nxt], feat + 4 * 54);
        counts_to_54(played_cnt[prv], feat + 5 * 54);

        uint8_t pub_rem[15];
        int pub_unplayed_sum = 0;
        for (int r = 0; r < 15; ++r) {
            int rem = static_cast<int>(pub_cnt[r]) - static_cast<int>(played_cnt[landlord][r]);
            pub_rem[r] = static_cast<uint8_t>(std::max(0, rem));
            pub_unplayed_sum += pub_rem[r];
        }
        counts_to_54(pub_rem, feat + 6 * 54);

        // pass_max (12 维，起始偏移 378)
        float* pm = feat + 378;
        uint8_t act_t = MT_PASS, act_r = 0;
        int ps = 0;
        for (const auto& kv : history) {
            int s = kv.first;
            const Move& mv = kv.second;
            if (mv.type == MT_PASS) {
                if (act_t != MT_PASS && ps < 2) {
                    int base = (s == nxt) ? 0 : ((s == prv) ? 3 : -1);
                    if (base >= 0) {
                        float v = (act_r + 1) / 15.0f;
                        if (act_t == MT_SINGLE) pm[base + 0] = std::max(pm[base + 0], v);
                        else if (act_t == MT_PAIR) pm[base + 1] = std::max(pm[base + 1], v);
                        else if (act_t == MT_TRIPLE || act_t == MT_TRIPLE_SINGLE || act_t == MT_TRIPLE_PAIR)
                            pm[base + 2] = std::max(pm[base + 2], v);
                        pm[s == nxt ? 6 : 7] += 0.05f;
                    }
                }
                ps++;
            } else {
                ps = 0; act_t = mv.type; act_r = mv.rank;
                if (mv.type == MT_BOMB || mv.type == MT_ROCKET) {
                    if (s == nxt) pm[8] += 0.5f;
                    else if (s == prv) pm[9] += 0.5f;
                }
            }
        }
        pm[10] = cards_left[nxt] / 20.0f;
        pm[11] = cards_left[prv] / 20.0f;

        // meta (18 维，起始偏移 390)
        float* meta = feat + 390;
        meta[0] = (my_seat == landlord) ? 1.0f : 0.0f;
        meta[1] = (nxt == landlord) ? 1.0f : 0.0f;
        meta[2] = (prv == landlord) ? 1.0f : 0.0f;
        int rel_seats[3] = {my_seat, nxt, prv};
        for (int idx = 0; idx < 3; ++idx) {
            int sa = rel_seats[idx];
            if (sa < static_cast<int>(bid_history.size())) {
                meta[3 + idx] = bid_history[sa] / 3.0f;
                meta[6 + idx] = 1.0f;
            }
        }
        meta[9] = final_bid / 3.0f;
        meta[10] = cards_left[my_seat] / 20.0f;
        meta[11] = cards_left[nxt] / static_cast<float>(std::max(1, cards_left[nxt] + cards_left[prv]));
        meta[12] = pub_unplayed_sum / 3.0f;
        meta[13] = bomb_count / 4.0f;
        meta[14] = history.size() / 60.0f;
        meta[15] = (cards_left[nxt] == 1) ? 1.0f : 0.0f;
        meta[16] = (cards_left[prv] == 1) ? 1.0f : 0.0f;
        meta[17] = (cards_left[nxt] <= 2 || cards_left[prv] <= 2) ? 1.0f : 0.0f;
    }

    std::vector<int> move_to_card_ids(const Move& m) const {
        uint8_t need[15];
        std::memcpy(need, m.c, 15);
        std::vector<int> res;
        res.reserve(m.cnt);
        for (int cid : my_card_ids) {
            int r = card_id_to_rank(cid);
            if (need[r] > 0) {
                res.push_back(cid);
                need[r]--;
            }
        }
        return res;
    }
};

class DouApexEngine {
    DouApexWeights w_;
    GuaranteedLockSolver lock_solver_;
    ExactEndgameSolver endgame_solver_;
    bool loaded_ = false;
    int eg_cap_ = 30; // 残局 PIMC 触发总牌数上限 (黄金甜点30; 0=关闭PIMC, -1=关闭全部搜索)

public:
    void set_eg_cap(int cap) { eg_cap_ = cap; }
    bool init(const std::string& weight_path) {
        loaded_ = w_.load_from_file(weight_path);
        return loaded_;
    }

    // 统一多模型集成推理（支持单模 / 双模 / 三模 + AlphaDou 炸弹态势自适应 alpha 门控 + 大分支 Top-32 防 TLE）
    void eval_card_ensemble(
        int ridx,
        const float* z_base39,
        const float* act54,
        int N,
        std::vector<float>& out_scores,
        std::vector<float>& out_wps,
        float alpha_override = -1.0f
    ) const {
        const float* x_vec = (ridx == 0) ? X_LANDLORD : X_FARMER;
        w_.card[ridx].forward_batch(z_base39, act54, x_vec, N, out_scores, out_wps, alpha_override);
        if (!w_.extra_cards.empty()) {
            float wa = w_.ens_w_a;
            if (N <= 48) {
                for (int i = 0; i < N; ++i) {
                    out_scores[i] *= wa;
                    out_wps[i] *= wa;
                }
                std::vector<float> sc_e, wp_e;
                for (size_t e = 0; e < w_.extra_cards.size(); ++e) {
                    float we = w_.extra_w[e];
                    if (we <= 1e-4f) continue;
                    w_.extra_cards[e][ridx].forward_batch(z_base39, act54, x_vec, N, sc_e, wp_e, alpha_override);
                    for (int i = 0; i < N; ++i) {
                        out_scores[i] += we * sc_e[i];
                        out_wps[i] += we * wp_e[i];
                    }
                }
            } else {
                constexpr int TOP_K = 32;
                std::vector<int> ord(N);
                for (int i = 0; i < N; ++i) ord[i] = i;
                std::partial_sort(ord.begin(), ord.begin() + TOP_K, ord.end(), [&](int a, int b) {
                    return out_scores[a] > out_scores[b];
                });
                std::vector<float> sub_act(static_cast<size_t>(TOP_K) * 54);
                for (int k = 0; k < TOP_K; ++k) {
                    std::memcpy(sub_act.data() + static_cast<size_t>(k) * 54,
                                act54 + static_cast<size_t>(ord[k]) * 54, 54 * sizeof(float));
                }
                std::vector<float> sub_sc(TOP_K), sub_wp(TOP_K);
                for (int k = 0; k < TOP_K; ++k) {
                    sub_sc[k] = out_scores[ord[k]] * wa;
                    sub_wp[k] = out_wps[ord[k]] * wa;
                }
                std::vector<float> sc_e, wp_e;
                for (size_t e = 0; e < w_.extra_cards.size(); ++e) {
                    float we = w_.extra_w[e];
                    if (we <= 1e-4f) continue;
                    w_.extra_cards[e][ridx].forward_batch(z_base39, sub_act.data(), x_vec, TOP_K, sc_e, wp_e, alpha_override);
                    for (int k = 0; k < TOP_K; ++k) {
                        sub_sc[k] += we * sc_e[k];
                        sub_wp[k] += we * wp_e[k];
                    }
                }
                for (int i = 0; i < N; ++i) out_scores[i] -= 10.0f;
                for (int k = 0; k < TOP_K; ++k) {
                    out_scores[ord[k]] = sub_sc[k];
                    out_wps[ord[k]] = sub_wp[k];
                }
            }
        }
    }

    // AlphaDou 炸弹态势检测：判断己方手牌或未出外牌中是否存在潜在炸弹或火箭
    static bool has_potential_bomb(const uint8_t my_cnt[15], const uint8_t other_cnt[15]) {
        if ((my_cnt[13] && my_cnt[14]) || (other_cnt[13] && other_cnt[14])) return true;
        for (int r = 0; r < 13; ++r) {
            if (my_cnt[r] == 4 || other_cnt[r] == 4) return true;
        }
        return false;
    }

    // 叫分决策：自研均衡叫分网络 BotzoneBidNet + 去偏置 Platt 标定蒙特卡洛底牌模拟
    int decide_bid(
        const std::vector<int>& own_ids,
        const std::vector<int>& bid_hist,
        std::string& debug_out
    ) {
        auto t0 = std::chrono::steady_clock::now();
        uint8_t cnt[15] = {0};
        for (int cid : own_ids) cnt[card_id_to_rank(cid)]++;
        int seat = static_cast<int>(bid_hist.size());
        int max_b = 0;
        for (int b : bid_hist) max_b = std::max(max_b, b);

        std::vector<int> legal = {0};
        for (int b = max_b + 1; b <= 3; ++b) legal.push_back(b);

        if (!loaded_ || !w_.bid.loaded) {
            debug_out = "{\"phase\":\"bid\",\"fallback\":1}";
            return 0;
        }

        float feat92[92];
        encode_bid_features_cpp(cnt, seat, bid_hist, feat92);
        float elo_q[4], wp_probs[2];
        w_.bid.forward(feat92, elo_q, wp_probs);

        float p_bid = wp_probs[0];
        float p_cal = p_bid;
        int mc_done = 0;

        // 若启用了经过 12,288 局验证的去偏置 MC 底牌模拟，则利用首回合充裕预算精校地主胜率
        if (w_.has_mc_cal && (w_.mc_gamma > 1e-4f || std::fabs(w_.mc_delta0) > 1e-4f)) {
            if (w_.mc_gamma > 1e-4f && w_.mc_num > 0) {
                static const uint8_t FULL_D[15] = {4,4,4,4,4,4,4,4,4,4,4,4,4,1,1};
                uint8_t rem_pool[40];
                int rem_n = 0;
                uint32_t hseed = 2026u;
                for (int r = 0; r < 15; ++r) {
                    hseed = hseed * 131u + static_cast<uint32_t>(cnt[r] + 1);
                    int left_r = static_cast<int>(FULL_D[r]) - static_cast<int>(cnt[r]);
                    for (int k = 0; k < left_r; ++k) rem_pool[rem_n++] = static_cast<uint8_t>(r);
                }
                std::mt19937 rng(hseed);
                auto mc_deadline = t0 + std::chrono::milliseconds(550);

                // 固定开局 z_base 模板
                float z_base[39 * 54];
                std::memset(z_base, 0, sizeof(z_base));
                z_base[19] = 1.0f;           // landlord 20
                z_base[20 + 16] = 1.0f;      // lu 17
                z_base[37 + 16] = 1.0f;      // ld 17
                for (int i = 7 * 54; i < 39 * 54; ++i) z_base[i] = -1.0f;

                float sum_wp = 0.0f, sum_sc = 0.0f;
                std::vector<Move> moves;
                std::vector<float> act54, sc, wp;

                for (int m = 0; m < w_.mc_num; ++m) {
                    if (std::chrono::steady_clock::now() >= mc_deadline) break;
                    // 无放回抽 3 张底牌（局部 Fisher-Yates）
                    for (int k = 0; k < 3; ++k) {
                        std::uniform_int_distribution<int> dist(k, rem_n - 1);
                        std::swap(rem_pool[k], rem_pool[dist(rng)]);
                    }
                    uint8_t h20[15], pub3[15] = {0}, oth[15];
                    std::memcpy(h20, cnt, 15);
                    for (int k = 0; k < 3; ++k) {
                        h20[rem_pool[k]]++;
                        pub3[rem_pool[k]]++;
                    }
                    for (int r = 0; r < 15; ++r) oth[r] = static_cast<uint8_t>(FULL_D[r] - h20[r]);

                    generate_free_moves(h20, moves, true);
                    // 仅保留与 Python Platt 标定器 100% 同构的核心起手牌型（去掉四带二与复杂带翼，速度翻倍）
                    moves.erase(
                        std::remove_if(moves.begin(), moves.end(), [](const Move& mv) {
                            return mv.type == MT_FOUR_TWO_SINGLES || mv.type == MT_FOUR_TWO_PAIRS ||
                                   mv.type == MT_PLANE_SINGLES || mv.type == MT_PLANE_PAIRS ||
                                   mv.type == MT_SHUTTLE || mv.type == MT_SHUTTLE_SINGLES || mv.type == MT_SHUTTLE_PAIRS;
                        }),
                        moves.end()
                    );
                    int nm = static_cast<int>(moves.size());
                    if (nm == 0) continue;

                    counts_to_54(h20, z_base + 1 * 54);
                    counts_to_54(oth, z_base + 2 * 54);
                    counts_to_54(pub3, z_base + 3 * 54);

                    act54.resize(static_cast<size_t>(nm) * 54);
                    for (int i = 0; i < nm; ++i) counts_to_54(moves[i].c, act54.data() + static_cast<size_t>(i) * 54);
                    // 使用主地主模型 card[0] 快速评估随机底牌（与 Platt 标定器 100% 同构且极速！）
                    w_.card[0].forward_batch(z_base, act54.data(), X_LANDLORD, nm, sc, wp);

                    int bi = 0;
                    for (int i = 1; i < nm; ++i) if (sc[i] > sc[bi]) bi = i;
                    sum_sc += sc[bi];
                    sum_wp += wp[bi];
                    mc_done++;
                }

                if (mc_done >= 4) {
                    float mc_wp = sum_wp / static_cast<float>(mc_done);
                    float mc_sc = sum_sc / static_cast<float>(mc_done);
                    float zc = w_.mc_c0
                             + w_.mc_cbid * logit_scalar(p_bid)
                             + w_.mc_cmcwp * logit_scalar(mc_wp)
                             + w_.mc_cmcsc * logit_scalar(mc_sc);
                    p_cal = sigmoid_scalar(zc);
                    float dp = p_cal - p_bid;
                    for (int b = 1; b <= 3; ++b) elo_q[b] += w_.mc_gamma * dp;
                }
            }
            elo_q[0] += w_.mc_delta0;
        }

        int best_b = legal[0];
        float best_val = elo_q[best_b];
        for (int b : legal) {
            if (elo_q[b] > best_val) {
                best_val = elo_q[b];
                best_b = b;
            }
        }
        // 2 号位为最后叫牌者：若决定抢地主，永远选择最小合法分以隐藏牌力并降低底分风险
        if (seat == 2 && best_b > 0) {
            best_b = max_b + 1;
        }

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        char buf[240];
        std::snprintf(
            buf, sizeof(buf),
            "{\"phase\":\"bid\",\"b\":%d,\"pL\":%.3f,\"pC\":%.3f,\"mc\":%d,\"q\":[%.2f,%.2f,%.2f,%.2f],\"ms\":%lld}",
            best_b, p_bid, p_cal, mc_done, elo_q[0], elo_q[1], elo_q[2], elo_q[3], (long long)ms
        );
        debug_out = buf;
        return best_b;
    }

    // 出牌决策：Layer 1 必胜锁死 -> Layer 2 神经网络全量估值 -> Layer 3 残局信念采样精确 Alpha-Beta 求解
    std::vector<int> decide_play(const PlayState& st, std::string& debug_out) {
        auto t0 = std::chrono::steady_clock::now();
        uint8_t eff_lt = (st.pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : st.last_type;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : st.last_rank;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : st.last_len;

        std::vector<Move> legal;
        generate_legal_moves(st.my_cnt, eff_lt, eff_lr, eff_ll, legal, false);
        if (legal.size() == 1) {
            debug_out = "{\"phase\":\"forced\",\"ms\":0}";
            return st.move_to_card_ids(legal[0]);
        }

        // Layer 1: 必胜锁死求解器 (零假阳性，毫秒级!)
        uint8_t other_cnt[15];
        st.get_other_cnt(other_cnt);
        int max_enemy = 0;
        if (st.my_seat == st.landlord) {
            max_enemy = std::max(st.cards_left[(st.landlord + 1) % 3], st.cards_left[(st.landlord + 2) % 3]);
        } else {
            max_enemy = st.cards_left[st.landlord];
        }
        Move lock_mv;
        int lock_d = (eg_cap_ >= 0) ? lock_solver_.find_lock_move(
            st.my_cnt, st.cards_left[st.my_seat], other_cnt, max_enemy, legal, lock_mv
        ) : 0;
        if (lock_d > 0) {
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            char buf[128];
            std::snprintf(buf, sizeof(buf), "{\"phase\":\"lock%d\",\"ms\":%lld}", lock_d, (long long)ms);
            debug_out = buf;
            return st.move_to_card_ids(lock_mv);
        }

        // Layer 2: WP-ResNet + AlphaDou 炸弹态势自适应门控 (无炸0.12保留亿局ADP精度，有炸地主0.35/农民0.30抑制倍数偏置)
        int ridx = st.role_idx(st.my_seat);
        float z_base[39 * 54];
        st.encode_resnet_base(z_base);
        int N = static_cast<int>(legal.size());
        std::vector<float> act54(static_cast<size_t>(N) * 54);
        for (int i = 0; i < N; ++i) counts_to_54(legal[i].c, act54.data() + static_cast<size_t>(i) * 54);

        bool has_bomb = has_potential_bomb(st.my_cnt, other_cnt);
        float adaptive_alpha = has_bomb ? ((ridx == 0) ? 0.35f : 0.30f) : 0.12f;
        std::vector<float> nn_scores, nn_wps;
        eval_card_ensemble(ridx, z_base, act54.data(), N, nn_scores, nn_wps, adaptive_alpha);

        int best_idx = 0;
        for (int i = 1; i < N; ++i) {
            if (nn_scores[i] > nn_scores[best_idx]) best_idx = i;
        }

        // 辅助函数：预测对手手牌信念概率（BeliefNet 已内含历史过牌特征，避免手工重复加权）
        auto get_belief_probs = [&](float p_nxt[15]) {
            int nxt_seat = (st.my_seat + 1) % 3;
            int prv_seat = (st.my_seat + 2) % 3;
            if (w_.belief.loaded) {
                float bfeat[408];
                st.encode_belief_feat(bfeat);
                w_.belief.forward(bfeat, p_nxt);
            } else {
                float prior = st.cards_left[nxt_seat] / static_cast<float>(std::max(1, st.cards_left[nxt_seat] + st.cards_left[prv_seat]));
                for (int r = 0; r < 15; ++r) p_nxt[r] = prior;
            }
        };

        uint8_t pub_rem_ll[15];
        for (int r = 0; r < 15; ++r) {
            int rem = static_cast<int>(st.pub_cnt[r]) - static_cast<int>(st.played_cnt[st.landlord][r]);
            pub_rem_ll[r] = static_cast<uint8_t>(std::max(0, rem));
        }

        // Layer 3: 残局 v3 信念采样精确 Alpha-Beta 求解器
        int total_left = st.cards_left[0] + st.cards_left[1] + st.cards_left[2];
        int min_other = std::min(st.cards_left[(st.my_seat + 1) % 3], st.cards_left[(st.my_seat + 2) % 3]);
        bool trigger_endgame = (eg_cap_ > 0) && (
                               (total_left <= eg_cap_) ||
                               (st.cards_left[st.my_seat] <= 10 && total_left <= eg_cap_ + 2) ||
                               (min_other <= 2 && total_left <= eg_cap_ + 6));

        if (trigger_endgame && N > 1) {
            // 保持精准黄金候选数 (Top-9 / Top-7 + 关键战术动作)，杜绝多重检验假阳性并确保超高算穿率！
            std::vector<int> order(N);
            for (int i = 0; i < N; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return nn_scores[a] > nn_scores[b]; });

            std::vector<int> cand_indices;
            int top_k = std::min(N, (total_left <= 18) ? 9 : 7);
            for (int i = 0; i < top_k; ++i) cand_indices.push_back(order[i]);

            auto add_if_absent = [&](int idx) {
                if (idx >= 0 && std::find(cand_indices.begin(), cand_indices.end(), idx) == cand_indices.end())
                    cand_indices.push_back(idx);
            };
            if (eff_lt != MT_PASS) add_if_absent(0);
            int max_single_idx = -1, max_single_r = -1;
            int min_single_idx = -1, min_single_r = 99;
            for (int i = 0; i < N; ++i) {
                if (legal[i].type == MT_SINGLE) {
                    if (legal[i].rank > max_single_r) { max_single_r = legal[i].rank; max_single_idx = i; }
                    if (legal[i].rank < min_single_r) { min_single_r = legal[i].rank; min_single_idx = i; }
                }
                if (legal[i].type == MT_ROCKET) add_if_absent(i);
            }
            if (min_other == 1) {
                add_if_absent(max_single_idx);
                add_if_absent(min_single_idx);
            }

            float p_nxt[15];
            int nxt_seat = (st.my_seat + 1) % 3;
            int prv_seat = (st.my_seat + 2) % 3;
            get_belief_probs(p_nxt);

            int K_worlds = (total_left <= 18) ? 44 : ((total_left <= 23) ? 28 : 18);
            int node_lim = (total_left <= 18) ? 160000 : 85000;
            auto hard_deadline = t0 + std::chrono::milliseconds(480);

            std::vector<int> win_cnt(cand_indices.size(), 0);
            std::vector<int> solved_cnt(cand_indices.size(), 0);
            std::mt19937 rng(0x9E3779B9u ^ static_cast<uint32_t>(st.history.size() * 97 + total_left * 31));

            int worlds_done = 0;
            for (int w_idx = 0; w_idx < K_worlds; ++w_idx) {
                if (std::chrono::steady_clock::now() >= hard_deadline) break;
                Hand hands[3];
                std::memcpy(hands[st.my_seat].c, st.my_cnt, 15);
                hands[st.my_seat].total = static_cast<uint8_t>(st.cards_left[st.my_seat]);
                sample_opponent_hands(
                    other_cnt, pub_rem_ll, st.my_seat, st.landlord,
                    st.cards_left[nxt_seat], st.cards_left[prv_seat],
                    p_nxt, rng, hands[nxt_seat], hands[prv_seat]
                );

                // 世代号零清零切换世界，跨所有候选动作共享 16MB 置换表！
                endgame_solver_.begin_world(st.landlord);
                for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                    if (std::chrono::steady_clock::now() >= hard_deadline) break;
                    int res = endgame_solver_.eval_move_in_current_world(
                        hands, st.my_seat,
                        eff_lt, eff_lr, eff_ll, st.last_seat, (eff_lt == MT_PASS ? 0 : st.pass_streak),
                        legal[cand_indices[ci]], node_lim, hard_deadline
                    );
                    if (res != 0) {
                        solved_cnt[ci]++;
                        if (res > 0) win_cnt[ci]++;
                    }
                }
                worlds_done++;

                // SPRT 置信早停：跑完 12 个世界后若第一名以 >0.45 胜率差碾压第二名（或全 0%/全 100%），提前结束省时！
                if (worlds_done == 12) {
                    float top1 = -1.0f, top2 = -1.0f;
                    int solved_all = 0;
                    for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                        if (solved_cnt[ci] >= 10) {
                            solved_all++;
                            float r = static_cast<float>(win_cnt[ci]) / static_cast<float>(solved_cnt[ci]);
                            if (r > top1) { top2 = top1; top1 = r; }
                            else if (r > top2) { top2 = r; }
                        }
                    }
                    if (solved_all == static_cast<int>(cand_indices.size())) {
                        if ((top1 - top2 >= 0.45f) || (top1 <= 0.01f) || (top2 >= 0.99f)) break;
                    }
                }
            }

            // 统计残局求解置信度并与神经网络概率融合（保持高覆盖率与稳健 +0.05 改写边际！）
            int total_solved = 0;
            for (int sc : solved_cnt) total_solved += sc;
            float avg_solved_ratio = (worlds_done > 0 && !cand_indices.empty())
                ? static_cast<float>(total_solved) / static_cast<float>(worlds_done * cand_indices.size())
                : 0.0f;

            if (worlds_done >= 5 && avg_solved_ratio >= 0.58f) {
                int eg_best_ci = 0;
                float eg_best_val = -1e9f;
                int nn_best_ci = 0;
                for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                    if (cand_indices[ci] == best_idx) nn_best_ci = static_cast<int>(ci);
                    int orig_i = cand_indices[ci];
                    float conf = static_cast<float>(solved_cnt[ci]) / static_cast<float>(std::max(1, worlds_done));
                    float exact_wr = (solved_cnt[ci] > 0)
                        ? (static_cast<float>(win_cnt[ci]) / static_cast<float>(solved_cnt[ci]))
                        : nn_wps[orig_i];
                    float w_eg = 0.90f * conf;
                    float combined = w_eg * exact_wr + (1.0f - w_eg) * nn_scores[orig_i];
                    if (combined > eg_best_val) {
                        eg_best_val = combined;
                        eg_best_ci = static_cast<int>(ci);
                    }
                }
                int chosen_ci = eg_best_ci;
                if (eg_best_ci != nn_best_ci && solved_cnt[eg_best_ci] > 0 && solved_cnt[nn_best_ci] > 0) {
                    float ewr_eg = static_cast<float>(win_cnt[eg_best_ci]) / solved_cnt[eg_best_ci];
                    float ewr_nn = static_cast<float>(win_cnt[nn_best_ci]) / solved_cnt[nn_best_ci];
                    if (ewr_eg < ewr_nn + 0.050f) {
                        chosen_ci = nn_best_ci;
                    }
                }
                int chosen_orig = cand_indices[chosen_ci];
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                char buf[220];
                float chosen_ewr = (solved_cnt[chosen_ci] > 0)
                    ? (static_cast<float>(win_cnt[chosen_ci]) / solved_cnt[chosen_ci]) : -1.0f;
                std::snprintf(
                    buf, sizeof(buf),
                    "{\"phase\":\"endgame\",\"tl\":%d,\"w\":%d,\"sr\":%.2f,\"ewr\":%.2f,\"nn\":%.3f,\"chg\":%d,\"ms\":%lld}",
                    total_left, worlds_done, avg_solved_ratio, chosen_ewr, nn_scores[chosen_orig],
                    (chosen_orig != best_idx ? 1 : 0), (long long)ms
                );
                debug_out = buf;
                return st.move_to_card_ids(legal[chosen_orig]);
            }
        }

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        char buf[160];
        std::snprintf(
            buf, sizeof(buf),
            "{\"phase\":\"field\",\"n\":%d,\"wp\":%.3f,\"sc\":%.3f,\"ms\":%lld}",
            N, nn_wps[best_idx], nn_scores[best_idx], (long long)ms
        );
        debug_out = buf;
        return st.move_to_card_ids(legal[best_idx]);
    }
};

// 处理单条 Botzone 出牌 request 里的 history，同步推进两家对手动作
inline void apply_incoming_history(
    PlayState& st,
    const mjson::Value& req,
    bool is_first_play_req
) {
    const auto& hist = req["history"];
    if (!hist.is_arr() || hist.size() < 2) return;
    std::vector<int> h0 = hist[0].as_int_vec(); // 上上家
    std::vector<int> h1 = hist[1].as_int_vec(); // 上家
    int prev2 = (st.my_seat + 1) % 3;
    int prev1 = (st.my_seat + 2) % 3;

    if (is_first_play_req) {
        // 首次进入出牌阶段：仅记录在自己之前已经行动过的玩家（从地主开始）
        // start = (my_seat - landlord + 3) % 3:
        //   0 -> 自己是地主，前面无人出过牌
        //   1 -> 自己是地主下家，只有上家(地主)出过牌 -> 仅记录 h1
        //   2 -> 自己是地主上家，上上家(地主)和上家(地主下家)都出过牌 -> 记录 h0, h1
        int offset = (st.my_seat - st.landlord + 3) % 3;
        if (offset == 2) {
            st.record_play(prev2, h0);
            st.record_play(prev1, h1);
        } else if (offset == 1) {
            st.record_play(prev1, h1);
        }
    } else {
        st.record_play(prev2, h0);
        st.record_play(prev1, h1);
    }
}

inline void print_bid_response(int bid, const std::string& debug, bool keep_running) {
    std::cout << "{\"response\":" << bid << ",\"debug\":\"" << mjson::escape_str(debug) << "\"}\n";
    if (keep_running) std::cout << ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
    std::cout.flush();
}

inline void print_play_response(const std::vector<int>& cards, const std::string& debug, bool keep_running) {
    std::cout << "{\"response\":[";
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << cards[i];
    }
    std::cout << "],\"debug\":\"" << mjson::escape_str(debug) << "\"}\n";
    if (keep_running) std::cout << ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
    std::cout.flush();
}

std::string resolve_weight_path(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--weights") return argv[i + 1];
    }
    // Botzone 在线存储空间位于 ./data/（优先加载 v2 双模型集成权重，自动兼容回退 v1）
    const char* candidates[] = {
        "data/dou_apex_v2.bin",
        "./data/dou_apex_v2.bin",
        "checkpoints/dou_apex_v2.bin",
        "data/dou_apex_v1.bin",
        "./data/dou_apex_v1.bin",
        "checkpoints/dou_apex_v1.bin",
        "dou_apex_v2.bin",
        "dou_apex_v1.bin"
    };
    for (const char* p : candidates) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return p;
    }
    return "data/dou_apex_v1.bin";
}

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    bool use_keep_running = true;
    int eg_cap = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-keep-running") use_keep_running = false;
        if (std::string(argv[i]) == "--eg-cap" && i + 1 < argc) eg_cap = std::atoi(argv[++i]);
    }

    DouApexEngine engine;
    engine.set_eg_cap(eg_cap);
    std::string wpath = resolve_weight_path(argc, argv);
    if (!engine.init(wpath)) {
        std::cerr << "Failed to load weights from: " << wpath << "\n";
        return 1;
    }

    std::string line;
    if (!std::getline(std::cin, line)) return 0;
    if (line.empty()) return 0;

    mjson::Value full = mjson::parse(line);
    const auto& reqs = full["requests"];
    const auto& resps = full["responses"];
    size_t n_req = reqs.size();
    if (n_req == 0) return 0;

    PlayState st;
    // 回放历史回合（兼容非长时运行重启或首回合之后任意重启）
    size_t play_start_idx = 0;
    if (reqs[0].has("bid")) {
        st.bid_history = reqs[0]["bid"].as_int_vec();
        if (n_req == 1) {
            std::string dbg;
            int my_bid = engine.decide_bid(reqs[0]["own"].as_int_vec(), st.bid_history, dbg);
            st.bid_history.push_back(my_bid);
            print_bid_response(my_bid, dbg, use_keep_running);
            if (!use_keep_running) return 0;
            // 进入长时运行循环，等待下一回合 request
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                mjson::Value nxt_req = mjson::parse(line);
                if (!st.play_inited) {
                    st.init_play_phase(
                        nxt_req["pos"].as_int(),
                        nxt_req["landlord"].as_int(),
                        nxt_req["finalbid"].as_int(1),
                        nxt_req["own"].as_int_vec(),
                        nxt_req["publiccard"].as_int_vec()
                    );
                    apply_incoming_history(st, nxt_req, true);
                } else {
                    apply_incoming_history(st, nxt_req, false);
                }
                std::string pdbg;
                std::vector<int> out_cards = engine.decide_play(st, pdbg);
                st.record_play(st.my_seat, out_cards);
                print_play_response(out_cards, pdbg, use_keep_running);
            }
            return 0;
        }
        // 已过叫分阶段，且自己曾参与叫分
        if (resps.size() >= 1) st.bid_history.push_back(resps[0].as_int());
        play_start_idx = 1;
    }

    // 恢复出牌阶段
    const auto& first_play_req = reqs[play_start_idx];
    st.init_play_phase(
        first_play_req["pos"].as_int(),
        first_play_req["landlord"].as_int(),
        first_play_req["finalbid"].as_int(1),
        first_play_req["own"].as_int_vec(),
        first_play_req["publiccard"].as_int_vec()
    );
    apply_incoming_history(st, first_play_req, true);

    for (size_t i = play_start_idx; i + 1 < n_req; ++i) {
        st.record_play(st.my_seat, resps[i].as_int_vec());
        apply_incoming_history(st, reqs[i + 1], false);
    }

    std::string dbg;
    std::vector<int> out_cards = engine.decide_play(st, dbg);
    st.record_play(st.my_seat, out_cards);
    print_play_response(out_cards, dbg, use_keep_running);

    if (!use_keep_running) return 0;

    // 长时运行后续回合循环（仅接收单回合 request JSON）
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        mjson::Value nxt_req = mjson::parse(line);
        apply_incoming_history(st, nxt_req, false);
        std::string pdbg;
        std::vector<int> cards = engine.decide_play(st, pdbg);
        st.record_play(st.my_seat, cards);
        print_play_response(cards, pdbg, use_keep_running);
    }
    return 0;
}
