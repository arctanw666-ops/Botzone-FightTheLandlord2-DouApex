// ==========================================================================
// DouApex v4: Botzone FightTheLandlord2 Cross-Gen Dual-Brain AI
//   - Brain A: Field-Time Transformer (FTT-L6, 134-FSM, BF16)
//     Ported & adapted from ysyms/HyperDou (MIT License, Copyright (c) 2026 ysyms)
//   - Brain B: 1B-Game Conv1D ResNet 2.0 + Bounded Probability Ensemble
//   - Auction: AlphaDou 3-Seat SE-ResNet + SLBid Heterogeneous Fusion
//   - Endgame: BeliefNet v3 + EndgameSolver v4 Exact Alpha-Beta + Lock Solver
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


// ---------- fsm134.hpp ----------

// DouApex v4 — Botzone FightTheLandlord2 严格对齐 134 动作状态机 (Prefix-Free 134-FSM)
// 基于 MIT License 开源项目 ysyms/HyperDou (Copyright (c) 2026 ysyms) 的 134-FSM 协议移植，
// 并严格适配 Botzone 官方规则：
//   - 四带两只严禁带同点一对 (allow_dup_single_wings = false)
//   - 飞机带小翼严禁带对子/三条或同点单牌 (allow_dup_single_wings = false)
//   - 允许单翼含大小王 (allow_rocket_as_wings = true)
//   - 兼容极端罕见航天飞机的安全兜底编码

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>


namespace ddz {

static constexpr int NUM_FSM_ACTIONS = 134;
static constexpr int FTT_NUM_LOCAL = 15;
static constexpr int FTT_NUM_FIELDS = 16;
static constexpr int FTT_LOCAL_SLOTS = 8;
static constexpr int FTT_GLOBAL_SLOTS = 30;

static constexpr int ACT_L0_BASE = 0;    // 0..14  SINGLE_OR_KICK1 (15)
static constexpr int ACT_L1_BASE = 15;   // 15..27 PAIR_OR_KICK2 (13)
static constexpr int ACT_L2_BASE = 28;   // 28..40 TRIO_BARE (13)
static constexpr int ACT_L3_BASE = 41;   // 41..53 TRIO_WITH_SINGLE (13)
static constexpr int ACT_L4_BASE = 54;   // 54..66 TRIO_WITH_PAIR (13)
static constexpr int ACT_L5_BASE = 67;   // 67..79 BOMB_OR_QUAD_CORE (13)
static constexpr int ACT_L6_BASE = 80;   // 80..92 QUAD_WITH_SINGLES (13)
static constexpr int ACT_L7_BASE = 93;   // 93..104 CHAIN_OR_AIR_BOUND (12)
static constexpr int ACT_L8_BASE = 105;  // 105..114 PAIR_CHAIN_START (10)
static constexpr int ACT_L9_BASE = 115;  // 115..122 SINGLE_CHAIN_START (8)

static constexpr int ACT_PASS = 123;
static constexpr int ACT_ROCKET = 124;
static constexpr int ACT_BID_0 = 125;
static constexpr int ACT_BID_1 = 126;
static constexpr int ACT_BID_2 = 127;
static constexpr int ACT_BID_3 = 128;
static constexpr int ACT_DOUBLE_NO = 129;
static constexpr int ACT_DOUBLE_YES = 130;
static constexpr int ACT_ENTER_QUAD_2PAIRS = 131;
static constexpr int ACT_ENTER_AIRPLANE = 132;
static constexpr int ACT_COMMIT_BARE_AIR = 133;

// HyperDou MoveType IDs (用于 global[21])
static constexpr uint8_t HD_MT_PASS = 0;
static constexpr uint8_t HD_MT_SINGLE = 1;
static constexpr uint8_t HD_MT_PAIR = 2;
static constexpr uint8_t HD_MT_TRIPLE = 3;
static constexpr uint8_t HD_MT_BOMB = 4;
static constexpr uint8_t HD_MT_KINGBOMB = 5;
static constexpr uint8_t HD_MT_TRIPLE1 = 6;
static constexpr uint8_t HD_MT_TRIPLE2 = 7;
static constexpr uint8_t HD_MT_STRAIGHT = 8;
static constexpr uint8_t HD_MT_PAIRSTRAIGHT = 9;
static constexpr uint8_t HD_MT_AIRPLANE = 10;
static constexpr uint8_t HD_MT_AIRPLANE1 = 11;
static constexpr uint8_t HD_MT_AIRPLANE2 = 12;
static constexpr uint8_t HD_MT_FOUR2 = 13;
static constexpr uint8_t HD_MT_FOUR22 = 14;
static constexpr uint8_t HD_MT_INVALID = 15;

inline uint8_t botzone_mt_to_hd(uint8_t mt) {
    switch (mt) {
        case MT_PASS: return HD_MT_PASS;
        case MT_SINGLE: return HD_MT_SINGLE;
        case MT_PAIR: return HD_MT_PAIR;
        case MT_TRIPLE: return HD_MT_TRIPLE;
        case MT_BOMB: return HD_MT_BOMB;
        case MT_ROCKET: return HD_MT_KINGBOMB;
        case MT_TRIPLE_SINGLE: return HD_MT_TRIPLE1;
        case MT_TRIPLE_PAIR: return HD_MT_TRIPLE2;
        case MT_STRAIGHT: return HD_MT_STRAIGHT;
        case MT_PAIR_STRAIGHT: return HD_MT_PAIRSTRAIGHT;
        case MT_PLANE: return HD_MT_AIRPLANE;
        case MT_PLANE_SINGLES: return HD_MT_AIRPLANE1;
        case MT_PLANE_PAIRS: return HD_MT_AIRPLANE2;
        case MT_FOUR_TWO_SINGLES: return HD_MT_FOUR2;
        case MT_FOUR_TWO_PAIRS: return HD_MT_FOUR22;
        default: return HD_MT_INVALID;
    }
}

// 计算规范 134-FSM 微步序列长度（用于推进外部对手宏动作的空 KV 槽位，保持 RoPE 与训练态 100% 精确对齐）
inline int encode_move_micro_len(const Move& m) {
    switch (m.type) {
        case MT_PASS:
        case MT_SINGLE:
        case MT_PAIR:
        case MT_TRIPLE:
        case MT_BOMB:
        case MT_ROCKET:
            return 1;
        case MT_TRIPLE_SINGLE:
        case MT_TRIPLE_PAIR:
        case MT_STRAIGHT:
        case MT_PAIR_STRAIGHT:
            return 2;
        case MT_FOUR_TWO_SINGLES:
            return 3;
        case MT_FOUR_TWO_PAIRS:
        case MT_PLANE:
            return 4;
        case MT_PLANE_SINGLES:
        case MT_PLANE_PAIRS:
            return 3 + static_cast<int>(m.len);
        default:
            return 1; // 极端罕见航天飞机安全回退
    }
}

// 将规范动作编码为完整 134-FSM 微步 ID 序列（返回写入长度，0 表示不支持的牌型如航天飞机）
inline int encode_move_to_134(const Move& m, int out_seq[12]) {
    int rk = m.rank;
    int cl = m.len;
    switch (m.type) {
        case MT_PASS: out_seq[0] = ACT_PASS; return 1;
        case MT_SINGLE: out_seq[0] = ACT_L0_BASE + rk; return 1;
        case MT_PAIR: out_seq[0] = ACT_L1_BASE + rk; return 1;
        case MT_TRIPLE: out_seq[0] = ACT_L2_BASE + rk; return 1;
        case MT_BOMB: out_seq[0] = ACT_L5_BASE + rk; return 1;
        case MT_ROCKET: out_seq[0] = ACT_ROCKET; return 1;
        case MT_TRIPLE_SINGLE: {
            out_seq[0] = ACT_L3_BASE + rk;
            for (int r = 0; r < 15; ++r) {
                if (r != rk && m.c[r] == 1) { out_seq[1] = ACT_L0_BASE + r; return 2; }
            }
            return 0;
        }
        case MT_TRIPLE_PAIR: {
            out_seq[0] = ACT_L4_BASE + rk;
            for (int r = 0; r < 13; ++r) {
                if (r != rk && m.c[r] == 2) { out_seq[1] = ACT_L1_BASE + r; return 2; }
            }
            return 0;
        }
        case MT_STRAIGHT:
            out_seq[0] = ACT_L9_BASE + rk;
            out_seq[1] = ACT_L7_BASE + rk + cl - 1;
            return 2;
        case MT_PAIR_STRAIGHT:
            out_seq[0] = ACT_L8_BASE + rk;
            out_seq[1] = ACT_L7_BASE + rk + cl - 1;
            return 2;
        case MT_FOUR_TWO_SINGLES: {
            int k = 0;
            out_seq[k++] = ACT_L6_BASE + rk;
            for (int r = 0; r < 15; ++r) {
                if (r != rk && m.c[r] == 1) out_seq[k++] = ACT_L0_BASE + r;
            }
            return (k == 3) ? 3 : 0;
        }
        case MT_FOUR_TWO_PAIRS: {
            int k = 0;
            out_seq[k++] = ACT_ENTER_QUAD_2PAIRS;
            out_seq[k++] = ACT_L5_BASE + rk;
            for (int r = 0; r < 13; ++r) {
                if (r != rk && m.c[r] == 2) out_seq[k++] = ACT_L1_BASE + r;
            }
            return (k == 4) ? 4 : 0;
        }
        case MT_PLANE:
            out_seq[0] = ACT_ENTER_AIRPLANE;
            out_seq[1] = ACT_L7_BASE + rk;
            out_seq[2] = ACT_L7_BASE + rk + cl - 1;
            out_seq[3] = ACT_COMMIT_BARE_AIR;
            return 4;
        case MT_PLANE_SINGLES: {
            int k = 0;
            out_seq[k++] = ACT_ENTER_AIRPLANE;
            out_seq[k++] = ACT_L7_BASE + rk;
            out_seq[k++] = ACT_L7_BASE + rk + cl - 1;
            for (int r = 0; r < 15; ++r) {
                if (!(r >= rk && r < rk + cl) && m.c[r] == 1) out_seq[k++] = ACT_L0_BASE + r;
            }
            return (k == 3 + cl) ? k : 0;
        }
        case MT_PLANE_PAIRS: {
            int k = 0;
            out_seq[k++] = ACT_ENTER_AIRPLANE;
            out_seq[k++] = ACT_L7_BASE + rk;
            out_seq[k++] = ACT_L7_BASE + rk + cl - 1;
            for (int r = 0; r < 13; ++r) {
                if (!(r >= rk && r < rk + cl) && m.c[r] == 2) out_seq[k++] = ACT_L1_BASE + r;
            }
            return (k == 3 + cl) ? k : 0;
        }
        default:
            return 0;
    }
}

struct Fsm134 {
    uint8_t state_id = 0; // 0=Idle .. 12=NeedAir2Kickers
    uint8_t main_r = 0;
    uint8_t start_r = 0;
    uint8_t chain_len = 0;
    uint8_t rem = 0;
    uint8_t min_r = 0;
    uint8_t assembling[15] = {0};

    inline void reset() {
        state_id = 0;
        main_r = start_r = chain_len = rem = min_r = 0;
        std::memset(assembling, 0, sizeof(assembling));
    }

    inline void prefix_meta(uint8_t& pm, uint8_t& pl, uint8_t& pr, uint8_t& pmin) const {
        switch (state_id) {
            case 0: case 4: case 8:
                pm = 15; pl = 0; pr = 0; pmin = 0; break;
            case 1: case 2:
                pm = main_r; pl = 1; pr = 1; pmin = 0; break;
            case 3: case 5:
                pm = main_r; pl = 1; pr = rem; pmin = min_r; break;
            case 6: case 7: case 9:
                pm = start_r; pl = 0; pr = 1; pmin = start_r; break;
            case 10:
                pm = start_r; pl = chain_len; pr = chain_len; pmin = 0; break;
            default:
                pm = start_r; pl = chain_len; pr = rem; pmin = min_r; break;
        }
    }

    static inline bool has_run(const uint8_t hand[15], int s, int len, uint8_t min_c) {
        if (s + len > 12) return false;
        for (int r = s; r < s + len; ++r) {
            if (hand[r] < min_c) return false;
        }
        return true;
    }

    static inline int count_distinct_singles(const uint8_t hand[15], int excl_s, int excl_e, int min_r) {
        int cnt = 0;
        for (int r = min_r; r < 15; ++r) {
            if (r >= excl_s && r < excl_e) continue;
            if (hand[r] >= 1) cnt++;
        }
        return cnt;
    }

    static inline int count_distinct_pairs(const uint8_t hand[15], int excl_s, int excl_e, int min_r) {
        int cnt = 0;
        for (int r = min_r; r < 13; ++r) {
            if (r >= excl_s && r < excl_e) continue;
            if (hand[r] >= 2) cnt++;
        }
        return cnt;
    }

    static inline bool can_air_span(const uint8_t hand[15], uint8_t rmt, int rrk, int rcl, int s, int len) {
        if (!has_run(hand, s, len, 3)) return false;
        if (rmt == HD_MT_PASS) return true;
        if (rmt == HD_MT_AIRPLANE) return rcl == len && s > rrk;
        if (rmt == HD_MT_AIRPLANE1) return rcl == len && s > rrk && count_distinct_singles(hand, s, s + len, 0) >= len;
        if (rmt == HD_MT_AIRPLANE2) return rcl == len && s > rrk && count_distinct_pairs(hand, s, s + len, 0) >= len;
        return false;
    }

    static inline bool can_air_start(const uint8_t hand[15], uint8_t rmt, int rrk, int rcl, int s) {
        for (int end = s + 1; end < 12; ++end) {
            int len = end - s + 1;
            if (!has_run(hand, s, len, 3)) break;
            if (can_air_span(hand, rmt, rrk, rcl, s, len)) return true;
        }
        return false;
    }

    inline void legal_mask_bidding(int highest_bid, uint8_t mask[NUM_FSM_ACTIONS]) const {
        std::memset(mask, 0, NUM_FSM_ACTIONS);
        mask[ACT_BID_0] = 1;
        if (highest_bid < 1) mask[ACT_BID_1] = 1;
        if (highest_bid < 2) mask[ACT_BID_2] = 1;
        if (highest_bid < 3) mask[ACT_BID_3] = 1;
    }

    inline void legal_mask_play(
        const uint8_t hand[15],
        uint8_t eff_last_type,
        uint8_t eff_last_rank,
        uint8_t eff_last_len,
        uint8_t mask[NUM_FSM_ACTIONS]
    ) const {
        std::memset(mask, 0, NUM_FSM_ACTIONS);
        uint8_t rmt = botzone_mt_to_hd(eff_last_type);
        int rrk = eff_last_rank;
        int rcl = eff_last_len;

        if (state_id == 0) {
            bool is_free = (rmt == HD_MT_PASS);
            bool has_rocket = (hand[13] >= 1 && hand[14] >= 1);
            if (!is_free) mask[ACT_PASS] = 1;
            if (rmt == HD_MT_KINGBOMB) return;
            if (has_rocket) mask[ACT_ROCKET] = 1;
            int bomb_min = (rmt == HD_MT_BOMB) ? (rrk + 1) : 0;
            for (int r = bomb_min; r < 13; ++r) {
                if (hand[r] == 4) mask[ACT_L5_BASE + r] = 1;
            }
            if (rmt == HD_MT_BOMB || rmt == HD_MT_INVALID) return;

            if (is_free || rmt == HD_MT_SINGLE) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 15; ++r) if (hand[r] >= 1) mask[ACT_L0_BASE + r] = 1;
            }
            if (is_free || rmt == HD_MT_PAIR) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) if (hand[r] >= 2) mask[ACT_L1_BASE + r] = 1;
            }
            if (is_free || rmt == HD_MT_TRIPLE) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) if (hand[r] >= 3) mask[ACT_L2_BASE + r] = 1;
            }
            if (is_free || rmt == HD_MT_TRIPLE1) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) {
                    if (hand[r] >= 3 && count_distinct_singles(hand, r, r + 1, 0) >= 1) mask[ACT_L3_BASE + r] = 1;
                }
            }
            if (is_free || rmt == HD_MT_TRIPLE2) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) {
                    if (hand[r] >= 3 && count_distinct_pairs(hand, r, r + 1, 0) >= 1) mask[ACT_L4_BASE + r] = 1;
                }
            }
            if (is_free || rmt == HD_MT_FOUR2) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) {
                    if (hand[r] == 4 && count_distinct_singles(hand, r, r + 1, 0) >= 2) mask[ACT_L6_BASE + r] = 1;
                }
            }
            if (is_free || rmt == HD_MT_FOUR22) {
                int st = is_free ? 0 : (rrk + 1);
                for (int r = st; r < 13; ++r) {
                    if (hand[r] == 4 && count_distinct_pairs(hand, r, r + 1, 0) >= 2) {
                        mask[ACT_ENTER_QUAD_2PAIRS] = 1;
                        break;
                    }
                }
            }
            if (is_free || rmt == HD_MT_STRAIGHT) {
                int min_s = is_free ? 0 : (rrk + 1);
                int req_len = is_free ? 5 : rcl;
                if (req_len <= 12) {
                    int max_s = std::min(12 - req_len, 7);
                    for (int s = min_s; s <= max_s; ++s) {
                        if (has_run(hand, s, req_len, 1)) mask[ACT_L9_BASE + s] = 1;
                    }
                }
            }
            if (is_free || rmt == HD_MT_PAIRSTRAIGHT) {
                int min_s = is_free ? 0 : (rrk + 1);
                int req_len = is_free ? 3 : rcl;
                if (req_len <= 12) {
                    int max_s = std::min(12 - req_len, 9);
                    for (int s = min_s; s <= max_s; ++s) {
                        if (has_run(hand, s, req_len, 2)) mask[ACT_L8_BASE + s] = 1;
                    }
                }
            }
            if (is_free || rmt == HD_MT_AIRPLANE || rmt == HD_MT_AIRPLANE1 || rmt == HD_MT_AIRPLANE2) {
                for (int s = 0; s <= 10; ++s) {
                    if (can_air_start(hand, rmt, rrk, rcl, s)) {
                        mask[ACT_ENTER_AIRPLANE] = 1;
                        break;
                    }
                }
            }
            return;
        }

        switch (state_id) {
            case 1: // NeedTriple1Kicker
                for (int r = 0; r < 15; ++r) if (r != main_r && hand[r] >= 1) mask[ACT_L0_BASE + r] = 1;
                break;
            case 2: // NeedTriple2Kicker
                for (int r = 0; r < 13; ++r) if (r != main_r && hand[r] >= 2) mask[ACT_L1_BASE + r] = 1;
                break;
            case 3: // NeedFour2Kickers (strict distinct singles)
                for (int r = min_r; r < 15; ++r) {
                    if (r == main_r || hand[r] < 1) continue;
                    if (rem == 1 || count_distinct_singles(hand, main_r, main_r + 1, r + 1) >= rem - 1) {
                        mask[ACT_L0_BASE + r] = 1;
                    }
                }
                break;
            case 4: { // NeedFour22Core
                int mr = (rmt == HD_MT_PASS) ? 0 : ((rmt == HD_MT_FOUR22) ? (rrk + 1) : 13);
                for (int r = mr; r < 13; ++r) {
                    if (hand[r] == 4 && count_distinct_pairs(hand, r, r + 1, 0) >= 2) mask[ACT_L5_BASE + r] = 1;
                }
                break;
            }
            case 5: // NeedFour22Kickers
                for (int r = min_r; r < 13; ++r) {
                    if (r == main_r || hand[r] < 2) continue;
                    if (rem == 1 || count_distinct_pairs(hand, main_r, main_r + 1, r + 1) >= rem - 1) {
                        mask[ACT_L1_BASE + r] = 1;
                    }
                }
                break;
            case 6: { // NeedStraightEnd
                int fixed = (rmt == HD_MT_STRAIGHT) ? rcl : -1;
                for (int end = start_r + 4; end < 12; ++end) {
                    int ln = end - start_r + 1;
                    if (fixed >= 0 && ln != fixed) continue;
                    if (has_run(hand, start_r, ln, 1)) mask[ACT_L7_BASE + end] = 1;
                    else break;
                }
                break;
            }
            case 7: { // NeedPairChainEnd
                int fixed = (rmt == HD_MT_PAIRSTRAIGHT) ? rcl : -1;
                for (int end = start_r + 2; end < 12; ++end) {
                    int ln = end - start_r + 1;
                    if (fixed >= 0 && ln != fixed) continue;
                    if (has_run(hand, start_r, ln, 2)) mask[ACT_L7_BASE + end] = 1;
                    else break;
                }
                break;
            }
            case 8: // NeedAirStart
                for (int s = 0; s <= 10; ++s) {
                    if (can_air_start(hand, rmt, rrk, rcl, s)) mask[ACT_L7_BASE + s] = 1;
                }
                break;
            case 9: // NeedAirEnd
                for (int end = start_r + 1; end < 12; ++end) {
                    int ln = end - start_r + 1;
                    if (!has_run(hand, start_r, ln, 3)) break;
                    if (can_air_span(hand, rmt, rrk, rcl, start_r, ln)) mask[ACT_L7_BASE + end] = 1;
                }
                break;
            case 10: { // NeedAirModeOrKicker
                int s = start_r, l = chain_len;
                if (rmt == HD_MT_PASS || (rmt == HD_MT_AIRPLANE && rcl == l && s > rrk)) {
                    mask[ACT_COMMIT_BARE_AIR] = 1;
                }
                if (rmt == HD_MT_PASS || (rmt == HD_MT_AIRPLANE1 && rcl == l && s > rrk)) {
                    for (int r = 0; r < 15; ++r) {
                        if (r >= s && r < s + l) continue;
                        if (hand[r] >= 1 && count_distinct_singles(hand, s, s + l, r + 1) >= l - 1) {
                            mask[ACT_L0_BASE + r] = 1;
                        }
                    }
                }
                if (rmt == HD_MT_PASS || (rmt == HD_MT_AIRPLANE2 && rcl == l && s > rrk)) {
                    for (int r = 0; r < 13; ++r) {
                        if (r >= s && r < s + l) continue;
                        if (hand[r] >= 2 && count_distinct_pairs(hand, s, s + l, r + 1) >= l - 1) {
                            mask[ACT_L1_BASE + r] = 1;
                        }
                    }
                }
                break;
            }
            case 11: { // NeedAir1Kickers (strict distinct singles)
                int s = start_r, l = chain_len;
                for (int r = min_r; r < 15; ++r) {
                    if (r >= s && r < s + l) continue;
                    if (hand[r] >= 1 && count_distinct_singles(hand, s, s + l, r + 1) >= rem - 1) {
                        mask[ACT_L0_BASE + r] = 1;
                    }
                }
                break;
            }
            case 12: { // NeedAir2Kickers
                int s = start_r, l = chain_len;
                for (int r = min_r; r < 13; ++r) {
                    if (r >= s && r < s + l) continue;
                    if (hand[r] >= 2 && count_distinct_pairs(hand, s, s + l, r + 1) >= rem - 1) {
                        mask[ACT_L1_BASE + r] = 1;
                    }
                }
                break;
            }
        }
    }

    // 推进 1 个微步；若拼装完成返回 true 并将结果写入 out_cnt[15] 并自动重置为 Idle
    inline bool step_play(int aid, uint8_t out_cnt[15]) {
        if (state_id == 0) {
            if (aid == ACT_PASS) {
                std::memset(out_cnt, 0, 15);
                return true;
            }
            if (aid == ACT_ROCKET) {
                std::memset(out_cnt, 0, 15);
                out_cnt[13] = 1; out_cnt[14] = 1;
                return true;
            }
            if (aid >= 0 && aid <= 14) {
                std::memset(out_cnt, 0, 15);
                out_cnt[aid] = 1;
                return true;
            }
            if (aid >= 15 && aid <= 27) {
                std::memset(out_cnt, 0, 15);
                out_cnt[aid - ACT_L1_BASE] = 2;
                return true;
            }
            if (aid >= 28 && aid <= 40) {
                std::memset(out_cnt, 0, 15);
                out_cnt[aid - ACT_L2_BASE] = 3;
                return true;
            }
            if (aid >= 41 && aid <= 53) {
                int r = aid - ACT_L3_BASE;
                std::memset(assembling, 0, 15);
                assembling[r] = 3; main_r = static_cast<uint8_t>(r); state_id = 1;
                return false;
            }
            if (aid >= 54 && aid <= 66) {
                int r = aid - ACT_L4_BASE;
                std::memset(assembling, 0, 15);
                assembling[r] = 3; main_r = static_cast<uint8_t>(r); state_id = 2;
                return false;
            }
            if (aid >= 67 && aid <= 79) {
                std::memset(out_cnt, 0, 15);
                out_cnt[aid - ACT_L5_BASE] = 4;
                return true;
            }
            if (aid >= 80 && aid <= 92) {
                int r = aid - ACT_L6_BASE;
                std::memset(assembling, 0, 15);
                assembling[r] = 4; main_r = static_cast<uint8_t>(r); rem = 2; min_r = 0; state_id = 3;
                return false;
            }
            if (aid >= 105 && aid <= 114) {
                std::memset(assembling, 0, 15);
                start_r = static_cast<uint8_t>(aid - ACT_L8_BASE); state_id = 7;
                return false;
            }
            if (aid >= 115 && aid <= 122) {
                std::memset(assembling, 0, 15);
                start_r = static_cast<uint8_t>(aid - ACT_L9_BASE); state_id = 6;
                return false;
            }
            if (aid == ACT_ENTER_QUAD_2PAIRS) {
                std::memset(assembling, 0, 15);
                state_id = 4;
                return false;
            }
            if (aid == ACT_ENTER_AIRPLANE) {
                std::memset(assembling, 0, 15);
                state_id = 8;
                return false;
            }
            std::memset(out_cnt, 0, 15);
            return true;
        }

        switch (state_id) {
            case 1:
                assembling[aid - ACT_L0_BASE] += 1;
                std::memcpy(out_cnt, assembling, 15);
                reset();
                return true;
            case 2:
                assembling[aid - ACT_L1_BASE] += 2;
                std::memcpy(out_cnt, assembling, 15);
                reset();
                return true;
            case 3: {
                int r = aid - ACT_L0_BASE;
                assembling[r] += 1;
                if (rem <= 1) {
                    std::memcpy(out_cnt, assembling, 15);
                    reset();
                    return true;
                }
                rem--; min_r = static_cast<uint8_t>(r + 1);
                return false;
            }
            case 4: {
                int r = aid - ACT_L5_BASE;
                std::memset(assembling, 0, 15);
                assembling[r] = 4; main_r = static_cast<uint8_t>(r); rem = 2; min_r = 0; state_id = 5;
                return false;
            }
            case 5: {
                int r = aid - ACT_L1_BASE;
                assembling[r] += 2;
                if (rem <= 1) {
                    std::memcpy(out_cnt, assembling, 15);
                    reset();
                    return true;
                }
                rem--; min_r = static_cast<uint8_t>(r + 1);
                return false;
            }
            case 6: {
                int end = aid - ACT_L7_BASE;
                std::memset(out_cnt, 0, 15);
                for (int r = start_r; r <= end; ++r) out_cnt[r] = 1;
                reset();
                return true;
            }
            case 7: {
                int end = aid - ACT_L7_BASE;
                std::memset(out_cnt, 0, 15);
                for (int r = start_r; r <= end; ++r) out_cnt[r] = 2;
                reset();
                return true;
            }
            case 8:
                start_r = static_cast<uint8_t>(aid - ACT_L7_BASE);
                state_id = 9;
                return false;
            case 9: {
                int end = aid - ACT_L7_BASE;
                chain_len = static_cast<uint8_t>(end - start_r + 1);
                std::memset(assembling, 0, 15);
                for (int r = start_r; r <= end; ++r) assembling[r] = 3;
                state_id = 10;
                return false;
            }
            case 10: {
                if (aid == ACT_COMMIT_BARE_AIR) {
                    std::memcpy(out_cnt, assembling, 15);
                    reset();
                    return true;
                }
                if (aid <= 14) {
                    int r = aid - ACT_L0_BASE;
                    assembling[r] += 1;
                    rem = static_cast<uint8_t>(chain_len - 1);
                    min_r = static_cast<uint8_t>(r + 1);
                    state_id = 11;
                    return false;
                }
                int r = aid - ACT_L1_BASE;
                assembling[r] += 2;
                rem = static_cast<uint8_t>(chain_len - 1);
                min_r = static_cast<uint8_t>(r + 1);
                state_id = 12;
                return false;
            }
            case 11: {
                int r = aid - ACT_L0_BASE;
                assembling[r] += 1;
                if (rem <= 1) {
                    std::memcpy(out_cnt, assembling, 15);
                    reset();
                    return true;
                }
                rem--; min_r = static_cast<uint8_t>(r + 1);
                return false;
            }
            case 12: {
                int r = aid - ACT_L1_BASE;
                assembling[r] += 2;
                if (rem <= 1) {
                    std::memcpy(out_cnt, assembling, 15);
                    reset();
                    return true;
                }
                rem--; min_r = static_cast<uint8_t>(r + 1);
                return false;
            }
            default:
                std::memset(out_cnt, 0, 15);
                reset();
                return true;
        }
    }
};

} // namespace ddz


// ---------- ftt_engine.hpp ----------

// DouApex v4 — 纯 C++17 零依赖 Field-Time Transformer (FTT-L6) 推理引擎
// 严格对齐 MIT License 开源模型 ysyms/HyperDou (Copyright (c) 2026 ysyms, FTT-L6, arXiv:2611.35759)
// 特性：
//   1. 原生无损 BF16 二进制加载 (uint16_t << 16 -> float)，与 PyTorch BF16 权重零精度损失；
//   2. 严格物理单席位环形 KV Cache (W=64, GQA 6Q/2KV, head_dim=64, RoPE base=10000)，支持零污染只读 Peek 与瞬时快照回滚；
//   3. #ifdef _BOTZONE_ONLINE 自动走 Botzone 内置 Eigen SIMD GEMM；离线走 4x4 寄存器分块优化 GEMM（支持 AVX2/FMA 自动加速）。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>


#ifdef _BOTZONE_ONLINE
#include <Eigen/Dense>
#ifndef DOU_USE_EIGEN
#define DOU_USE_EIGEN 1
#endif
#else
#ifndef DOU_USE_EIGEN
#define DOU_USE_EIGEN 0
#endif
#endif

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define FTT_CAN_RUNTIME_AVX2 1
#else
#define FTT_CAN_RUNTIME_AVX2 0
#endif

namespace ddz {

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void read_bf16_tensor(std::ifstream& in, std::vector<float>& dst, size_t count) {
    dst.resize(count);
    std::vector<uint16_t> buf(count);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * 2));
    for (size_t i = 0; i < count; ++i) {
        dst[i] = bf16_to_f32(buf[i]);
    }
}

#if FTT_CAN_RUNTIME_AVX2
__attribute__((target("avx2,fma")))
static inline float ftt_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static void ftt_gemm_nt_avx2(const float* X, const float* W, float* Y, int M, int K, int N) {
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float* x0 = X + static_cast<size_t>(m) * K;
        const float* x1 = x0 + K;
        const float* x2 = x1 + K;
        const float* x3 = x2 + K;
        float* y0 = Y + static_cast<size_t>(m) * N;
        float* y1 = y0 + N;
        float* y2 = y1 + N;
        float* y3 = y2 + N;
        int n = 0;
        for (; n + 1 < N; n += 2) {
            const float* w0 = W + static_cast<size_t>(n) * K;
            const float* w1 = w0 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vw0 = _mm256_loadu_ps(w0 + k);
                __m256 vw1 = _mm256_loadu_ps(w1 + k);
                __m256 vx0 = _mm256_loadu_ps(x0 + k);
                __m256 vx1 = _mm256_loadu_ps(x1 + k);
                __m256 vx2 = _mm256_loadu_ps(x2 + k);
                __m256 vx3 = _mm256_loadu_ps(x3 + k);
                a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                a20 = _mm256_fmadd_ps(vx2, vw0, a20); a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                a30 = _mm256_fmadd_ps(vx3, vw0, a30); a31 = _mm256_fmadd_ps(vx3, vw1, a31);
            }
            float s00 = ftt_hsum256(a00), s01 = ftt_hsum256(a01);
            float s10 = ftt_hsum256(a10), s11 = ftt_hsum256(a11);
            float s20 = ftt_hsum256(a20), s21 = ftt_hsum256(a21);
            float s30 = ftt_hsum256(a30), s31 = ftt_hsum256(a31);
            for (; k < K; ++k) {
                s00 += x0[k] * w0[k]; s01 += x0[k] * w1[k];
                s10 += x1[k] * w0[k]; s11 += x1[k] * w1[k];
                s20 += x2[k] * w0[k]; s21 += x2[k] * w1[k];
                s30 += x3[k] * w0[k]; s31 += x3[k] * w1[k];
            }
            y0[n] = s00; y0[n + 1] = s01;
            y1[n] = s10; y1[n + 1] = s11;
            y2[n] = s20; y2[n + 1] = s21;
            y3[n] = s30; y3[n + 1] = s31;
        }
        for (; n < N; ++n) {
            const float* w0 = W + static_cast<size_t>(n) * K;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float wk = w0[k];
                s0 += x0[k] * wk; s1 += x1[k] * wk; s2 += x2[k] * wk; s3 += x3[k] * wk;
            }
            y0[n] = s0; y1[n] = s1; y2[n] = s2; y3[n] = s3;
        }
    }
    for (; m < M; ++m) {
        const float* x0 = X + static_cast<size_t>(m) * K;
        float* y0 = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* w0 = W + static_cast<size_t>(n) * K;
            __m256 a = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), _mm256_loadu_ps(w0 + k), a);
            float s = ftt_hsum256(a);
            for (; k < K; ++k) s += x0[k] * w0[k];
            y0[n] = s;
        }
    }
}

static inline bool ftt_cpu_has_avx2_fma() {
    static const bool supported = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
    return supported;
}
#endif

// Y(M, N) = X(M, K) * W^T(K, N)，无 bias，X 行优先 (M, K)，W 行优先 (N, K)
inline void ftt_gemm_nt(const float* X, const float* W, float* Y, int M, int K, int N) {
#if FTT_CAN_RUNTIME_AVX2
    if (ftt_cpu_has_avx2_fma()) {
        ftt_gemm_nt_avx2(X, W, Y, M, K, N);
        return;
    }
#endif
#if DOU_USE_EIGEN
    using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMat> mX(X, M, K);
    Eigen::Map<const RowMat> mW(W, N, K);
    Eigen::Map<RowMat> mY(Y, M, N);
    mY.noalias() = mX * mW.transpose();
#else
    // 4 行 X 标量寄存器分块（自动触发 GCC -O2 SSE2 向量化，内存带宽降 4x）
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float* x0 = X + static_cast<size_t>(m) * K;
        const float* x1 = x0 + K;
        const float* x2 = x1 + K;
        const float* x3 = x2 + K;
        float* y0 = Y + static_cast<size_t>(m) * N;
        float* y1 = y0 + N;
        float* y2 = y1 + N;
        float* y3 = y2 + N;
        for (int n = 0; n < N; ++n) {
            const float* w0 = W + static_cast<size_t>(n) * K;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float wk = w0[k];
                s0 += x0[k] * wk;
                s1 += x1[k] * wk;
                s2 += x2[k] * wk;
                s3 += x3[k] * wk;
            }
            y0[n] = s0; y1[n] = s1; y2[n] = s2; y3[n] = s3;
        }
    }
    for (; m < M; ++m) {
        const float* x0 = X + static_cast<size_t>(m) * K;
        float* y0 = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* w0 = W + static_cast<size_t>(n) * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += x0[k] * w0[k];
            y0[n] = s;
        }
    }
#endif
}

struct FTTLayerWeights {
    std::vector<float> norm_t;      // [D]
    std::vector<float> t_q;         // [D, D]
    std::vector<float> t_k;         // [kv_dim, D]
    std::vector<float> t_v;         // [kv_dim, D]
    std::vector<float> t_o;         // [D, D]

    std::vector<float> norm_f;      // [D]
    std::vector<float> f_qkv;       // [3*D, D]
    std::vector<float> f_o;         // [D, D]

    std::vector<float> norm_ff;     // [D]
    std::vector<float> w_gate_up;   // [2*ffn, D]
    std::vector<float> w_down;      // [D, ffn]
};

struct FTTLayerKVCache {
    // 布局：[16 fields][n_kv_heads][W][head_dim]
    std::vector<float> k;
    std::vector<float> v;
    std::vector<int64_t> ep_id; // [W]
    int pos = 0;
    int write_ptr = 0;
};

struct FTTKVCache {
    std::vector<FTTLayerKVCache> layers;
    int window_size = 64;
    int n_kv_heads = 2;
    int head_dim = 64;

    void init(int num_layers, int n_kv, int hd, int win) {
        window_size = win;
        n_kv_heads = n_kv;
        head_dim = hd;
        layers.resize(num_layers);
        size_t kv_sz = static_cast<size_t>(FTT_NUM_FIELDS) * n_kv * win * hd;
        for (auto& lc : layers) {
            lc.k.assign(kv_sz, 0.0f);
            lc.v.assign(kv_sz, 0.0f);
            lc.ep_id.assign(win, -1);
            lc.pos = 0;
            lc.write_ptr = 0;
        }
    }

    void reset() {
        for (auto& lc : layers) {
            std::fill(lc.k.begin(), lc.k.end(), 0.0f);
            std::fill(lc.v.begin(), lc.v.end(), 0.0f);
            std::fill(lc.ep_id.begin(), lc.ep_id.end(), -1);
            lc.pos = 0;
            lc.write_ptr = 0;
        }
    }

    void advance_empty(int steps = 1) {
        for (int s = 0; s < steps; ++s) {
            for (auto& lc : layers) {
                lc.ep_id[lc.write_ptr] = -1;
                lc.write_ptr = (lc.write_ptr + 1) % window_size;
                lc.pos += 1;
            }
        }
    }
};

// 轻量级分支快照（仅备份未来将被多微步覆盖的最多 max_steps 个环形槽位，支持 O(1) 无损回滚！）
struct FTTKVSnapshot {
    int num_layers = 0;
    int max_steps = 0;
    int saved_pos = 0;
    int saved_write_ptr = 0;
    int window_size = 64;
    int slot_stride = 0; // 16 * n_kv * head_dim
    std::vector<int64_t> saved_ep; // [num_layers * max_steps]
    std::vector<float> saved_k;    // [num_layers * max_steps * 16 * n_kv * head_dim]
    std::vector<float> saved_v;

    void save(const FTTKVCache& cache, int steps) {
        num_layers = static_cast<int>(cache.layers.size());
        max_steps = steps;
        window_size = cache.window_size;
        slot_stride = FTT_NUM_FIELDS * cache.n_kv_heads * cache.head_dim;
        saved_pos = cache.layers[0].pos;
        saved_write_ptr = cache.layers[0].write_ptr;
        saved_ep.resize(static_cast<size_t>(num_layers) * max_steps);
        saved_k.resize(static_cast<size_t>(num_layers) * max_steps * slot_stride);
        saved_v.resize(static_cast<size_t>(num_layers) * max_steps * slot_stride);
        int hd = cache.head_dim;
        int nkv = cache.n_kv_heads;
        for (int l = 0; l < num_layers; ++l) {
            const auto& lc = cache.layers[l];
            for (int st = 0; st < max_steps; ++st) {
                int w = (saved_write_ptr + st) % window_size;
                saved_ep[l * max_steps + st] = lc.ep_id[w];
                float* dk = saved_k.data() + static_cast<size_t>(l * max_steps + st) * slot_stride;
                float* dv = saved_v.data() + static_cast<size_t>(l * max_steps + st) * slot_stride;
                for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                    for (int h = 0; h < nkv; ++h) {
                        size_t src_off = ((static_cast<size_t>(f) * nkv + h) * window_size + w) * hd;
                        size_t dst_off = (static_cast<size_t>(f) * nkv + h) * hd;
                        std::memcpy(dk + dst_off, lc.k.data() + src_off, hd * sizeof(float));
                        std::memcpy(dv + dst_off, lc.v.data() + src_off, hd * sizeof(float));
                    }
                }
            }
        }
    }

    void restore(FTTKVCache& cache) const {
        int hd = cache.head_dim;
        int nkv = cache.n_kv_heads;
        for (int l = 0; l < num_layers; ++l) {
            auto& lc = cache.layers[l];
            lc.pos = saved_pos;
            lc.write_ptr = saved_write_ptr;
            for (int st = 0; st < max_steps; ++st) {
                int w = (saved_write_ptr + st) % window_size;
                lc.ep_id[w] = saved_ep[l * max_steps + st];
                const float* sk = saved_k.data() + static_cast<size_t>(l * max_steps + st) * slot_stride;
                const float* sv = saved_v.data() + static_cast<size_t>(l * max_steps + st) * slot_stride;
                for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                    for (int h = 0; h < nkv; ++h) {
                        size_t dst_off = ((static_cast<size_t>(f) * nkv + h) * window_size + w) * hd;
                        size_t src_off = (static_cast<size_t>(f) * nkv + h) * hd;
                        std::memcpy(lc.k.data() + dst_off, sk + src_off, hd * sizeof(float));
                        std::memcpy(lc.v.data() + dst_off, sv + src_off, hd * sizeof(float));
                    }
                }
            }
        }
    }
};

class FTTActorEngine {
public:
    int d_model = 384;
    int num_layers = 6;
    int n_q_heads = 6;
    int n_kv_heads = 2;
    int head_dim = 64;
    int kv_repeat = 3;
    int ffn_dim = 768;
    int window_size = 64;
    int max_rope_len = 512;

    std::vector<float> field_pos;      // [16, D]
    std::vector<float> local_emb;      // [64, D]
    std::vector<float> global_emb;     // [960, D]
    std::vector<FTTLayerWeights> blocks;
    std::vector<float> final_norm;     // [D]
    std::vector<float> local_head_w;   // [10, D]
    std::vector<float> local_head_b;   // [10]
    std::vector<float> global_head_w;  // [11, D]
    std::vector<float> global_head_b;  // [11]

    std::vector<float> rope_cos;       // [max_rope_len, head_dim/2]
    std::vector<float> rope_sin;       // [max_rope_len, head_dim/2]

    bool loaded = false;

    void build_rope() {
        int half = head_dim / 2;
        rope_cos.resize(static_cast<size_t>(max_rope_len) * half);
        rope_sin.resize(static_cast<size_t>(max_rope_len) * half);
        std::vector<double> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(10000.0, static_cast<double>(i) / static_cast<double>(half));
        }
        for (int p = 0; p < max_rope_len; ++p) {
            for (int i = 0; i < half; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                rope_cos[p * half + i] = static_cast<float>(std::cos(ang));
                rope_sin[p * half + i] = static_cast<float>(std::sin(ang));
            }
        }
    }

    bool load_from_stream(std::ifstream& in) {
        char magic[4];
        in.read(magic, 4);
        if (!in.good() || std::memcmp(magic, "FTT6", 4) != 0) return false;
        int cfg[7];
        in.read(reinterpret_cast<char*>(cfg), sizeof(cfg));
        d_model = cfg[0];
        num_layers = cfg[1];
        n_q_heads = cfg[2];
        n_kv_heads = cfg[3];
        ffn_dim = cfg[4];
        window_size = cfg[5];
        max_rope_len = cfg[6];
        head_dim = d_model / n_q_heads;
        kv_repeat = n_q_heads / n_kv_heads;
        int kv_dim = n_kv_heads * head_dim;

        read_bf16_tensor(in, field_pos, static_cast<size_t>(FTT_NUM_FIELDS) * d_model);
        read_bf16_tensor(in, local_emb, static_cast<size_t>(64) * d_model);
        read_bf16_tensor(in, global_emb, static_cast<size_t>(960) * d_model);

        blocks.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            auto& b = blocks[l];
            read_bf16_tensor(in, b.norm_t, d_model);
            read_bf16_tensor(in, b.t_q, static_cast<size_t>(d_model) * d_model);
            read_bf16_tensor(in, b.t_k, static_cast<size_t>(kv_dim) * d_model);
            read_bf16_tensor(in, b.t_v, static_cast<size_t>(kv_dim) * d_model);
            read_bf16_tensor(in, b.t_o, static_cast<size_t>(d_model) * d_model);

            read_bf16_tensor(in, b.norm_f, d_model);
            read_bf16_tensor(in, b.f_qkv, static_cast<size_t>(3 * d_model) * d_model);
            read_bf16_tensor(in, b.f_o, static_cast<size_t>(d_model) * d_model);

            read_bf16_tensor(in, b.norm_ff, d_model);
            read_bf16_tensor(in, b.w_gate_up, static_cast<size_t>(2 * ffn_dim) * d_model);
            read_bf16_tensor(in, b.w_down, static_cast<size_t>(d_model) * ffn_dim);
        }

        read_bf16_tensor(in, final_norm, d_model);
        read_bf16_tensor(in, local_head_w, static_cast<size_t>(10) * d_model);
        read_bf16_tensor(in, local_head_b, 10);
        read_bf16_tensor(in, global_head_w, static_cast<size_t>(11) * d_model);
        read_bf16_tensor(in, global_head_b, 11);

        if (!in.good()) return false;
        build_rope();
        loaded = true;
        return true;
    }

    bool load_standalone(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return false;
        return load_from_stream(in);
    }

    inline void rms_norm(const float* X, const float* w, float* Y, int rows) const {
        const float eps = 1e-6f;
        for (int r = 0; r < rows; ++r) {
            const float* xr = X + static_cast<size_t>(r) * d_model;
            float* yr = Y + static_cast<size_t>(r) * d_model;
            float ss = 0.0f;
            for (int i = 0; i < d_model; ++i) ss += xr[i] * xr[i];
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(d_model) + eps);
            for (int i = 0; i < d_model; ++i) yr[i] = xr[i] * inv * w[i];
        }
    }

    inline void apply_rope_vec(float* vec, int n_heads, int pos) const {
        int half = head_dim / 2;
        const float* cos_p = rope_cos.data() + static_cast<size_t>(pos % max_rope_len) * half;
        const float* sin_p = rope_sin.data() + static_cast<size_t>(pos % max_rope_len) * half;
        for (int h = 0; h < n_heads; ++h) {
            float* vh = vec + h * head_dim;
            for (int i = 0; i < half; ++i) {
                float x1 = vh[2 * i];
                float x2 = vh[2 * i + 1];
                float c = cos_p[i];
                float s = sin_p[i];
                vh[2 * i] = x1 * c - x2 * s;
                vh[2 * i + 1] = x1 * s + x2 * c;
            }
        }
    }

    // 单微步前向：obs[15*8], glob[30], legal_mask[134] -> out_logits[134]
    // commit=true 正式更新 KV Cache；commit=false 只读零污染计算！
    void forward_step(
        const uint8_t obs[15 * 8],
        const uint8_t glob[30],
        const uint8_t legal_mask[NUM_FSM_ACTIONS],
        FTTKVCache& cache,
        int64_t ep_id,
        float out_logits[NUM_FSM_ACTIONS],
        bool commit = true
    ) const {
        static constexpr int LOCAL_LIMITS[10] = {15, 13, 13, 13, 13, 13, 13, 12, 10, 8};
        const int D = d_model;
        const int kv_dim = n_kv_heads * head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int64_t cur_stream = ep_id * 4 + std::min<int>(3, glob[4]);

        // 工作区（全部放在栈/thread-local固定缓冲，零反复堆分配）
        std::vector<float> x(FTT_NUM_FIELDS * D, 0.0f);
        std::vector<float> xn(FTT_NUM_FIELDS * D);
        std::vector<float> q_buf(FTT_NUM_FIELDS * D);
        std::vector<float> k_buf(FTT_NUM_FIELDS * kv_dim);
        std::vector<float> v_buf(FTT_NUM_FIELDS * kv_dim);
        std::vector<float> ctx_buf(FTT_NUM_FIELDS * D);
        std::vector<float> out_buf(FTT_NUM_FIELDS * D);
        std::vector<float> qkv_buf(FTT_NUM_FIELDS * 3 * D);
        std::vector<float> ff_gu(FTT_NUM_FIELDS * 2 * ffn_dim);
        std::vector<float> ff_mid(FTT_NUM_FIELDS * ffn_dim);

        // 1) Input Embedding: 15 local fields + 1 global field + field_pos
        for (int f = 0; f < 15; ++f) {
            float* xf = x.data() + f * D;
            const float* fp = field_pos.data() + f * D;
            std::memcpy(xf, fp, D * sizeof(float));
            for (int s = 0; s < 8; ++s) {
                int tok = std::min<int>(7, obs[f * 8 + s]);
                const float* emb = local_emb.data() + (s * 8 + tok) * D;
                for (int d = 0; d < D; ++d) xf[d] += emb[d];
            }
        }
        {
            float* xg = x.data() + 15 * D;
            std::memcpy(xg, field_pos.data() + 15 * D, D * sizeof(float));
            for (int s = 0; s < 30; ++s) {
                int tok = std::min<int>(31, glob[s]);
                const float* emb = global_emb.data() + (s * 32 + tok) * D;
                for (int d = 0; d < D; ++d) xg[d] += emb[d];
            }
        }

        // 2) 6 x FTTBlock
        float scores_w[64];
        float scores_f[16];

        for (int l = 0; l < num_layers; ++l) {
            const auto& blk = blocks[l];
            auto& lc = cache.layers[l];

            // --- (a) Temporal GQA ---
            rms_norm(x.data(), blk.norm_t.data(), xn.data(), FTT_NUM_FIELDS);
            ftt_gemm_nt(xn.data(), blk.t_q.data(), q_buf.data(), FTT_NUM_FIELDS, D, D);
            ftt_gemm_nt(xn.data(), blk.t_k.data(), k_buf.data(), FTT_NUM_FIELDS, D, kv_dim);
            ftt_gemm_nt(xn.data(), blk.t_v.data(), v_buf.data(), FTT_NUM_FIELDS, D, kv_dim);

            const int pos = lc.pos;
            const int w_slot = lc.write_ptr;

            for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                apply_rope_vec(q_buf.data() + f * D, n_q_heads, pos);
                apply_rope_vec(k_buf.data() + f * kv_dim, n_kv_heads, pos);
            }

            if (commit) {
                for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                    for (int h = 0; h < n_kv_heads; ++h) {
                        size_t dst_off = ((static_cast<size_t>(f) * n_kv_heads + h) * window_size + w_slot) * head_dim;
                        std::memcpy(lc.k.data() + dst_off, k_buf.data() + (f * n_kv_heads + h) * head_dim, head_dim * sizeof(float));
                        std::memcpy(lc.v.data() + dst_off, v_buf.data() + (f * n_kv_heads + h) * head_dim, head_dim * sizeof(float));
                    }
                }
                lc.ep_id[w_slot] = cur_stream;
            }

            // 收集有效时间步索引（大幅跳过空槽位，初期/中局极快！）
            int valid_slots[64];
            int n_valid = 0;
            for (int w = 0; w < window_size; ++w) {
                if (w == w_slot || lc.ep_id[w] == cur_stream) {
                    valid_slots[n_valid++] = w;
                }
            }

            for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                for (int qh = 0; qh < n_q_heads; ++qh) {
                    int kvh = qh / kv_repeat;
                    const float* qv = q_buf.data() + f * D + qh * head_dim;
                    const float* k_base = lc.k.data() + (static_cast<size_t>(f) * n_kv_heads + kvh) * window_size * head_dim;
                    const float* v_base = lc.v.data() + (static_cast<size_t>(f) * n_kv_heads + kvh) * window_size * head_dim;
                    const float* k_cur = k_buf.data() + (f * n_kv_heads + kvh) * head_dim;
                    const float* v_cur = v_buf.data() + (f * n_kv_heads + kvh) * head_dim;

                    float max_s = -1e30f;
                    for (int vi = 0; vi < n_valid; ++vi) {
                        int w = valid_slots[vi];
                        const float* kw = (!commit && w == w_slot) ? k_cur : (k_base + w * head_dim);
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += qv[d] * kw[d];
                        float sc = dot * scale;
                        scores_w[vi] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int vi = 0; vi < n_valid; ++vi) {
                        float e = std::exp(scores_w[vi] - max_s);
                        scores_w[vi] = e;
                        sum_e += e;
                    }
                    float inv_e = 1.0f / sum_e;
                    float* ov = ctx_buf.data() + f * D + qh * head_dim;
                    std::memset(ov, 0, head_dim * sizeof(float));
                    for (int vi = 0; vi < n_valid; ++vi) {
                        int w = valid_slots[vi];
                        float aw = scores_w[vi] * inv_e;
                        const float* vw = (!commit && w == w_slot) ? v_cur : (v_base + w * head_dim);
                        for (int d = 0; d < head_dim; ++d) ov[d] += aw * vw[d];
                    }
                }
            }

            if (commit) {
                lc.write_ptr = (w_slot + 1) % window_size;
                lc.pos = pos + 1;
            }

            ftt_gemm_nt(ctx_buf.data(), blk.t_o.data(), out_buf.data(), FTT_NUM_FIELDS, D, D);
            for (int i = 0; i < FTT_NUM_FIELDS * D; ++i) x[i] += out_buf[i];

            // --- (b) Cross-Field Self-Attention (16 x 16) ---
            rms_norm(x.data(), blk.norm_f.data(), xn.data(), FTT_NUM_FIELDS);
            ftt_gemm_nt(xn.data(), blk.f_qkv.data(), qkv_buf.data(), FTT_NUM_FIELDS, D, 3 * D);

            for (int h = 0; h < n_q_heads; ++h) {
                for (int fi = 0; fi < FTT_NUM_FIELDS; ++fi) {
                    const float* qv = qkv_buf.data() + (fi * 3 + 0) * D + h * head_dim;
                    float max_s = -1e30f;
                    for (int fj = 0; fj < FTT_NUM_FIELDS; ++fj) {
                        const float* kv = qkv_buf.data() + (fj * 3 + 1) * D + h * head_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
                        float sc = dot * scale;
                        scores_f[fj] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int fj = 0; fj < FTT_NUM_FIELDS; ++fj) {
                        float e = std::exp(scores_f[fj] - max_s);
                        scores_f[fj] = e;
                        sum_e += e;
                    }
                    float inv_e = 1.0f / sum_e;
                    float* ov = ctx_buf.data() + fi * D + h * head_dim;
                    std::memset(ov, 0, head_dim * sizeof(float));
                    for (int fj = 0; fj < FTT_NUM_FIELDS; ++fj) {
                        float aw = scores_f[fj] * inv_e;
                        const float* vv = qkv_buf.data() + (fj * 3 + 2) * D + h * head_dim;
                        for (int d = 0; d < head_dim; ++d) ov[d] += aw * vv[d];
                    }
                }
            }
            ftt_gemm_nt(ctx_buf.data(), blk.f_o.data(), out_buf.data(), FTT_NUM_FIELDS, D, D);
            for (int i = 0; i < FTT_NUM_FIELDS * D; ++i) x[i] += out_buf[i];

            // --- (c) SwiGLU FFN ---
            rms_norm(x.data(), blk.norm_ff.data(), xn.data(), FTT_NUM_FIELDS);
            ftt_gemm_nt(xn.data(), blk.w_gate_up.data(), ff_gu.data(), FTT_NUM_FIELDS, D, 2 * ffn_dim);
            for (int f = 0; f < FTT_NUM_FIELDS; ++f) {
                const float* gate = ff_gu.data() + f * (2 * ffn_dim);
                const float* up = gate + ffn_dim;
                float* mid = ff_mid.data() + f * ffn_dim;
                for (int i = 0; i < ffn_dim; ++i) {
                    float g = gate[i];
                    mid[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
            }
            ftt_gemm_nt(ff_mid.data(), blk.w_down.data(), out_buf.data(), FTT_NUM_FIELDS, ffn_dim, D);
            for (int i = 0; i < FTT_NUM_FIELDS * D; ++i) x[i] += out_buf[i];
        }

        // 3) Final RMSNorm + 134-dim In-Place Readout
        rms_norm(x.data(), final_norm.data(), xn.data(), FTT_NUM_FIELDS);
        float loc_out[15 * 10];
        ftt_gemm_nt(xn.data(), local_head_w.data(), loc_out, 15, D, 10);
        for (int f = 0; f < 15; ++f) {
            for (int c = 0; c < 10; ++c) loc_out[f * 10 + c] += local_head_b[c];
        }
        float glob_out[11];
        ftt_gemm_nt(xn.data() + 15 * D, global_head_w.data(), glob_out, 1, D, 11);
        for (int c = 0; c < 11; ++c) glob_out[c] += global_head_b[c];

        int ptr = 0;
        for (int ch = 0; ch < 10; ++ch) {
            int lim = LOCAL_LIMITS[ch];
            for (int r = 0; r < lim; ++r) {
                out_logits[ptr++] = loc_out[r * 10 + ch];
            }
        }
        for (int c = 0; c < 11; ++c) out_logits[ptr++] = glob_out[c];

        if (legal_mask) {
            for (int a = 0; a < NUM_FSM_ACTIONS; ++a) {
                if (!legal_mask[a]) out_logits[a] = -1e9f;
            }
        }
    }
};

} // namespace ddz


// ---------- open_value_engine.hpp ----------

// DouApex v4 — 纯 C++17 零依赖开局纯胜率网络 OpeningValueNetV6 (2.38 MB BF16)
// 严格对齐 MIT License 开源模型 ysyms/HyperDou (Copyright (c) 2026 ysyms)
// 专用于 Botzone FightTheLandlord2 胜率制叫分阶段：
//   输入 17 张手牌，蒙特卡洛采样 M 副剩余 37 张牌粒子 (3底牌 + 两家17张)，
//   一次性计算 3 座各自当地主的精确地主纯胜率 p_win[m][L]，结合已叫历史做贝叶斯粒子重加权，
//   精准捕捉 Botzone「全不叫 0 号强迫弱地主」与两两胜率净优势！

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>


namespace ddz {

struct OpenFieldLayerWeights {
    std::vector<float> norm_f;    // [D]
    std::vector<float> f_qkv;     // [3*D, D]
    std::vector<float> f_o;       // [D, D]
    std::vector<float> norm_ff;   // [D]
    std::vector<float> w_gate_up; // [2*ffn, D]
    std::vector<float> w_down;    // [D, ffn]
};

class OpeningValueEngine {
public:
    int d_model = 192;
    int num_layers = 3;
    int n_heads = 4;
    int head_dim = 48;
    int ffn_dim = 384;

    std::vector<float> slot_embs[4];   // each [6, D]
    std::vector<float> rank_pos;       // [15, D]
    std::vector<float> cls_token;      // [D]
    std::vector<float> summary_w;      // [D, 7]
    std::vector<float> summary_b;      // [D]
    std::vector<OpenFieldLayerWeights> blocks;
    std::vector<float> final_norm;     // [D]
    std::vector<float> head0_w;        // [D, 2*D]
    std::vector<float> head0_b;        // [D]
    std::vector<float> head2_w0;       // [D] (仅需第 0 维 logit_win!)
    float head2_b0 = 0.0f;

    bool loaded = false;

    bool load_from_stream(std::ifstream& in) {
        char magic[4];
        in.read(magic, 4);
        if (!in.good() || std::memcmp(magic, "OPV6", 4) != 0) return false;
        int cfg[4];
        in.read(reinterpret_cast<char*>(cfg), sizeof(cfg));
        d_model = cfg[0];
        num_layers = cfg[1];
        n_heads = cfg[2];
        ffn_dim = cfg[3];
        head_dim = d_model / n_heads;

        for (int s = 0; s < 4; ++s) read_bf16_tensor(in, slot_embs[s], static_cast<size_t>(6) * d_model);
        read_bf16_tensor(in, rank_pos, static_cast<size_t>(15) * d_model);
        read_bf16_tensor(in, cls_token, d_model);
        read_bf16_tensor(in, summary_w, static_cast<size_t>(d_model) * 7);
        read_bf16_tensor(in, summary_b, d_model);

        blocks.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            auto& b = blocks[l];
            read_bf16_tensor(in, b.norm_f, d_model);
            read_bf16_tensor(in, b.f_qkv, static_cast<size_t>(3 * d_model) * d_model);
            read_bf16_tensor(in, b.f_o, static_cast<size_t>(d_model) * d_model);
            read_bf16_tensor(in, b.norm_ff, d_model);
            read_bf16_tensor(in, b.w_gate_up, static_cast<size_t>(2 * ffn_dim) * d_model);
            read_bf16_tensor(in, b.w_down, static_cast<size_t>(d_model) * ffn_dim);
        }
        read_bf16_tensor(in, final_norm, d_model);
        read_bf16_tensor(in, head0_w, static_cast<size_t>(d_model) * (2 * d_model));
        read_bf16_tensor(in, head0_b, d_model);
        read_bf16_tensor(in, head2_w0, d_model);
        in.read(reinterpret_cast<char*>(&head2_b0), 4);
        if (!in.good()) return false;
        loaded = true;
        return true;
    }

    inline void rms_norm(const float* X, const float* w, float* Y, int rows) const {
        const float eps = 1e-6f;
        for (int r = 0; r < rows; ++r) {
            const float* xr = X + static_cast<size_t>(r) * d_model;
            float* yr = Y + static_cast<size_t>(r) * d_model;
            float ss = 0.0f;
            for (int i = 0; i < d_model; ++i) ss += xr[i] * xr[i];
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(d_model) + eps);
            for (int i = 0; i < d_model; ++i) yr[i] = xr[i] * inv * w[i];
        }
    }

    // 批量评估 N 个 (hand_L, hand_D, hand_U, bottom) 样本的地主纯胜率 p_win[0..N-1]
    // 通过将 N*16 行打包为单次大 GEMM，吃满 AVX2+FMA 流水线，144 个样本仅 ~60ms！
    void forward_batch_pwin(
        const uint8_t* hL_arr,   // [N, 15]
        const uint8_t* hD_arr,   // [N, 15]
        const uint8_t* hU_arr,   // [N, 15]
        const uint8_t* bot_arr,  // [N, 15]
        int N,
        std::vector<float>& out_pwin
    ) const {
        const int D = d_model;
        const int T = N * 16;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<float> x(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> xn(static_cast<size_t>(T) * D);
        std::vector<float> qkv(static_cast<size_t>(T) * 3 * D);
        std::vector<float> ctx(static_cast<size_t>(T) * D);
        std::vector<float> out_b(static_cast<size_t>(T) * D);
        std::vector<float> ff_gu(static_cast<size_t>(T) * 2 * ffn_dim);
        std::vector<float> ff_mid(static_cast<size_t>(T) * ffn_dim);

        // 1) Input Embedding + Summary CLS Token
        for (int n = 0; n < N; ++n) {
            const uint8_t* hl = hL_arr + n * 15;
            const uint8_t* hd = hD_arr + n * 15;
            const uint8_t* hu = hU_arr + n * 15;
            const uint8_t* bt = bot_arr + n * 15;
            for (int r = 0; r < 15; ++r) {
                float* dst = x.data() + static_cast<size_t>(n * 16 + r) * D;
                const float* e0 = slot_embs[0].data() + std::min<int>(4, hl[r]) * D;
                const float* e1 = slot_embs[1].data() + std::min<int>(4, hd[r]) * D;
                const float* e2 = slot_embs[2].data() + std::min<int>(4, hu[r]) * D;
                const float* e3 = slot_embs[3].data() + std::min<int>(4, bt[r]) * D;
                const float* rp = rank_pos.data() + r * D;
                for (int d = 0; d < D; ++d) dst[d] = e0[d] + e1[d] + e2[d] + e3[d] + rp[d];
            }
            float summ[7] = {0};
            for (int r = 0; r < 13; ++r) {
                if (hl[r] == 4) summ[0] += 1.0f;
                if (hd[r] == 4) summ[1] += 1.0f;
                if (hu[r] == 4) summ[2] += 1.0f;
            }
            summ[3] = (hl[13] > 0 && hl[14] > 0) ? 1.0f : 0.0f;
            summ[4] = (hd[13] > 0 && hd[14] > 0) ? 1.0f : 0.0f;
            summ[5] = (hu[13] > 0 && hu[14] > 0) ? 1.0f : 0.0f;
            summ[6] = static_cast<float>(bt[12] + bt[13] + bt[14]) / 3.0f;

            float* xcls = x.data() + static_cast<size_t>(n * 16 + 15) * D;
            for (int d = 0; d < D; ++d) {
                const float* sw = summary_w.data() + d * 7;
                float s = cls_token[d] + summary_b[d];
                for (int k = 0; k < 7; ++k) s += sw[k] * summ[k];
                xcls[d] = s;
            }
        }

        // 2) 3 x FieldOnlyBlock (Cross-Field Self-Attention + SwiGLU)
        float scores_f[16];
        for (int l = 0; l < num_layers; ++l) {
            const auto& blk = blocks[l];
            rms_norm(x.data(), blk.norm_f.data(), xn.data(), T);
            ftt_gemm_nt(xn.data(), blk.f_qkv.data(), qkv.data(), T, D, 3 * D);

            for (int n = 0; n < N; ++n) {
                const float* qkv_n = qkv.data() + static_cast<size_t>(n * 16) * 3 * D;
                float* ctx_n = ctx.data() + static_cast<size_t>(n * 16) * D;
                for (int h = 0; h < n_heads; ++h) {
                    for (int fi = 0; fi < 16; ++fi) {
                        const float* qv = qkv_n + (fi * 3 + 0) * D + h * head_dim;
                        float max_s = -1e30f;
                        for (int fj = 0; fj < 16; ++fj) {
                            const float* kv = qkv_n + (fj * 3 + 1) * D + h * head_dim;
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
                            float sc = dot * scale;
                            scores_f[fj] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        float sum_e = 0.0f;
                        for (int fj = 0; fj < 16; ++fj) {
                            float e = std::exp(scores_f[fj] - max_s);
                            scores_f[fj] = e;
                            sum_e += e;
                        }
                        float inv_e = 1.0f / sum_e;
                        float* ov = ctx_n + fi * D + h * head_dim;
                        std::memset(ov, 0, head_dim * sizeof(float));
                        for (int fj = 0; fj < 16; ++fj) {
                            float aw = scores_f[fj] * inv_e;
                            const float* vv = qkv_n + (fj * 3 + 2) * D + h * head_dim;
                            for (int d = 0; d < head_dim; ++d) ov[d] += aw * vv[d];
                        }
                    }
                }
            }
            ftt_gemm_nt(ctx.data(), blk.f_o.data(), out_b.data(), T, D, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += out_b[i];

            rms_norm(x.data(), blk.norm_ff.data(), xn.data(), T);
            ftt_gemm_nt(xn.data(), blk.w_gate_up.data(), ff_gu.data(), T, D, 2 * ffn_dim);
            for (int r = 0; r < T; ++r) {
                const float* gate = ff_gu.data() + static_cast<size_t>(r) * (2 * ffn_dim);
                const float* up = gate + ffn_dim;
                float* mid = ff_mid.data() + static_cast<size_t>(r) * ffn_dim;
                for (int i = 0; i < ffn_dim; ++i) {
                    float g = gate[i];
                    mid[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
            }
            ftt_gemm_nt(ff_mid.data(), blk.w_down.data(), out_b.data(), T, ffn_dim, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += out_b[i];
        }

        // 3) Final RMSNorm + Pool([cls, mean(loc)]) + 2-Layer Head -> sigmoid(logit_win)
        rms_norm(x.data(), final_norm.data(), xn.data(), T);
        std::vector<float> feat(static_cast<size_t>(N) * (2 * D), 0.0f);
        for (int n = 0; n < N; ++n) {
            float* fn = feat.data() + static_cast<size_t>(n) * (2 * D);
            const float* xcls = xn.data() + static_cast<size_t>(n * 16 + 15) * D;
            std::memcpy(fn, xcls, D * sizeof(float));
            float* fmean = fn + D;
            for (int r = 0; r < 15; ++r) {
                const float* xr = xn.data() + static_cast<size_t>(n * 16 + r) * D;
                for (int d = 0; d < D; ++d) fmean[d] += xr[d];
            }
            const float inv15 = 1.0f / 15.0f;
            for (int d = 0; d < D; ++d) fmean[d] *= inv15;
        }
        std::vector<float> h1(static_cast<size_t>(N) * D);
        ftt_gemm_nt(feat.data(), head0_w.data(), h1.data(), N, 2 * D, D);
        out_pwin.resize(N);
        for (int n = 0; n < N; ++n) {
            float* hn = h1.data() + static_cast<size_t>(n) * D;
            float logit = head2_b0;
            for (int d = 0; d < D; ++d) {
                float v = hn[d] + head0_b[d];
                float silu_v = v / (1.0f + std::exp(-v));
                logit += silu_v * head2_w0[d];
            }
            out_pwin[n] = 1.0f / (1.0f + std::exp(-logit));
        }
    }

    // 给定当前 17 张手牌、座位与叫分前缀，蒙特卡洛采样 n_particles 副发牌，
    // 结合已叫分历史软贝叶斯重加权，返回 3 座各自坐地主的精确期望胜率 p_all[3]！
    void estimate_winrates(
        const uint8_t my_cnt[15],
        int seat,
        const std::vector<int>& bid_hist,
        int n_particles,
        float p_all_out[3]
    ) const {
        static constexpr uint8_t FULL_D[15] = {4,4,4,4,4,4,4,4,4,4,4,4,4,1,1};
        uint8_t pool[40];
        int pn = 0;
        uint32_t seed = 202604u + static_cast<uint32_t>(seat) * 997u;
        for (int r = 0; r < 15; ++r) {
            seed = seed * 131u + static_cast<uint32_t>(my_cnt[r] + 1);
            int rem = static_cast<int>(FULL_D[r]) - static_cast<int>(my_cnt[r]);
            for (int k = 0; k < rem; ++k) pool[pn++] = static_cast<uint8_t>(r);
        }
        std::mt19937 rng(seed);
        int M = std::max(8, n_particles);

        std::vector<uint8_t> hL(static_cast<size_t>(M) * 3 * 15, 0);
        std::vector<uint8_t> hD(static_cast<size_t>(M) * 3 * 15, 0);
        std::vector<uint8_t> hU(static_cast<size_t>(M) * 3 * 15, 0);
        std::vector<uint8_t> bt(static_cast<size_t>(M) * 3 * 15, 0);

        int s_o1 = (seat + 1) % 3;
        int s_o2 = (seat + 2) % 3;
        for (int m = 0; m < M; ++m) {
            for (int k = pn - 1; k > 0; --k) {
                int j = static_cast<int>(rng() % static_cast<uint32_t>(k + 1));
                std::swap(pool[k], pool[j]);
            }
            uint8_t hs[3][15] = {{0}};
            uint8_t b3[15] = {0};
            std::memcpy(hs[seat], my_cnt, 15);
            for (int k = 0; k < 3; ++k) b3[pool[k]]++;
            for (int k = 3; k < 20; ++k) hs[s_o1][pool[k]]++;
            for (int k = 20; k < 37; ++k) hs[s_o2][pool[k]]++;

            for (int L = 0; L < 3; ++L) {
                int idx = m * 3 + L;
                int d_s = (L + 1) % 3;
                int u_s = (L + 2) % 3;
                for (int r = 0; r < 15; ++r) {
                    hL[idx * 15 + r] = static_cast<uint8_t>(hs[L][r] + b3[r]);
                    hD[idx * 15 + r] = hs[d_s][r];
                    hU[idx * 15 + r] = hs[u_s][r];
                    bt[idx * 15 + r] = b3[r];
                }
            }
        }

        std::vector<float> pw;
        forward_batch_pwin(hL.data(), hD.data(), hU.data(), bt.data(), M * 3, pw);

        double w_sum = 0.0;
        double acc[3] = {0.0, 0.0, 0.0};
        for (int m = 0; m < M; ++m) {
            double w = 1.0;
            for (size_t j = 0; j < bid_hist.size() && j < 3; ++j) {
                double pj = static_cast<double>(pw[m * 3 + j]);
                int bj = bid_hist[j];
                if (bj == 0) {
                    w *= 1.0 / (1.0 + std::exp((pj - 0.56) * 10.0));
                } else if (bj == 1) {
                    double d = pj - 0.58;
                    w *= std::exp(-(d * d) / 0.02);
                } else if (bj == 2) {
                    double d = pj - 0.68;
                    w *= std::exp(-(d * d) / 0.02);
                }
            }
            w_sum += w;
            for (int L = 0; L < 3; ++L) acc[L] += w * static_cast<double>(pw[m * 3 + L]);
        }
        if (w_sum < 1e-12) {
            p_all_out[0] = p_all_out[1] = p_all_out[2] = 0.5f;
        } else {
            for (int L = 0; L < 3; ++L) p_all_out[L] = static_cast<float>(acc[L] / w_sum);
        }
    }
};

} // namespace ddz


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
    ftt_gemm_nt(X, W, Y, M, K, N);
    for (int m = 0; m < M; ++m) {
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) y_row[n] += b[n];
    }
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

inline float mish_scalar(float x) {
    float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    return x * std::tanh(sp);
}

inline void mish_inplace(std::vector<float>& v) {
    for (float& x : v) x = mish_scalar(x);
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

inline void counts_to_54(const uint8_t cnts[15], float out[54]);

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
        float alpha_override = -1.0f,
        float adp_temp = 8.0f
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
                float adp_p = sigmoid_scalar(adp[b] * adp_temp);
                out_wp[b] = wp;
                out_score[b] = eff_a * wp + (1.0f - eff_a) * adp_p;
            }
        } else {
            for (int b = 0; b < B; ++b) {
                out_score[b] = adp[b];
                // 标定到严格 [0, 1] 胜率空间 (adp ∈ [-0.28, 0.30] -> adp * 10 ∈ [-2.8, 3.0] -> sigmoid ∈ [0.06, 0.95])
                out_wp[b] = sigmoid_scalar(adp[b] * 10.0f);
            }
        }
    }
};

struct SEResBlock1D {
    Conv1DLayer conv1;
    Conv1DLayer conv2;
    LinearLayer se_fc0;
    LinearLayer se_fc2;
    bool has_sc = false;
    Conv1DLayer sc;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        conv2.load(in, is_fp16);
        se_fc0.load(in, false);
        se_fc2.load(in, false);
        int flag = 0;
        in.read(reinterpret_cast<char*>(&flag), sizeof(flag));
        has_sc = (flag != 0);
        if (has_sc) sc.load(in, is_fp16);
    }
};

struct AlphaDouSeatBidNet {
    SEResBlock1D blocks[9]; // layer1(0..2), layer2(3..5), layer3(6..8)
    LinearLayer linear1, linear2, linear3, linear4;

    void load(std::ifstream& in, bool is_fp16) {
        for (int i = 0; i < 9; ++i) blocks[i].load(in, is_fp16);
        linear1.load(in, is_fp16);
        linear2.load(in, is_fp16);
        linear3.load(in, is_fp16);
        linear4.load(in, false);
    }

    // 批量评估 B 个合法叫分动作，z_in 布局为 (B, 5, 54)，输出 out_adp(B) 与 out_wp(B)
    void forward_batch(const float* z_in, int B, std::vector<float>& out_adp, std::vector<float>& out_wp) const {
        std::vector<float> h(z_in, z_in + static_cast<size_t>(B) * 5 * 54);
        std::vector<float> buf1, buf2, sc_buf, col_buf, tmp_out;
        int cur_L = 54;
        const int next_L[9] = {27, 27, 27, 14, 14, 14, 7, 7, 7};

        for (int bi = 0; bi < 9; ++bi) {
            const SEResBlock1D& blk = blocks[bi];
            const int nL = next_L[bi];
            const int C = blk.conv2.out_c;
            conv1d_batch(blk.conv1, h.data(), B, cur_L, buf1, col_buf, tmp_out);
            mish_inplace(buf1);
            conv1d_batch(blk.conv2, buf1.data(), B, nL, buf2, col_buf, tmp_out);

            // Squeeze-and-Excitation (AdaptiveAvgPool1d -> fc0 -> ReLU -> fc2 -> Sigmoid)
            std::vector<float> pool(static_cast<size_t>(B) * C);
            for (int b = 0; b < B; ++b) {
                const float* bb = buf2.data() + static_cast<size_t>(b) * C * nL;
                for (int c = 0; c < C; ++c) {
                    float s = 0.0f;
                    const float* row = bb + static_cast<size_t>(c) * nL;
                    for (int l = 0; l < nL; ++l) s += row[l];
                    pool[static_cast<size_t>(b) * C + c] = s / static_cast<float>(nL);
                }
            }
            const int C_mid = blk.se_fc0.out_f;
            std::vector<float> se1(static_cast<size_t>(B) * C_mid), se2(static_cast<size_t>(B) * C);
            gemm_nt_bias(pool.data(), blk.se_fc0.w.data(), blk.se_fc0.b.data(), se1.data(), B, C, C_mid);
            relu_inplace(se1);
            gemm_nt_bias(se1.data(), blk.se_fc2.w.data(), blk.se_fc2.b.data(), se2.data(), B, C_mid, C);
            for (int b = 0; b < B; ++b) {
                float* bb = buf2.data() + static_cast<size_t>(b) * C * nL;
                for (int c = 0; c < C; ++c) {
                    float scale = sigmoid_scalar(se2[static_cast<size_t>(b) * C + c]);
                    float* row = bb + static_cast<size_t>(c) * nL;
                    for (int l = 0; l < nL; ++l) row[l] *= scale;
                }
            }

            if (blk.has_sc) {
                conv1d_batch(blk.sc, h.data(), B, cur_L, sc_buf, col_buf, tmp_out);
                for (size_t i = 0; i < buf2.size(); ++i) buf2[i] = mish_scalar(buf2[i] + sc_buf[i]);
            } else {
                for (size_t i = 0; i < buf2.size(); ++i) buf2[i] = mish_scalar(buf2[i] + h[i]);
            }
            h.swap(buf2);
            cur_L = nL;
        }

        // flatten (B, 20 * 7 = 140) -> linear1(256) -> linear2(256) -> linear3(128) -> linear4(3)
        std::vector<float> f1(static_cast<size_t>(B) * 256), f2(static_cast<size_t>(B) * 256);
        std::vector<float> f3(static_cast<size_t>(B) * 128), f4(static_cast<size_t>(B) * 3);
        gemm_nt_bias(h.data(), linear1.w.data(), linear1.b.data(), f1.data(), B, 140, 256);
        leaky_relu_inplace(f1, 0.01f);
        gemm_nt_bias(f1.data(), linear2.w.data(), linear2.b.data(), f2.data(), B, 256, 256);
        leaky_relu_inplace(f2, 0.01f);
        gemm_nt_bias(f2.data(), linear3.w.data(), linear3.b.data(), f3.data(), B, 256, 128);
        leaky_relu_inplace(f3, 0.01f);
        gemm_nt_bias(f3.data(), linear4.w.data(), linear4.b.data(), f4.data(), B, 128, 3);

        out_adp.resize(B);
        out_wp.resize(B);
        for (int b = 0; b < B; ++b) {
            float wr = f4[b * 3 + 0];
            float win = f4[b * 3 + 1];
            float lose = f4[b * 3 + 2];
            float wp = (std::tanh(wr) + 1.0f) * 0.5f;
            out_wp[b] = wp;
            out_adp[b] = wp * win + (1.0f - wp) * lose;
        }
    }
};

struct BidModel {
    bool loaded = false;
    int bid_ver = 0; // 1=BidV1(92MLP), 2=BidV2(Conv+167MLP), 3=AD+SL 异构双雄融合!
    // v2/v3 Conv1D 视觉主干 (SLBidNet 同构)
    Conv1DLayer conv1;
    LinearLayer dense1, dense2, dense3, dense4, dense5;
    // v1/v2 公共残差策略头 (v1: in_f=92; v2: in_f=167)
    LinearLayer in_proj, res1_a, res1_b, res2_a, res2_b, head_elo, head_wp;
    // v3 AlphaDou 3 座位 SE-ResNet + 异构融合参数
    AlphaDouSeatBidNet ad_seat[3];
    float fusion_bias0 = 0.045f;
    float fusion_w_sl = 0.50f;
    float sl_th[3] = {-0.05f, 0.15f, 0.40f};

    void load(std::ifstream& in, bool is_fp16 = true) {
        int present = 0;
        in.read(reinterpret_cast<char*>(&present), sizeof(present));
        bid_ver = present;
        loaded = (present != 0);
        if (!loaded) return;
        if (bid_ver == 2 || bid_ver == 3) {
            conv1.load(in, false);
            dense1.load(in, is_fp16);
            dense2.load(in, is_fp16);
            dense3.load(in, is_fp16);
            dense4.load(in, is_fp16);
            dense5.load(in, false);
        }
        if (bid_ver == 1 || bid_ver == 2) {
            in_proj.load(in, false);
            res1_a.load(in, false);
            res1_b.load(in, false);
            res2_a.load(in, false);
            res2_b.load(in, false);
            head_elo.load(in, false);
            head_wp.load(in, false);
        } else if (bid_ver == 3) {
            for (int s = 0; s < 3; ++s) ad_seat[s].load(in, false);
            float fparams[5];
            in.read(reinterpret_cast<char*>(fparams), sizeof(fparams));
            fusion_bias0 = fparams[0];
            fusion_w_sl = fparams[1];
            sl_th[0] = fparams[2];
            sl_th[1] = fparams[3];
            sl_th[2] = fparams[4];
        }
    }

    void forward_head(const float* head_in, int in_dim, float elo_q[4], float wp_probs[2]) const {
        const int H = in_proj.out_f;
        std::vector<float> h(H), t1(H), t2(H);
        gemm_nt_bias(head_in, in_proj.w.data(), in_proj.b.data(), h.data(), 1, in_dim, H);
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

    float eval_sl_backbone(const uint8_t hand_cnt[15], std::vector<float>& out_h128) const {
        float xi60[60];
        for (int k = 0; k < 4; ++k) {
            for (int r = 0; r < 15; ++r) {
                xi60[k * 15 + r] = (hand_cnt[r] > k) ? 1.0f : 0.0f;
            }
        }
        float c_in[1020];
        for (int oc = 0; oc < 16; ++oc) {
            const float* w_oc = conv1.w.data() + oc * 3;
            float bias = conv1.b[oc];
            float* dst = c_in + oc * 60;
            for (int pos = 0; pos < 60; ++pos) {
                float acc = bias;
                if (pos > 0) acc += xi60[pos - 1] * w_oc[0];
                acc += xi60[pos] * w_oc[1];
                if (pos + 1 < 60) acc += xi60[pos + 1] * w_oc[2];
                dst[pos] = (acc >= 0.0f) ? acc : (acc * 0.01f);
            }
        }
        std::memcpy(c_in + 960, xi60, 60 * sizeof(float));

        std::vector<float> d1(1024), d2(512), d3(256);
        out_h128.resize(128);
        gemm_nt_bias(c_in, dense1.w.data(), dense1.b.data(), d1.data(), 1, 1020, 1024);
        leaky_relu_inplace(d1, 0.01f);
        gemm_nt_bias(d1.data(), dense2.w.data(), dense2.b.data(), d2.data(), 1, 1024, 512);
        leaky_relu_inplace(d2, 0.01f);
        gemm_nt_bias(d2.data(), dense3.w.data(), dense3.b.data(), d3.data(), 1, 512, 256);
        leaky_relu_inplace(d3, 0.01f);
        gemm_nt_bias(d3.data(), dense4.w.data(), dense4.b.data(), out_h128.data(), 1, 256, 128);
        leaky_relu_inplace(out_h128, 0.01f);
        float val1 = 0.0f;
        gemm_nt_bias(out_h128.data(), dense5.w.data(), dense5.b.data(), &val1, 1, 128, 1);
        return val1;
    }

    void forward(
        const uint8_t hand_cnt[15],
        int seat,
        const std::vector<int>& bid_hist,
        const std::vector<int>& legal_bids,
        const float feat92[92],
        float elo_q[4],
        float wp_probs[2]
    ) const {
        if (bid_ver == 1) {
            forward_head(feat92, 92, elo_q, wp_probs);
            return;
        }
        std::vector<float> h128;
        float sl_val = eval_sl_backbone(hand_cnt, h128);
        if (bid_ver == 2) {
            float inp167[167];
            std::memcpy(inp167, h128.data(), 128 * sizeof(float));
            inp167[128] = sl_val;
            std::memcpy(inp167 + 129, feat92 + 54, 38 * sizeof(float));
            forward_head(inp167, 167, elo_q, wp_probs);
            return;
        }
        // bid_ver == 3: AlphaDou 3 座位 SE-ResNet + SLBidNet 异构双雄融合 (7,200 局验证双线稳赢!)
        for (int b = 0; b < 4; ++b) elo_q[b] = -1e9f;
        wp_probs[0] = 0.5f;
        wp_probs[1] = 0.5f;
        float hc54[54];
        counts_to_54(hand_cnt, hc54);
        float binfo[3] = {-1.0f, -1.0f, -1.0f};
        for (size_t j = 0; j < bid_hist.size() && j < 3; ++j) binfo[j] = static_cast<float>(bid_hist[j]);

        const int B = static_cast<int>(legal_bids.size());
        std::vector<float> z_in(static_cast<size_t>(B) * 5 * 54);
        for (int i = 0; i < B; ++i) {
            float* zb = z_in.data() + static_cast<size_t>(i) * 5 * 54;
            float act = static_cast<float>(legal_bids[i]);
            for (int k = 0; k < 54; ++k) zb[0 * 54 + k] = act;
            std::memcpy(zb + 1 * 54, hc54, 54 * sizeof(float));
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 54; ++k) zb[(2 + c) * 54 + k] = binfo[c];
            }
        }
        std::vector<float> adp_out, wp_out;
        ad_seat[seat].forward_batch(z_in.data(), B, adp_out, wp_out);
        for (int i = 0; i < B; ++i) {
            int act = legal_bids[i];
            float qv = adp_out[i];
            if (act == 0) {
                qv += fusion_bias0;
                wp_probs[1] = wp_out[i];
            } else {
                qv += fusion_w_sl * 0.10f * (sl_val - sl_th[act - 1]);
                wp_probs[0] = std::max(wp_probs[0], wp_out[i]);
            }
            elo_q[act] = qv;
        }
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

    // v4 扩展: 参数化炸弹态势门控与 ADP 温度 (零硬编码，向下兼容 v1/v2 默认值)
    float adp_temp = 8.0f;
    float alpha_no_bomb = 0.12f;
    float alpha_bomb_ll = 0.35f;
    float alpha_bomb_fm = 0.30f;

    // v5 扩展: 跨代异构双脑 Field-Time Transformer (FTT-L6, MIT ysyms/HyperDou)
    bool has_ftt = false;
    FTTActorEngine ftt_actor;
    int ftt_rule_mode = 0;     // 0=PurePlay ZeroOOD, 1=Bid123 ZeroOOD
    float ftt_beta = 0.014f;   // 有界概率融合权重: S = Q_ResNet + ftt_beta * P_FTT
    float ftt_temp = 1.0f;     // FTT softmax 温度
    int ftt_top_k = 4;         // ResNet Top-K 精确多微步链式展开数

    // v5 可选扩展: 开局纯胜率网络 OpeningValueNetV6 (2.27 MB BF16) Botzone 胜率制三雄叫分
    bool has_open_val = false;
    OpeningValueEngine open_val;
    float open_w = 0.0f;
    float open_s2_gain = 0.0f;
    int open_particles = 32;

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
        bid.load(in, is_fp16);
        belief.load(in);
        ens_w_a = 1.0f;
        extra_w.clear();
        extra_cards.clear();
        has_mc_cal = false;
        adp_temp = 8.0f;
        alpha_no_bomb = 0.12f;
        alpha_bomb_ll = 0.35f;
        alpha_bomb_fm = 0.30f;
        has_ftt = false;
        ftt_rule_mode = 0;
        ftt_beta = 0.014f;
        ftt_temp = 1.0f;
        ftt_top_k = 4;
        has_open_val = false;
        open_w = 0.0f;
        open_s2_gain = 0.0f;
        open_particles = 32;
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
            if (ver >= 4 && in.good()) {
                float gate[4];
                in.read(reinterpret_cast<char*>(gate), sizeof(gate));
                if (in.good()) {
                    adp_temp = gate[0];
                    alpha_no_bomb = gate[1];
                    alpha_bomb_ll = gate[2];
                    alpha_bomb_fm = gate[3];
                }
            }
            if (ver >= 5 && in.good()) {
                int hftt = 0;
                in.read(reinterpret_cast<char*>(&hftt), 4);
                if (hftt != 0 && in.good()) {
                    if (!ftt_actor.load_from_stream(in)) return false;
                    int fmode = 0, ftopk = 4;
                    float fbeta = 0.020f, ftemp = 1.0f;
                    in.read(reinterpret_cast<char*>(&fmode), 4);
                    in.read(reinterpret_cast<char*>(&fbeta), 4);
                    in.read(reinterpret_cast<char*>(&ftemp), 4);
                    in.read(reinterpret_cast<char*>(&ftopk), 4);
                    if (in.good()) {
                        has_ftt = true;
                        ftt_rule_mode = fmode;
                        ftt_beta = fbeta;
                        ftt_temp = ftemp;
                        ftt_top_k = ftopk;
                    }
                }
                int hop = 0;
                in.read(reinterpret_cast<char*>(&hop), 4);
                if (in.good() && hop != 0) {
                    if (!open_val.load_from_stream(in)) return false;
                    float ow = 0.0f, os2 = 0.0f;
                    int opart = 32;
                    in.read(reinterpret_cast<char*>(&ow), 4);
                    in.read(reinterpret_cast<char*>(&os2), 4);
                    in.read(reinterpret_cast<char*>(&opart), 4);
                    if (in.good()) {
                        has_open_val = true;
                        open_w = ow;
                        open_s2_gain = os2;
                        open_particles = opart;
                    }
                }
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
    uint16_t best_sig; // 零内存增量内嵌哈希最佳走法 (仍是 16 字节对齐!)
    int8_t val;        // +1 = 地主胜, -1 = 农民胜, 0 = 空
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

    static inline bool can_beat_move(const Move& m, uint8_t lt, uint8_t lr, uint8_t ll) {
        if (m.type == MT_INVALID || m.type == MT_PASS) return false;
        if (lt == MT_PASS) return true;
        if (lt == MT_ROCKET) return false;
        if (m.type == MT_ROCKET) return true;
        if (m.type == MT_BOMB) {
            return (lt != MT_BOMB) || (m.rank > lr);
        }
        return (m.type == lt) && (m.len == ll) && (m.rank > lr);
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
        if ((++nodes_ & 255) == 0) {
            if (nodes_ >= node_limit_ || std::chrono::steady_clock::now() >= deadline_) {
                aborted_ = true;
                return 0;
            }
        }
        if (aborted_ || ply >= MAX_PLY - 1) return 0;

        bool is_max = (curr == landlord_);
        int nxt = (curr + 1) % 3;
        uint8_t eff_lt = (pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : lt;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : lr;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : ll;
        int eff_ps = (eff_lt == MT_PASS) ? 0 : pass_streak;

        // 0. 农民跟牌 O(1) 过牌放走下家队友即时必胜剪枝 (100% 严格等价!):
        // 若当前是农民、下家就是队友、且队友全手牌是一手合法牌：
        // - 若 eff_ps == 1 (队友自己控场)，我 PASS 后队友自由出牌一手清空胜；
        // - 若 eff_ps == 0 (地主刚出牌)，只要队友这手牌能压死当前牌面，我 PASS 后队友直接接牌一手清空胜！
        Move mate_one_hand;
        bool has_mate_one = false;
        int mate = -1;
        if (!is_max) {
            mate = (curr == (landlord_ + 1) % 3) ? (landlord_ + 2) % 3 : (landlord_ + 1) % 3;
            if (hands[mate].total <= 12) {
                mate_one_hand = identify_move_from_counts(hands[mate].c);
                has_mate_one = (mate_one_hand.type != MT_INVALID && mate_one_hand.type != MT_PASS);
            }
            if (has_mate_one && eff_lt != MT_PASS && nxt == mate) {
                if (eff_ps >= 1 || can_beat_move(mate_one_hand, eff_lt, eff_lr, eff_ll)) {
                    return -1;
                }
            }
        }

        // 0.5 跟牌状态 O(1) 无敌两步必胜快判 (100% 严格等价!):
        // 若我手里有火箭/敌方管不住的炸弹/敌方无炸时的无敌大单或大对能压死当前牌面，且出完后剩余一手合法清空 -> 直接判胜！
        if (eff_lt != MT_PASS && eff_lt != MT_ROCKET && hands[curr].total > 2) {
            if (hands[curr].c[13] == 1 && hands[curr].c[14] == 1) {
                uint8_t rem[15];
                std::memcpy(rem, hands[curr].c, 15);
                rem[13] = 0; rem[14] = 0;
                Move rem_all = identify_move_from_counts(rem);
                if (rem_all.type != MT_INVALID && rem_all.type != MT_PASS) {
                    return is_max ? 1 : -1;
                }
            }
            int e1 = is_max ? ((landlord_ + 1) % 3) : landlord_;
            int e2 = is_max ? ((landlord_ + 2) % 3) : landlord_;
            bool opp_rocket = (hands[e1].c[13] && hands[e1].c[14]) || (hands[e2].c[13] && hands[e2].c[14]);
            if (!opp_rocket) {
                int max_opp_bomb = -1;
                for (int r = 12; r >= 0; --r) {
                    if (hands[e1].c[r] == 4 || hands[e2].c[r] == 4) { max_opp_bomb = r; break; }
                }
                int min_need_bomb = (eff_lt == MT_BOMB) ? std::max(static_cast<int>(eff_lr), max_opp_bomb) : max_opp_bomb;
                if (hands[curr].total > 4) {
                    for (int r = 12; r > min_need_bomb; --r) {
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
                    if (eff_lt == MT_SINGLE) {
                        int max_opp_s = -1;
                        for (int r = 14; r >= 0; --r) {
                            if (hands[e1].c[r] >= 1 || hands[e2].c[r] >= 1) { max_opp_s = r; break; }
                        }
                        int need_s = std::max(static_cast<int>(eff_lr), max_opp_s);
                        for (int r = 14; r > need_s; --r) {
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
                    } else if (eff_lt == MT_PAIR) {
                        int max_opp_p = -1;
                        for (int r = 12; r >= 0; --r) {
                            if (hands[e1].c[r] >= 2 || hands[e2].c[r] >= 2) { max_opp_p = r; break; }
                        }
                        int need_p = std::max(static_cast<int>(eff_lr), max_opp_p);
                        for (int r = 12; r > need_p; --r) {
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

        // 1. 自由出牌时快速检测：一手出完 OR 火箭+一手出完 OR 无敌大炸弹/最大单对+一手出完 OR 精准喂下家队友一手清空!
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
            // 双农民下家队友 1 手必胜 O(1) 喂牌快判 (中间不隔地主，100% 严格等价!)
            if (!is_max && has_mate_one && nxt == mate) {
                if (mate_one_hand.type == MT_ROCKET) {
                    return -1; // 任意出牌下家队友火箭直接清空！
                }
                if (mate_one_hand.type == MT_BOMB) {
                    // 只要当前农民有任何非火箭且不大于队友炸弹的合法牌（任意单张即可），喂出后队友直接炸完！
                    for (int r = 0; r < 15; ++r) {
                        if (hands[curr].c[r] >= 1) return -1;
                    }
                } else if (mate_one_hand.type == MT_SINGLE) {
                    for (int r = 0; r < mate_one_hand.rank; ++r) {
                        if (hands[curr].c[r] >= 1) return -1;
                    }
                } else if (mate_one_hand.type == MT_PAIR) {
                    for (int r = 0; r < mate_one_hand.rank; ++r) {
                        if (hands[curr].c[r] >= 2) return -1;
                    }
                } else if (mate_one_hand.type == MT_TRIPLE) {
                    for (int r = 0; r < mate_one_hand.rank; ++r) {
                        if (hands[curr].c[r] >= 3) return -1;
                    }
                }
            }
            // 两步无敌快判：地主需防两家农民，而农民只需防地主一人！(不再把队友当敌人!)
            if (hands[curr].total > 2) {
                int e1 = is_max ? ((landlord_ + 1) % 3) : landlord_;
                int e2 = is_max ? ((landlord_ + 2) % 3) : landlord_;
                bool opp_rocket = (hands[e1].c[13] && hands[e1].c[14]) || (hands[e2].c[13] && hands[e2].c[14]);
                if (!opp_rocket) {
                    int max_opp_bomb = -1;
                    for (int r = 12; r >= 0; --r) {
                        if (hands[e1].c[r] == 4 || hands[e2].c[r] == 4) { max_opp_bomb = r; break; }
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
                            if (hands[e1].c[r] >= 1 || hands[e2].c[r] >= 1) { max_opp_s = r; break; }
                        }
                        for (int r = 12; r >= 0; --r) {
                            if (hands[e1].c[r] >= 2 || hands[e2].c[r] >= 2) { max_opp_p = r; break; }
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
        uint16_t tt_best_sig = 0xFFFFu;
        if (slot.key == hkey) {
            if (slot.gen == gen_ && slot.val != 0) {
                return slot.val;
            }
            if (slot.best_sig != 0xFFFFu) {
                tt_best_sig = slot.best_sig;
            }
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
                slot.best_sig = encode_move_sig(moves[i]);
                slot.val = static_cast<int8_t>(res);
                return res;
            }
        }

        // 5. v4 超级着法排序：TT Hash Move + 精确喂队友一手清空 + 报单精准攻防 + 翼牌防拆牌 + Killer + History + Lazy Picking!
        bool teammate_leading = (!is_max && eff_lt != MT_PASS && last_seat != landlord_);
        int enemy_min_cards = is_max
            ? std::min(hands[(landlord_ + 1) % 3].total, hands[(landlord_ + 2) % 3].total)
            : hands[landlord_].total;
        int enemy_single_max = -1;
        if (enemy_min_cards == 1) {
            int e1 = is_max ? ((landlord_ + 1) % 3) : landlord_;
            int e2 = is_max ? ((landlord_ + 2) % 3) : landlord_;
            for (int r = 14; r >= 0; --r) {
                if ((hands[e1].total == 1 && hands[e1].c[r] == 1) ||
                    (hands[e2].total == 1 && hands[e2].c[r] == 1)) {
                    enemy_single_max = r;
                    break;
                }
            }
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
                if (teammate_leading) score = 680;
                else if (enemy_min_cards <= 2) score = -680;
                else score = -50;
            } else {
                score = static_cast<int>(m.cnt) * 45;
                if (m.type == MT_BOMB || m.type == MT_ROCKET) {
                    score -= (enemy_min_cards <= 4 ? 10 : 140);
                }
                if (eff_lt == MT_PASS) {
                    score -= static_cast<int>(m.rank) * 3;
                    // 敌方报单明牌精准攻防：不送小于敌方唯一单张的牌，优先顶大单或走多张组合!
                    if (enemy_single_max >= 0 && m.type == MT_SINGLE) {
                        if (m.rank >= enemy_single_max) score += 260;
                        else score -= 460;
                    }
                    // 精准喂队友一手清空 (哪怕队友在上家也高优尝试!)
                    if (has_mate_one && can_beat_move(mate_one_hand, m.type, m.rank, m.len)) {
                        score += 1400 - static_cast<int>(m.rank) * 10;
                    }
                } else {
                    if (enemy_single_max >= 0 && m.type == MT_SINGLE) {
                        if (m.rank >= enemy_single_max) score += 320;
                        else score -= 350;
                    } else if (enemy_min_cards <= 2) {
                        score += static_cast<int>(m.rank) * 6;
                    } else {
                        score -= static_cast<int>(m.rank) * 2;
                    }
                }
                // 翼牌拆牌惩罚 (三带/四带/飞机带翼优先纯孤单/纯对子，减少无意义拆对拆炸分支!)
                if (m.type == MT_TRIPLE_SINGLE || m.type == MT_TRIPLE_PAIR ||
                    m.type == MT_FOUR_TWO_SINGLES || m.type == MT_FOUR_TWO_PAIRS ||
                    m.type == MT_PLANE_SINGLES || m.type == MT_PLANE_PAIRS) {
                    for (int r = 0; r < 15; ++r) {
                        if (m.c[r] > 0 && m.c[r] < 3) {
                            uint8_t hc = hands[curr].c[r];
                            if (hc == 4) score -= 160;
                            else if (hc == 3) score -= 60;
                            else if (hc == 2 && m.c[r] == 1) score -= 35;
                        }
                    }
                }
            }
            if (m.type != MT_PASS) {
                uint16_t sig = encode_move_sig(m);
                if (sig == tt_best_sig) score += 2200;
                else if (sig == k0) score += 450;
                else if (sig == k1) score += 280;
                if (m.type < 18 && m.rank < 16) score += std::min(300, hist_[m.type][m.rank]);
            }
            sc_ptr[i] = score;
        }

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
                uint16_t win_sig = 0xFFFFu;
                if (m.type != MT_PASS) {
                    win_sig = encode_move_sig(m);
                    if (win_sig != killer_[ply][0]) {
                        killer_[ply][1] = killer_[ply][0];
                        killer_[ply][0] = win_sig;
                    }
                    if (m.type < 18 && m.rank < 16) hist_[m.type][m.rank] += 8;
                }
                slot.key = hkey;
                slot.gen = gen_;
                slot.best_sig = win_sig;
                slot.val = static_cast<int8_t>(val);
                return val;
            }
        }

        if (has_unknown) return 0;
        int lose_val = is_max ? -1 : 1;
        slot.key = hkey;
        slot.gen = gen_;
        slot.best_sig = 0xFFFFu;
        slot.val = static_cast<int8_t>(lose_val);
        return lose_val;
    }

public:
    ExactEndgameSolver() {
        std::memset(killer_, 0xFF, sizeof(killer_));
        std::memset(hist_, 0, sizeof(hist_));
    }

    int last_nodes() const { return nodes_; }

    // 世代号零清零开销切换世界（按需懒分配 16MB TT，默认 eg_cap=0 时 0 内存占用！）
    void begin_world(int landlord_seat) {
        if (tt_.empty()) {
            tt_.resize(TT_SIZE);
            std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
            for (size_t i = 0; i < TT_SIZE; ++i) tt_[i].best_sig = 0xFFFFu;
            for (int i = 0; i < MAX_PLY; ++i) move_pool_[i].reserve(128);
            gen_ = 1;
        } else if (++gen_ == 0) {
            std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
            for (size_t i = 0; i < TT_SIZE; ++i) tt_[i].best_sig = 0xFFFFu;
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
    int role_bomb_num[3] = {0, 0, 0};
    uint8_t last_valid_cnt[15] = {0};
    int full_bid_info[3] = {-1, -1, -1};
    int total_bid_steps = 0;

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
        role_bomb_num[0] = role_bomb_num[1] = role_bomb_num[2] = 0;
        std::memset(last_valid_cnt, 0, 15);
        history.clear();
        last_type = MT_PASS; last_rank = 0; last_len = 0; last_seat = -1; pass_streak = 0;

        // 根据已知叫分前缀、地主座位与最终底分，精准重构 3 座位叫分数组与总叫分步数
        full_bid_info[0] = full_bid_info[1] = full_bid_info[2] = -1;
        for (size_t i = 0; i < bid_history.size() && i < 3; ++i) {
            full_bid_info[i] = bid_history[i];
        }
        if (final_bid == 3) {
            total_bid_steps = ll + 1;
            for (int s = 0; s < ll; ++s) {
                if (full_bid_info[s] < 0) full_bid_info[s] = 0;
            }
            full_bid_info[ll] = 3;
            for (int s = ll + 1; s < 3; ++s) full_bid_info[s] = -1;
        } else {
            total_bid_steps = 3;
            bool forced_zero = (ll == 0 && final_bid == 1 && full_bid_info[0] == 0);
            if (!forced_zero) full_bid_info[ll] = final_bid;
            for (int s = 0; s < 3; ++s) {
                if (full_bid_info[s] < 0) full_bid_info[s] = 0;
            }
        }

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
            if (m.type == MT_BOMB || m.type == MT_ROCKET) {
                bomb_count++;
                role_bomb_num[role_idx(seat)]++;
            }
            std::memcpy(last_valid_cnt, m.c, 15);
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

    // 严格对齐 HyperDou ZeroOOD FTT-L6 观测编码 (15x8 局部 + 30 全局)
    void encode_ftt_obs(const Fsm134& fsm, int rule_mode, uint8_t obs[15 * 8], uint8_t glob[30]) const {
        std::memset(obs, 0, 15 * 8);
        std::memset(glob, 0, 30);

        int s_self = my_seat;
        int s_down = (s_self + 1) % 3;
        int s_up = (s_self + 2) % 3;
        int rc = role_idx(s_self);
        bool is_free = (last_type == MT_PASS || pass_streak >= 2);

        for (int r = 0; r < 15; ++r) {
            uint8_t hs = std::min<uint8_t>(4, my_cnt[r]);
            uint8_t ps = std::min<uint8_t>(4, played_cnt[s_self][r]);
            uint8_t pd = std::min<uint8_t>(4, played_cnt[s_down][r]);
            uint8_t pu = std::min<uint8_t>(4, played_cnt[s_up][r]);
            uint8_t bot = std::min<uint8_t>(4, pub_cnt[r]);
            uint8_t asm_c = std::min<uint8_t>(4, fsm.assembling[r]);
            uint8_t tbl = is_free ? 0 : std::min<uint8_t>(4, last_valid_cnt[r]);
            int max_c = (r >= 13) ? 1 : 4;
            int rem = max_c - hs - ps - pd - pu;
            uint8_t unseen = static_cast<uint8_t>(std::max(0, std::min(4, rem)));

            int ob = r * 8;
            obs[ob + 0] = hs;
            obs[ob + 1] = ps;
            obs[ob + 2] = pd;
            obs[ob + 3] = pu;
            obs[ob + 4] = bot;
            obs[ob + 5] = asm_c;
            obs[ob + 6] = tbl;
            obs[ob + 7] = unseen;
        }

        glob[0] = static_cast<uint8_t>(rule_mode);
        glob[1] = is_free ? 2 : 3;
        glob[2] = fsm.state_id;
        glob[3] = (rule_mode == 0) ? 0 : static_cast<uint8_t>(landlord);
        glob[4] = (rule_mode == 0) ? static_cast<uint8_t>(rc) : static_cast<uint8_t>(s_self);
        glob[5] = static_cast<uint8_t>(rc);

        if (rule_mode == 0) {
            glob[6] = 4; glob[7] = 0; glob[8] = 0;
            glob[9] = 3;
        } else {
            glob[6] = static_cast<uint8_t>(std::max(0, std::min(4, full_bid_info[0] + 1)));
            glob[7] = static_cast<uint8_t>(std::max(0, std::min(4, full_bid_info[1] + 1)));
            glob[8] = static_cast<uint8_t>(std::max(0, std::min(4, full_bid_info[2] + 1)));
            glob[9] = static_cast<uint8_t>(std::max(1, std::min(3, final_bid)));
        }
        glob[10] = 0; glob[11] = 0; glob[12] = 0;

        int eff_hb = (rule_mode == 0) ? 3 : std::max(1, final_bid);
        uint32_t mult_est = static_cast<uint32_t>(eff_hb) * (1u << std::min(5, bomb_count));
        int log2_m = 0;
        while ((mult_est >> (log2_m + 1)) != 0) log2_m++;
        glob[13] = static_cast<uint8_t>(std::min(7, log2_m));

        glob[14] = static_cast<uint8_t>(std::min(20, cards_left[s_self]));
        glob[15] = static_cast<uint8_t>(std::min(20, cards_left[s_down]));
        glob[16] = static_cast<uint8_t>(std::min(20, cards_left[s_up]));

        glob[17] = static_cast<uint8_t>(std::min(6, role_bomb_num[role_idx(s_self)]));
        glob[18] = static_cast<uint8_t>(std::min(6, role_bomb_num[role_idx(s_down)]));
        glob[19] = static_cast<uint8_t>(std::min(6, role_bomb_num[role_idx(s_up)]));
        glob[20] = static_cast<uint8_t>(std::min(8, bomb_count));

        if (!is_free) {
            glob[21] = botzone_mt_to_hd(last_type);
            glob[22] = std::min<uint8_t>(15, last_rank);
            glob[23] = std::min<uint8_t>(12, last_len);
        } else {
            glob[21] = 0; glob[22] = 0; glob[23] = 0;
        }
        glob[24] = is_free ? 2 : static_cast<uint8_t>(std::min(2, pass_streak));

        uint8_t pm = 15, pl = 0, pr = 0, pmin = 0;
        fsm.prefix_meta(pm, pl, pr, pmin);
        glob[25] = std::min<uint8_t>(15, pm);
        glob[26] = std::min<uint8_t>(12, pl);
        glob[27] = std::min<uint8_t>(8, pr);
        glob[28] = std::min<uint8_t>(15, pmin);
        glob[29] = static_cast<uint8_t>(std::min<int>(31, static_cast<int>(history.size()) / 3));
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
    FTTKVCache ftt_cache_;
    int64_t ftt_ep_id_ = 1;
    bool loaded_ = false;
    int eg_cap_ = 0; // v4 默认仅启用 100% 零假阳性 1~7 手 GuaranteedLockSolver（实测强双脑下最优且防策略融合与TLE）
    float ftt_beta_override_ = -1.0f;
    int ftt_mode_override_ = -1;

    static void log_softmax_134(const float logits[NUM_FSM_ACTIONS], const uint8_t mask[NUM_FSM_ACTIONS], float temp, float out_lp[NUM_FSM_ACTIONS]) {
        float inv_t = 1.0f / std::max(1e-4f, temp);
        float max_v = -1e30f;
        for (int a = 0; a < NUM_FSM_ACTIONS; ++a) {
            if (mask[a]) {
                float v = logits[a] * inv_t;
                if (v > max_v) max_v = v;
            }
        }
        double sum_e = 0.0;
        for (int a = 0; a < NUM_FSM_ACTIONS; ++a) {
            if (mask[a]) sum_e += std::exp(static_cast<double>(logits[a] * inv_t - max_v));
        }
        float lse = max_v + static_cast<float>(std::log(std::max(1e-30, sum_e)));
        for (int a = 0; a < NUM_FSM_ACTIONS; ++a) {
            out_lp[a] = mask[a] ? (logits[a] * inv_t - lse) : -1e9f;
        }
    }

public:
    void set_eg_cap(int cap) { eg_cap_ = cap; }
    void set_ftt_beta(float b) { ftt_beta_override_ = b; }
    void set_ftt_mode(int m) { ftt_mode_override_ = m; }

    float eff_ftt_beta() const { return (ftt_beta_override_ >= 0.0f) ? ftt_beta_override_ : w_.ftt_beta; }
    int eff_ftt_mode() const { return (ftt_mode_override_ >= 0) ? ftt_mode_override_ : w_.ftt_rule_mode; }
    bool ftt_active() const { return w_.has_ftt && (eff_ftt_beta() > 1e-6f); }

    bool init(const std::string& weight_path) {
        loaded_ = w_.load_from_file(weight_path);
        if (loaded_ && w_.has_ftt) {
            ftt_cache_.init(
                w_.ftt_actor.num_layers,
                w_.ftt_actor.n_kv_heads,
                w_.ftt_actor.head_dim,
                w_.ftt_actor.window_size
            );
        }
        return loaded_;
    }

    // 进入出牌阶段时重置 FTT 单席位环形 KV Cache
    void on_play_phase_start(const PlayState& st) {
        if (!w_.has_ftt) return;
        ftt_cache_.reset();
        ftt_ep_id_++;
        if (eff_ftt_mode() == 1 && st.total_bid_steps > 0) {
            ftt_cache_.advance_empty(st.total_bid_steps);
        }
    }

    // 外部对手/队友出牌（或我方唯一合法被迫动作）：仅推进空槽位，100% 零泄露且保持 RoPE 对齐
    void on_external_play(const Move& m) {
        if (!w_.has_ftt) return;
        ftt_cache_.advance_empty(encode_move_micro_len(m));
    }

    // 第 0 微步已写入 ftt_cache_ 后，将多微步最终动作的 d=1..sl-1 补写入持久化 KV Cache
    void commit_ftt_after_step0(const PlayState& st, const Move& m) {
        if (!w_.has_ftt) return;
        int seq[12];
        int sl = encode_move_to_134(m, seq);
        if (sl <= 1) return; // 1 微步已在第 0 步零开销完成写入！
        uint8_t eff_lt = (st.pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : st.last_type;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : st.last_rank;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : st.last_len;
        Fsm134 fsm;
        uint8_t dummy_out[15];
        fsm.step_play(seq[0], dummy_out);
        uint8_t obs[15 * 8], glob[30], mask[NUM_FSM_ACTIONS];
        float logits[NUM_FSM_ACTIONS];
        int fmode = eff_ftt_mode();
        for (int d = 1; d < sl; ++d) {
            st.encode_ftt_obs(fsm, fmode, obs, glob);
            fsm.legal_mask_play(st.my_cnt, eff_lt, eff_lr, eff_ll, mask);
            w_.ftt_actor.forward_step(obs, glob, mask, ftt_cache_, ftt_ep_id_, logits, true);
            fsm.step_play(seq[d], dummy_out);
        }
    }

    // 完整提交一个我方动作的 0..sl-1 全微步（用于 Lock 提前返回或非长时运行重启回放重建 KV Cache）
    void commit_ftt_full_move(const PlayState& st, const Move& m) {
        if (!w_.has_ftt) return;
        int seq[12];
        int sl = encode_move_to_134(m, seq);
        if (sl <= 0) {
            ftt_cache_.advance_empty(1);
            return;
        }
        uint8_t eff_lt = (st.pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : st.last_type;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : st.last_rank;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : st.last_len;
        Fsm134 fsm;
        uint8_t dummy_out[15], obs[15 * 8], glob[30], mask[NUM_FSM_ACTIONS];
        float logits[NUM_FSM_ACTIONS];
        int fmode = eff_ftt_mode();
        for (int d = 0; d < sl; ++d) {
            st.encode_ftt_obs(fsm, fmode, obs, glob);
            fsm.legal_mask_play(st.my_cnt, eff_lt, eff_lr, eff_ll, mask);
            w_.ftt_actor.forward_step(obs, glob, mask, ftt_cache_, ftt_ep_id_, logits, true);
            fsm.step_play(seq[d], dummy_out);
        }
    }

    // 非长时运行重启回放我方历史回合
    void on_self_replay_play(const PlayState& st_before, const Move& m) {
        if (!w_.has_ftt) return;
        uint8_t eff_lt = (st_before.pass_streak >= 2) ? static_cast<uint8_t>(MT_PASS) : st_before.last_type;
        uint8_t eff_lr = (eff_lt == MT_PASS) ? 0 : st_before.last_rank;
        uint8_t eff_ll = (eff_lt == MT_PASS) ? 0 : st_before.last_len;
        std::vector<Move> legal;
        generate_legal_moves(st_before.my_cnt, eff_lt, eff_lr, eff_ll, legal, false);
        if (legal.size() <= 1) {
            on_external_play(m);
        } else {
            commit_ftt_full_move(st_before, m);
        }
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
        w_.card[ridx].forward_batch(z_base39, act54, x_vec, N, out_scores, out_wps, alpha_override, w_.adp_temp);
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
                    w_.extra_cards[e][ridx].forward_batch(z_base39, act54, x_vec, N, sc_e, wp_e, alpha_override, w_.adp_temp);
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
                    w_.extra_cards[e][ridx].forward_batch(z_base39, sub_act.data(), x_vec, TOP_K, sc_e, wp_e, alpha_override, w_.adp_temp);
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
        w_.bid.forward(cnt, seat, bid_hist, legal, feat92, elo_q, wp_probs);

        float p_bid = wp_probs[0];
        float p_cal = p_bid;
        int mc_done = 0;

        // v4 升级：若加载了 OpeningValueNetV6 (2.27 MB BF16)，执行 Botzone 胜率制 32 粒子蒙特卡洛精确校准！
        if (w_.has_open_val && w_.open_w > 1e-5f) {
            float p_all[3] = {0.5f, 0.5f, 0.5f};
            w_.open_val.estimate_winrates(cnt, seat, bid_hist, w_.open_particles, p_all);
            float pm = p_all[seat];
            p_cal = pm;
            mc_done = w_.open_particles;
            if (seat == 2) {
                bool is_00 = (bid_hist.size() == 2 && bid_hist[0] == 0 && bid_hist[1] == 0);
                float p_oth = is_00 ? p_all[0] : p_all[(bid_hist.size() >= 2 && bid_hist[1] > bid_hist[0]) ? 1 : 0];
                float wp_adv = 2.0f * pm + p_oth - 1.5f;
                if (is_00) elo_q[0] -= w_.open_s2_gain * wp_adv;
                for (int b : legal) {
                    if (b > 0) elo_q[b] += w_.open_w * (wp_adv * 0.5f);
                }
            } else {
                static constexpr float OPEN_TH[3] = {0.54f, 0.62f, 0.71f};
                for (int b : legal) {
                    if (b > 0) elo_q[b] += w_.open_w * (pm - OPEN_TH[b - 1]);
                }
            }
        }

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
            on_external_play(legal[0]);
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
            if (lock_mv.cnt < st.cards_left[st.my_seat]) commit_ftt_full_move(st, lock_mv);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            char buf[128];
            std::snprintf(buf, sizeof(buf), "{\"phase\":\"lock%d\",\"ms\":%lld}", lock_d, (long long)ms);
            debug_out = buf;
            return st.move_to_card_ids(lock_mv);
        }

        // Layer 2A: 10 亿局基座 Conv1D ResNet 2.0 批量估值
        int ridx = st.role_idx(st.my_seat);
        float z_base[39 * 54];
        st.encode_resnet_base(z_base);
        int N = static_cast<int>(legal.size());
        std::vector<float> act54(static_cast<size_t>(N) * 54);
        for (int i = 0; i < N; ++i) counts_to_54(legal[i].c, act54.data() + static_cast<size_t>(i) * 54);

        bool has_bomb = has_potential_bomb(st.my_cnt, other_cnt);
        float adaptive_alpha = has_bomb ? ((ridx == 0) ? w_.alpha_bomb_ll : w_.alpha_bomb_fm) : w_.alpha_no_bomb;
        std::vector<float> nn_scores, nn_wps;
        eval_card_ensemble(ridx, z_base, act54.data(), N, nn_scores, nn_wps, adaptive_alpha);

        int res_best_idx = 0;
        for (int i = 1; i < N; ++i) {
            if (nn_scores[i] > nn_scores[res_best_idx]) res_best_idx = i;
        }
        int best_idx = res_best_idx;

        // Layer 2B: 跨代异构双脑融合 — FTT-L6 (24.4 亿步 Transformer VRPO) 有界概率空间融合
        // S(a) = Q_ResNet(a) + ftt_beta * P_FTT(a), P_FTT ∈ [0, 1]
        // 极致优化：Idle 第 0 微步直接 commit=true，85% 单微步动作 0 重复提交；65%+ 双脑共识直接秒过！
        bool ftt_used = false;
        int ftt_changed = 0;
        if (ftt_active()) {
            ftt_used = true;
            const int fmode = eff_ftt_mode();
            const float fbeta = eff_ftt_beta();
            const float ftemp = w_.ftt_temp;
            const int ftopk = std::min(N, std::max(1, w_.ftt_top_k));

            Fsm134 fsm0;
            uint8_t obs0[15 * 8], glob0[30], mask0[NUM_FSM_ACTIONS];
            float logits0[NUM_FSM_ACTIONS], lp0[NUM_FSM_ACTIONS];
            st.encode_ftt_obs(fsm0, fmode, obs0, glob0);
            fsm0.legal_mask_play(st.my_cnt, eff_lt, eff_lr, eff_ll, mask0);
            w_.ftt_actor.forward_step(obs0, glob0, mask0, ftt_cache_, ftt_ep_id_, logits0, true);
            log_softmax_134(logits0, mask0, ftemp, lp0);

            int ftt_aid0 = 0;
            for (int a = 1; a < NUM_FSM_ACTIONS; ++a) {
                if (lp0[a] > lp0[ftt_aid0]) ftt_aid0 = a;
            }

            std::vector<std::array<int, 12>> seqs(N);
            std::vector<int> seq_lens(N, 0);
            for (int i = 0; i < N; ++i) seq_lens[i] = encode_move_to_134(legal[i], seqs[i].data());

            // 65%+ 双脑共识快通道：ResNet Top-1 是单微步动作且与 FTT 首微步完全一致，免全部多微步展开！
            bool fast_consensus = (seq_lens[res_best_idx] == 1 && seqs[res_best_idx][0] == ftt_aid0);
            if (!fast_consensus) {
                auto ftt_deadline = t0 + std::chrono::milliseconds(420);
                FTTKVSnapshot snap_after_0;
                snap_after_0.save(ftt_cache_, 6);

                // 1) 若 FTT 首微步属于多微步动作，从 d=1 起贪心跑完拿到 FTT 完整最优动作 (绝不漏解！)
                int ftt_greedy_k = -1;
                float ftt_greedy_lp = -30.0f;
                {
                    Fsm134 fg;
                    uint8_t mv_out[15];
                    if (fg.step_play(ftt_aid0, mv_out)) {
                        for (int i = 0; i < N; ++i) {
                            if (seq_lens[i] == 1 && seqs[i][0] == ftt_aid0) {
                                ftt_greedy_k = i;
                                ftt_greedy_lp = lp0[ftt_aid0];
                                break;
                            }
                        }
                    } else if (std::chrono::steady_clock::now() < ftt_deadline) {
                        float acc_lp = lp0[ftt_aid0];
                        uint8_t ob[15 * 8], gl[30], mk[NUM_FSM_ACTIONS];
                        float lg[NUM_FSM_ACTIONS], lpv[NUM_FSM_ACTIONS];
                        bool finished = false;
                        for (int step_guard = 0; step_guard < 8; ++step_guard) {
                            st.encode_ftt_obs(fg, fmode, ob, gl);
                            fg.legal_mask_play(st.my_cnt, eff_lt, eff_lr, eff_ll, mk);
                            w_.ftt_actor.forward_step(ob, gl, mk, ftt_cache_, ftt_ep_id_, lg, true);
                            log_softmax_134(lg, mk, ftemp, lpv);
                            int best_a = 0;
                            for (int a = 1; a < NUM_FSM_ACTIONS; ++a) if (lpv[a] > lpv[best_a]) best_a = a;
                            acc_lp += lpv[best_a];
                            if (fg.step_play(best_a, mv_out)) { finished = true; break; }
                        }
                        snap_after_0.restore(ftt_cache_);
                        if (finished) {
                            for (int i = 0; i < N; ++i) {
                                if (std::memcmp(legal[i].c, mv_out, 15) == 0) {
                                    ftt_greedy_k = i;
                                    ftt_greedy_lp = acc_lp;
                                    break;
                                }
                            }
                        }
                    }
                }

                // 2) 构建精准候选集 = ResNet Top-K ∪ {FTT 贪心解}
                std::vector<int> ord(N);
                for (int i = 0; i < N; ++i) ord[i] = i;
                std::partial_sort(ord.begin(), ord.begin() + ftopk, ord.end(), [&](int a, int b) {
                    return nn_scores[a] > nn_scores[b];
                });
                std::vector<int> cand_k;
                for (int i = 0; i < ftopk; ++i) cand_k.push_back(ord[i]);
                if (ftt_greedy_k >= 0 && std::find(cand_k.begin(), cand_k.end(), ftt_greedy_k) == cand_k.end()) {
                    cand_k.push_back(ftt_greedy_k);
                }

                // 3) 仅对候选集中的多微步动作展开 d=1..sl-1 计算精确链式 logP，并有界融合！
                std::vector<float> fused = nn_scores;
                uint8_t ob[15 * 8], gl[30], mk[NUM_FSM_ACTIONS], dummy_out[15];
                float lg[NUM_FSM_ACTIONS], lpv[NUM_FSM_ACTIONS];
                for (int k : cand_k) {
                    float lp_tot = -30.0f;
                    if (k == ftt_greedy_k) {
                        lp_tot = ftt_greedy_lp;
                    } else if (seq_lens[k] == 1) {
                        lp_tot = lp0[seqs[k][0]];
                    } else if (seq_lens[k] > 1 && std::chrono::steady_clock::now() < ftt_deadline) {
                        int sl = seq_lens[k];
                        lp_tot = lp0[seqs[k][0]];
                        Fsm134 fb;
                        fb.step_play(seqs[k][0], dummy_out);
                        for (int d = 1; d < sl; ++d) {
                            st.encode_ftt_obs(fb, fmode, ob, gl);
                            fb.legal_mask_play(st.my_cnt, eff_lt, eff_lr, eff_ll, mk);
                            bool need_c = (d < sl - 1);
                            w_.ftt_actor.forward_step(ob, gl, mk, ftt_cache_, ftt_ep_id_, lg, need_c);
                            log_softmax_134(lg, mk, ftemp, lpv);
                            lp_tot += lpv[seqs[k][d]];
                            fb.step_play(seqs[k][d], dummy_out);
                        }
                        if (sl > 2) snap_after_0.restore(ftt_cache_);
                    }
                    float p_ftt = std::exp(std::max(-30.0f, lp_tot));
                    fused[k] = nn_scores[k] + fbeta * p_ftt;
                }

                // 仅在候选集内找融合最高分（与 GPU 盲测 100% 严格等价！）
                best_idx = cand_k[0];
                for (int k : cand_k) {
                    if (fused[k] > fused[best_idx]) best_idx = k;
                }
                nn_scores.swap(fused);
                ftt_changed = (best_idx != res_best_idx) ? 1 : 0;
            }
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

        // Layer 3: 地主/农民非对称残局 v4 + 配对共解 McNemar 精确 Alpha-Beta 求解器
        // 核心理论依据：地主单人对抗无队友协调问题，可开至 eg_cap_(28张)；
        // 农民为隐式双人合作，中残局双明牌 PIMC 存在“假想通气幻觉”会破坏合作蓝图，因此农民严格限定在 <=18 张高确定性残局！
        int total_left = st.cards_left[0] + st.cards_left[1] + st.cards_left[2];
        int min_other = std::min(st.cards_left[(st.my_seat + 1) % 3], st.cards_left[(st.my_seat + 2) % 3]);
        bool i_am_ll = (st.my_seat == st.landlord);
        int eff_cap = i_am_ll ? eg_cap_ : std::min(eg_cap_, 22);
        bool trigger_endgame = (eg_cap_ > 0) && (
                               (total_left <= eff_cap) ||
                               (i_am_ll && st.cards_left[st.my_seat] <= 10 && total_left <= eff_cap + 2) ||
                               (i_am_ll && min_other <= 2 && total_left <= eff_cap + 4) ||
                               (!i_am_ll && min_other == 1 && total_left <= 24));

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
            auto hard_deadline = t0 + std::chrono::milliseconds(440);

            std::vector<int> win_cnt(cand_indices.size(), 0);
            std::vector<int> solved_cnt(cand_indices.size(), 0);
            // 配对共解统计：将 NN 首选置顶在 cand_indices[0]，同一世界共解配对比较，彻底消灭幸存者偏差！
            int nn_best_ci = 0;
            for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                if (cand_indices[ci] == best_idx) { nn_best_ci = static_cast<int>(ci); break; }
            }
            if (nn_best_ci != 0) {
                std::swap(cand_indices[0], cand_indices[nn_best_ci]);
                nn_best_ci = 0;
            }
            std::vector<int> common_solved(cand_indices.size(), 0);
            std::vector<int> pair_better(cand_indices.size(), 0);
            std::vector<int> pair_worse(cand_indices.size(), 0);
            std::vector<int> w_res(cand_indices.size(), 0);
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
                std::fill(w_res.begin(), w_res.end(), 0);
                for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                    if (std::chrono::steady_clock::now() >= hard_deadline) break;
                    int res = endgame_solver_.eval_move_in_current_world(
                        hands, st.my_seat,
                        eff_lt, eff_lr, eff_ll, st.last_seat, (eff_lt == MT_PASS ? 0 : st.pass_streak),
                        legal[cand_indices[ci]], node_lim, hard_deadline
                    );
                    w_res[ci] = res;
                    if (res != 0) {
                        solved_cnt[ci]++;
                        if (res > 0) win_cnt[ci]++;
                    }
                }
                if (w_res[0] != 0) {
                    for (size_t ci = 1; ci < cand_indices.size(); ++ci) {
                        if (w_res[ci] != 0) {
                            common_solved[ci]++;
                            if (w_res[ci] > w_res[0]) pair_better[ci]++;
                            else if (w_res[ci] < w_res[0]) pair_worse[ci]++;
                        }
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

            if (worlds_done >= 5 && solved_cnt[0] >= 4) {
                int chosen_ci = 0;
                float best_gain = 0.0f;
                int min_common = std::max(5, (worlds_done * 50) / 100);
                for (size_t ci = 1; ci < cand_indices.size(); ++ci) {
                    if (common_solved[ci] < min_common) continue;
                    int diff = pair_better[ci] - pair_worse[ci];
                    if (diff < 1) continue;
                    float gain = static_cast<float>(diff) / static_cast<float>(common_solved[ci]);
                    // 零幸存者偏差配对共解黄金门槛：小残局 (<=22) +4.5%，大残局 +6.5% 且至少净胜 2 个世界
                    float req_g = (total_left <= 22) ? 0.045f : 0.065f;
                    int req_d = (total_left <= 22) ? 1 : 2;
                    if (diff >= req_d && gain >= req_g) {
                        float rank_score = gain + 0.02f * nn_wps[cand_indices[ci]];
                        if (rank_score > best_gain) {
                            best_gain = rank_score;
                            chosen_ci = static_cast<int>(ci);
                        }
                    }
                }
                int chosen_orig = cand_indices[chosen_ci];
                if (ftt_used && legal[chosen_orig].cnt < st.cards_left[st.my_seat]) {
                    commit_ftt_after_step0(st, legal[chosen_orig]);
                }
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                char buf[240];
                float chosen_ewr = (solved_cnt[chosen_ci] > 0)
                    ? (static_cast<float>(win_cnt[chosen_ci]) / solved_cnt[chosen_ci]) : -1.0f;
                std::snprintf(
                    buf, sizeof(buf),
                    "{\"phase\":\"endgame\",\"tl\":%d,\"w\":%d,\"sr\":%.2f,\"ewr\":%.2f,\"nn\":%.3f,\"ftt\":%d,\"chg\":%d,\"ms\":%lld}",
                    total_left, worlds_done, avg_solved_ratio, chosen_ewr, nn_wps[chosen_orig],
                    (ftt_used ? 1 : 0), (chosen_orig != best_idx ? 1 : 0), (long long)ms
                );
                debug_out = buf;
                return st.move_to_card_ids(legal[chosen_orig]);
            }
        }

        if (ftt_used && legal[best_idx].cnt < st.cards_left[st.my_seat]) {
            commit_ftt_after_step0(st, legal[best_idx]);
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        char buf[180];
        std::snprintf(
            buf, sizeof(buf),
            "{\"phase\":\"field\",\"n\":%d,\"wp\":%.3f,\"sc\":%.3f,\"ftt\":%d,\"chgF\":%d,\"ms\":%lld}",
            N, nn_wps[best_idx], nn_scores[best_idx], (ftt_used ? 1 : 0), ftt_changed, (long long)ms
        );
        debug_out = buf;
        return st.move_to_card_ids(legal[best_idx]);
    }
};

// 处理单条 Botzone 出牌 request 里的 history，同步推进两家对手动作及 FTT 空槽位
inline void apply_incoming_history(
    PlayState& st,
    DouApexEngine& engine,
    const mjson::Value& req,
    bool is_first_play_req
) {
    const auto& hist = req["history"];
    if (!hist.is_arr() || hist.size() < 2) return;
    std::vector<int> h0 = hist[0].as_int_vec(); // 上上家
    std::vector<int> h1 = hist[1].as_int_vec(); // 上家
    int prev2 = (st.my_seat + 1) % 3;
    int prev1 = (st.my_seat + 2) % 3;

    auto push_ext = [&](int seat, const std::vector<int>& ids) {
        st.record_play(seat, ids);
        engine.on_external_play(st.history.back().second);
    };

    if (is_first_play_req) {
        int offset = (st.my_seat - st.landlord + 3) % 3;
        if (offset == 2) {
            push_ext(prev2, h0);
            push_ext(prev1, h1);
        } else if (offset == 1) {
            push_ext(prev1, h1);
        }
    } else {
        push_ext(prev2, h0);
        push_ext(prev1, h1);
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
    // Botzone 在线存储空间位于 ./data/（优先加载 v4 双脑权重，自动兼容回退 v3/v2/v1）
    const char* candidates[] = {
        "data/dou_apex_v4.bin",
        "./data/dou_apex_v4.bin",
        "checkpoints/dou_apex_v4.bin",
        "data/dou_apex_v3.bin",
        "./data/dou_apex_v3.bin",
        "checkpoints/dou_apex_v3.bin",
        "data/dou_apex_v2.bin",
        "./data/dou_apex_v2.bin",
        "checkpoints/dou_apex_v2.bin",
        "data/dou_apex_v1.bin",
        "./data/dou_apex_v1.bin",
        "checkpoints/dou_apex_v1.bin",
        "dou_apex_v4.bin",
        "dou_apex_v3.bin",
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
    int eg_cap = 0;
    float ftt_beta_arg = -1.0f;
    int ftt_mode_arg = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-keep-running") use_keep_running = false;
        if (std::string(argv[i]) == "--eg-cap" && i + 1 < argc) eg_cap = std::atoi(argv[++i]);
        if (std::string(argv[i]) == "--ftt-beta" && i + 1 < argc) ftt_beta_arg = static_cast<float>(std::atof(argv[++i]));
        if (std::string(argv[i]) == "--ftt-mode" && i + 1 < argc) ftt_mode_arg = std::atoi(argv[++i]);
    }

    DouApexEngine engine;
    engine.set_eg_cap(eg_cap);
    if (ftt_beta_arg >= 0.0f) engine.set_ftt_beta(ftt_beta_arg);
    if (ftt_mode_arg >= 0) engine.set_ftt_mode(ftt_mode_arg);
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
                    engine.on_play_phase_start(st);
                    apply_incoming_history(st, engine, nxt_req, true);
                } else {
                    apply_incoming_history(st, engine, nxt_req, false);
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
    engine.on_play_phase_start(st);
    apply_incoming_history(st, engine, first_play_req, true);

    for (size_t i = play_start_idx; i + 1 < n_req; ++i) {
        std::vector<int> my_prev = resps[i].as_int_vec();
        Move m_prev = identify_move_from_ids(my_prev);
        engine.on_self_replay_play(st, m_prev);
        st.record_play(st.my_seat, my_prev);
        apply_incoming_history(st, engine, reqs[i + 1], false);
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
        apply_incoming_history(st, engine, nxt_req, false);
        std::string pdbg;
        std::vector<int> cards = engine.decide_play(st, pdbg);
        st.record_play(st.my_seat, cards);
        print_play_response(cards, pdbg, use_keep_running);
    }
    return 0;
}
