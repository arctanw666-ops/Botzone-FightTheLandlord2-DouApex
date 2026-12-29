#pragma once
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

#include "rules.hpp"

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
