#pragma once
// DouApex 必胜锁死求解器 (Guaranteed-Win Lock) + 零分配共享置换表高速残局 Alpha-Beta 求解器

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

#include "rules.hpp"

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
