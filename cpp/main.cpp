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

#include "rules.hpp"
#include "nn_engine.hpp"
#include "endgame_solver.hpp"
#include "mini_json.hpp"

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
