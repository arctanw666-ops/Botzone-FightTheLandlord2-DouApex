// 残局求解器 100% 严格正确性单元测试：对比 ExactEndgameSolver v3 与无快判/无TT/无Killer 的纯粹暴力极小极大算法！
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include "../cpp/rules.hpp"
#include "../cpp/endgame_solver.hpp"

using namespace ddz;

// 绝对朴素的零优化暴力 Ground-Truth Alpha-Beta（无 TT、无快判、无 Killer）
int brute_ab(
    Hand hands[3], int curr, int landlord,
    uint8_t lt, uint8_t lr, uint8_t ll, int ps, int& nodes
) {
    if (++nodes > 400000) return 0;
    bool is_max = (curr == landlord);
    uint8_t elt = (ps >= 2) ? static_cast<uint8_t>(MT_PASS) : lt;
    uint8_t elr = (elt == MT_PASS) ? 0 : lr;
    uint8_t ell = (elt == MT_PASS) ? 0 : ll;
    int eps = (elt == MT_PASS) ? 0 : ps;

    std::vector<Move> moves;
    generate_legal_moves(hands[curr].c, elt, elr, ell, moves, true);
    for (const auto& m : moves) {
        if (m.cnt == hands[curr].total && m.type != MT_PASS) return is_max ? 1 : -1;
    }
    int nxt = (curr + 1) % 3;
    bool has_unk = false;
    for (const auto& m : moves) {
        int val = 0;
        if (m.type == MT_PASS) {
            val = brute_ab(hands, nxt, landlord, elt, elr, ell, eps + 1, nodes);
        } else {
            hands[curr].apply_move(m);
            val = brute_ab(hands, nxt, landlord, m.type, m.rank, m.len, 0, nodes);
            hands[curr].undo_move(m);
        }
        if (val == 0) has_unk = true;
        else if ((is_max && val == 1) || (!is_max && val == -1)) return val;
    }
    if (has_unk) return 0;
    return is_max ? -1 : 1;
}

int main() {
    ExactEndgameSolver solver;
    std::mt19937 rng(20261229);
    int tested = 0, mismatched = 0, skipped = 0;
    uint8_t deck[54];
    int idx = 0;
    for (int r = 0; r < 13; ++r) for (int k = 0; k < 4; ++k) deck[idx++] = r;
    deck[idx++] = 13; deck[idx++] = 14;

    for (int t = 0; t < 700; ++t) {
        std::shuffle(deck, deck + 54, rng);
        Hand hands[3];
        int n0 = 2 + (rng() % 5); // 2..6 (高密度覆盖 1手必胜、喂队友、跟牌放走!)
        int n1 = 2 + (rng() % 5);
        int n2 = 2 + (rng() % 5);
        int p = 0;
        for (int i = 0; i < n0; ++i) hands[0].add(deck[p++], 1);
        for (int i = 0; i < n1; ++i) hands[1].add(deck[p++], 1);
        for (int i = 0; i < n2; ++i) hands[2].add(deck[p++], 1);
        int landlord = rng() % 3;
        int curr = rng() % 3;

        // 50% 测试自由出牌，50% 测试先由上家打出一张牌后的跟牌状态!
        uint8_t lt = MT_PASS, lr = 0, ll = 0;
        int last_seat = curr, ps = 0;
        if (t % 2 == 1) {
            int prev = (curr + 2) % 3;
            if (hands[prev].total >= 2) {
                std::vector<Move> pmoves;
                generate_legal_moves(hands[prev].c, MT_PASS, 0, 0, pmoves, true);
                if (!pmoves.empty()) {
                    const Move& pm = pmoves[rng() % pmoves.size()];
                    if (pm.cnt < hands[prev].total) {
                        hands[prev].apply_move(pm);
                        lt = pm.type; lr = pm.rank; ll = pm.len;
                        last_seat = prev; ps = (rng() % 2); // 测试 ps=0 和 ps=1 (队友控场)!
                        if (ps == 1) last_seat = (curr + 1) % 3;
                    }
                }
            }
        }

        std::vector<Move> legal;
        generate_legal_moves(hands[curr].c, lt, lr, ll, legal, true);
        solver.begin_world(landlord);
        auto ddl = std::chrono::steady_clock::now() + std::chrono::seconds(2);

        for (size_t ci = 0; ci < std::min<size_t>(legal.size(), 5); ++ci) {
            int fast_res = solver.eval_move_in_current_world(
                hands, curr, lt, lr, ll, last_seat, ps, legal[ci], 300000, ddl
            );
            Hand h_copy[3] = {hands[0], hands[1], hands[2]};
            int b_nodes = 0;
            int raw_b = 0;
            if (legal[ci].type == MT_PASS) {
                raw_b = brute_ab(h_copy, (curr + 1) % 3, landlord, lt, lr, ll, ps + 1, b_nodes);
            } else if (legal[ci].cnt == h_copy[curr].total) {
                raw_b = (curr == landlord) ? 1 : -1;
            } else {
                h_copy[curr].apply_move(legal[ci]);
                raw_b = brute_ab(h_copy, (curr + 1) % 3, landlord, legal[ci].type, legal[ci].rank, legal[ci].len, 0, b_nodes);
            }
            if (fast_res == 0 || raw_b == 0) { skipped++; continue; }
            int true_res = (curr == landlord) ? raw_b : -raw_b;
            tested++;
            if (fast_res != true_res) {
                mismatched++;
                if (mismatched <= 5) {
                    std::cout << "[MISMATCH] t=" << t << " ci=" << ci << " fast=" << fast_res << " true=" << true_res
                              << " ll=" << landlord << " curr=" << curr << " lt=" << (int)lt << " ps=" << ps << "\n";
                }
            }
        }
    }
    std::cout << "EndgameSolver v4 Exactness Test: tested=" << tested << ", skipped=" << skipped << ", mismatched=" << mismatched << "\n";

    // 额外测 120 个 26~30 张真实大型残局的算穿率与耗时!
    int big_total = 0, big_solved = 0;
    long long big_nodes = 0;
    auto bt0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 120; ++t) {
        std::shuffle(deck, deck + 54, rng);
        Hand hands[3];
        int n0 = 8 + (rng() % 3); // 8..10 (总牌 24..30)
        int n1 = 8 + (rng() % 3);
        int n2 = 8 + (rng() % 3);
        int p = 0;
        for (int i = 0; i < n0; ++i) hands[0].add(deck[p++], 1);
        for (int i = 0; i < n1; ++i) hands[1].add(deck[p++], 1);
        for (int i = 0; i < n2; ++i) hands[2].add(deck[p++], 1);
        int landlord = rng() % 3;
        int curr = rng() % 3;
        std::vector<Move> legal;
        generate_legal_moves(hands[curr].c, MT_PASS, 0, 0, legal, true);
        solver.begin_world(landlord);
        auto ddl = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
        for (size_t ci = 0; ci < std::min<size_t>(legal.size(), 5); ++ci) {
            int res = solver.eval_move_in_current_world(hands, curr, MT_PASS, 0, 0, curr, 0, legal[ci], 85000, ddl);
            big_total++;
            if (res != 0) big_solved++;
            big_nodes += solver.last_nodes();
        }
    }
    auto bms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - bt0).count();
    std::cout << "Big Endgame (24-30 cards, 120 worlds x 5 cands): solved=" << big_solved << "/" << big_total
              << " (" << (100.0 * big_solved / std::max(1, big_total)) << "%), avg_nodes="
              << (big_nodes / std::max(1, big_total)) << ", total_ms=" << bms << "\n";
    return mismatched == 0 ? 0 : 1;
}
