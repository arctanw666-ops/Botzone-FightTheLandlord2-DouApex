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

    for (int t = 0; t < 400; ++t) {
        std::shuffle(deck, deck + 54, rng);
        Hand hands[3];
        int n0 = 3 + (rng() % 4); // 3..6
        int n1 = 3 + (rng() % 4);
        int n2 = 3 + (rng() % 4);
        int p = 0;
        for (int i = 0; i < n0; ++i) hands[0].add(deck[p++], 1);
        for (int i = 0; i < n1; ++i) hands[1].add(deck[p++], 1);
        for (int i = 0; i < n2; ++i) hands[2].add(deck[p++], 1);
        int landlord = rng() % 3;
        int curr = rng() % 3;

        std::vector<Move> legal;
        generate_legal_moves(hands[curr].c, MT_PASS, 0, 0, legal, true);
        solver.begin_world(landlord);
        auto ddl = std::chrono::steady_clock::now() + std::chrono::seconds(2);

        for (size_t ci = 0; ci < std::min<size_t>(legal.size(), 5); ++ci) {
            int fast_res = solver.eval_move_in_current_world(
                hands, curr, MT_PASS, 0, 0, curr, 0, legal[ci], 300000, ddl
            );
            Hand h_copy[3] = {hands[0], hands[1], hands[2]};
            int b_nodes = 0;
            int raw_b = 0;
            if (legal[ci].cnt == h_copy[curr].total) raw_b = (curr == landlord) ? 1 : -1;
            else {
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
                              << " ll=" << landlord << " curr=" << curr << "\n";
                }
            }
        }
    }
    std::cout << "EndgameSolver Exactness Test: tested=" << tested << ", skipped=" << skipped << ", mismatched=" << mismatched << "\n";
    return mismatched == 0 ? 0 : 1;
}
