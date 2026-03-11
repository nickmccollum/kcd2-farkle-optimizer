#pragma once
#include <array>
#include <string>
#include <vector>

struct Die {
    std::string key;
    std::string name;
    std::array<float, 6> probs{};   // P(face i+1) for i in 0..5; sums to ~1.0
    std::array<int, 6> weights{};   // Original integer weights from game data
    bool is_joker{false};
    std::string id;
};

// Load all dice from a dice.yaml file produced by extract_dice_from_pak.py.
std::vector<Die> load_dice_yaml(const std::string &path);
