#include "dice.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>

// Minimal dice.yaml parser.
// Expected format (produced by extract_dice_from_pak.py):
//
//   metadata:
//     source: ...
//   dice:
//     some_key:
//       name: "Display Name"
//       weights: [w1, w2, w3, w4, w5, w6]
//       special: joker        # optional
//       id: "uuid"            # optional

static std::string trim(const std::string &s)
{
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static int indent_of(const std::string &line)
{
    int n = 0;
    for (char c : line) {
        if (c == ' ') ++n;
        else break;
    }
    return n;
}

std::vector<Die> load_dice_yaml(const std::string &path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);

    std::vector<Die> dice;
    bool in_dice_section = false;
    Die current;
    bool have_current = false;

    auto flush = [&]() {
        if (!have_current) return;
        // Check we have at least one non-zero probability
        float total = 0.f;
        for (float p : current.probs) total += p;
        if (total > 0.f && !current.name.empty())
            dice.push_back(current);
        current = {};
        have_current = false;
    };

    for (std::string raw_line; std::getline(f, raw_line);) {
        // Strip comments
        auto hash = raw_line.find('#');
        if (hash != std::string::npos) raw_line = raw_line.substr(0, hash);

        std::string line = trim(raw_line);
        if (line.empty()) continue;

        int indent = indent_of(raw_line);

        // Top-level section markers
        if (indent == 0) {
            if (line == "dice:") { in_dice_section = true; }
            else { flush(); in_dice_section = false; }
            continue;
        }

        if (!in_dice_section) continue;

        if (indent == 2) {
            // New die key  (e.g. "  die_aranka:")
            flush();
            std::string key = line;
            if (!key.empty() && key.back() == ':') key.pop_back();
            current.key = key;
            have_current = true;
            continue;
        }

        if (indent == 4 && have_current) {
            // Die property (e.g. "    name: "Aranka's Die"")
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string prop = trim(line.substr(0, colon));
            std::string val  = trim(line.substr(colon + 1));

            if (prop == "name") {
                // Strip surrounding quotes
                if (val.size() >= 2 && val.front() == '"' && val.back() == '"')
                    val = val.substr(1, val.size() - 2);
                current.name = val;
            } else if (prop == "weights") {
                // e.g. "[6, 1, 6, 1, 6, 1]"
                std::string inner = val;
                if (!inner.empty() && inner.front() == '[') inner = inner.substr(1);
                if (!inner.empty() && inner.back()  == ']') inner.pop_back();
                std::replace(inner.begin(), inner.end(), ',', ' ');
                std::istringstream ss(inner);
                std::vector<int> w;
                int x;
                while (ss >> x) w.push_back(x);
                if (w.size() == 6) {
                    for (int i = 0; i < 6; ++i)
                        current.weights[i] = w[i];
                    float total = 0.f;
                    for (int wi : w) total += static_cast<float>(wi);
                    for (int i = 0; i < 6; ++i)
                        current.probs[i] = (total > 0.f)
                            ? static_cast<float>(w[i]) / total : 0.f;
                }
            } else if (prop == "special") {
                current.is_joker = (val == "joker");
            } else if (prop == "id") {
                if (val.size() >= 2 && val.front() == '"' && val.back() == '"')
                    val = val.substr(1, val.size() - 2);
                current.id = val;
            }
        }
    }
    flush();
    return dice;
}
