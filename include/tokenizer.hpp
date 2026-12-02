#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanoinfer {

class GPT2Tokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<uint64_t, int> bpe_ranks;

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    GPT2Tokenizer() { init_byte_maps(); }

    static std::string codepoint_to_utf8(uint32_t cp) {
        std::string out;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return out;
    }

    void init_byte_maps() {
        bool is_direct[256]{};
        for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            std::string u = codepoint_to_utf8(cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
        }
    }

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open tokenizer file: " + path);

        uint32_t magic = 0, vocab_sz = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&vocab_sz), 4);
        if (magic != 0x544F4B4E) throw std::runtime_error("Invalid tokenizer magic");

        id_to_token.resize(vocab_sz);
        token_to_id.reserve(vocab_sz * 2);
        for (uint32_t i = 0; i < vocab_sz; ++i) {
            uint16_t len = 0;
            f.read(reinterpret_cast<char*>(&len), 2);
            std::string tok(len, '\0');
            f.read(tok.data(), len);
            id_to_token[i] = tok;
            token_to_id[tok] = static_cast<int>(i);
        }

        uint32_t num_merges = 0;
        f.read(reinterpret_cast<char*>(&num_merges), 4);
        bpe_ranks.reserve(num_merges * 2);
        for (uint32_t r = 0; r < num_merges; ++r) {
            uint16_t la = 0, lb = 0;
            f.read(reinterpret_cast<char*>(&la), 2);
            f.read(reinterpret_cast<char*>(&lb), 2);
            std::string a(la, '\0'), b(lb, '\0');
            f.read(a.data(), la);
            f.read(b.data(), lb);
            auto ita = token_to_id.find(a);
            auto itb = token_to_id.find(b);
            if (ita != token_to_id.end() && itb != token_to_id.end()) {
                uint64_t key = (static_cast<uint64_t>(ita->second) << 32) | static_cast<uint32_t>(itb->second);
                bpe_ranks[key] = static_cast<int>(r);
            }
        }
    }

    static bool is_alpha(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0x80);
    }
    static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

    // Pre-tokenization matching GPT-2 regex chunks
    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<std::string> chunks;
        size_t i = 0, n = text.size();
        while (i < n) {
            // Check contractions: 's, 't, 're, 've, 'm, 'll, 'd
            if (text[i] == '\'' && i + 1 < n) {
                char c1 = text[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    chunks.push_back(text.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    std::string two = text.substr(i + 1, 2);
                    if (two == "re" || two == "ve" || two == "ll") {
                        chunks.push_back(text.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }

            // Optional leading single space before word/number/punct
            size_t start = i;
            if (text[i] == ' ' && i + 1 < n && !is_space(static_cast<unsigned char>(text[i + 1]))) {
                size_t j = i + 1;
                unsigned char nc = static_cast<unsigned char>(text[j]);
                if (is_alpha(nc)) {
                    while (j < n && is_alpha(static_cast<unsigned char>(text[j]))) ++j;
                    chunks.push_back(text.substr(start, j - start));
                    i = j;
                    continue;
                }
                if (is_digit(nc)) {
                    while (j < n && is_digit(static_cast<unsigned char>(text[j]))) ++j;
                    chunks.push_back(text.substr(start, j - start));
                    i = j;
                    continue;
                }
                while (j < n) {
                    unsigned char uc = static_cast<unsigned char>(text[j]);
                    if (is_space(uc) || is_alpha(uc) || is_digit(uc)) break;
                    ++j;
                }
                chunks.push_back(text.substr(start, j - start));
                i = j;
                continue;
            }

            unsigned char c = static_cast<unsigned char>(text[i]);
            if (is_alpha(c)) {
                size_t j = i + 1;
                while (j < n && is_alpha(static_cast<unsigned char>(text[j]))) ++j;
                chunks.push_back(text.substr(start, j - start));
                i = j;
            } else if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && is_digit(static_cast<unsigned char>(text[j]))) ++j;
                chunks.push_back(text.substr(start, j - start));
                i = j;
            } else if (is_space(c)) {
                size_t j = i + 1;
                while (j < n && is_space(static_cast<unsigned char>(text[j]))) ++j;
                // Mimic \s+(?!\S)|\s+ : if followed by non-space and >1 spaces, split last space
                if (j - start > 1 && j < n) {
                    chunks.push_back(text.substr(start, j - start - 1));
                    i = j - 1;
                } else {
                    chunks.push_back(text.substr(start, j - start));
                    i = j;
                }
            } else {
                size_t j = i + 1;
                while (j < n) {
                    unsigned char uc = static_cast<unsigned char>(text[j]);
                    if (is_space(uc) || is_alpha(uc) || is_digit(uc)) break;
                    ++j;
                }
                chunks.push_back(text.substr(start, j - start));
                i = j;
            }
        }
        return chunks;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        for (const auto& chunk : pretokenize(text)) {
            std::vector<int> word;
            word.reserve(chunk.size());
            for (unsigned char b : chunk) {
                auto it = token_to_id.find(byte_to_utf8[b]);
                if (it != token_to_id.end()) word.push_back(it->second);
            }
            while (word.size() > 1) {
                int best_rank = std::numeric_limits<int>::max();
                size_t best_pos = std::numeric_limits<size_t>::max();
                for (size_t i = 0; i + 1 < word.size(); ++i) {
                    uint64_t key = (static_cast<uint64_t>(word[i]) << 32) | static_cast<uint32_t>(word[i + 1]);
                    auto it = bpe_ranks.find(key);
                    if (it != bpe_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_pos = i;
                    }
                }
                if (best_pos == std::numeric_limits<size_t>::max()) break;
                int merged_id = token_to_id.at(id_to_token[word[best_pos]] + id_to_token[word[best_pos + 1]]);
                word[best_pos] = merged_id;
                word.erase(word.begin() + best_pos + 1);
            }
            ids.insert(ids.end(), word.begin(), word.end());
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string raw;
        for (int id : ids) {
            if (id >= 0 && id < static_cast<int>(id_to_token.size())) raw += id_to_token[id];
        }
        std::string out;
        out.reserve(raw.size());
        size_t i = 0;
        while (i < raw.size()) {
            unsigned char c = static_cast<unsigned char>(raw[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            std::string ch = raw.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
            else out += ch;
            i += len;
        }
        return out;
    }
};

} // namespace nanoinfer
