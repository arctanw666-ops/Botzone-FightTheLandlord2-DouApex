#pragma once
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
