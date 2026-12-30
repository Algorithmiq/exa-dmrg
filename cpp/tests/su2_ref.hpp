// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// Reader for the SU(2) reference tables in tests/data/su2_ref (see SCHEMA.md there): a minimal
// JSON value type and parser — enough for the subset the oracle writes (objects, arrays, numbers,
// strings) — plus the helpers every SU(2) gate needs: locating the directory, and turning an
// exported reduced operator into the engine's (bra sector, ket sector) -> matrix form.
//
// The directory is tests/data/su2_ref, or the one in the environment variable EXA_DMRG_SU2_REF_DIR
// when it is set. A missing table is an error, never a skip.

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_support.hpp"

namespace su2ref {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    enum class Kind { Null, Number, String, Array, Object } kind = Kind::Null;
    double num = 0.0;
    std::string str;
    std::shared_ptr<Array> arr;
    std::shared_ptr<Object> obj;

    const Array& a() const {
        if (kind != Kind::Array)
            throw std::runtime_error("su2ref: not an array");
        return *arr;
    }
    const Object& o() const {
        if (kind != Kind::Object)
            throw std::runtime_error("su2ref: not an object");
        return *obj;
    }
    const Value& operator[](const std::string& key) const {
        const Object& m = o();
        auto it = m.find(key);
        if (it == m.end())
            throw std::runtime_error("su2ref: missing key '" + key + "'");
        return it->second;
    }
    const Value& operator[](std::size_t i) const { return a().at(i); }
    bool has(const std::string& key) const { return kind == Kind::Object && obj->count(key) != 0; }
    double d() const {
        if (kind != Kind::Number)
            throw std::runtime_error("su2ref: not a number");
        return num;
    }
    int i() const { return static_cast<int>(d()); }
    const std::string& s() const {
        if (kind != Kind::String)
            throw std::runtime_error("su2ref: not a string");
        return str;
    }
    std::size_t size() const { return kind == Kind::Array ? arr->size() : obj->size(); }
};

class Parser {
public:
    explicit Parser(std::string text) : t_(std::move(text)) {}

    Value parse() {
        skip();
        Value v = value();
        skip();
        return v;
    }

private:
    std::string t_;
    std::size_t p_ = 0;

    void skip() {
        while (p_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[p_])))
            ++p_;
    }
    char peek() const { return p_ < t_.size() ? t_[p_] : '\0'; }
    void expect(char c) {
        if (peek() != c)
            throw std::runtime_error(std::string("su2ref: expected '") + c + "' at " + std::to_string(p_));
        ++p_;
    }

    Value value() {
        switch (peek()) {
            case '{':
                return object();
            case '[':
                return array();
            case '"': {
                Value v;
                v.kind = Value::Kind::String;
                v.str = string();
                return v;
            }
            case 't':
                p_ += 4;
                return number_from(1.0);
            case 'f':
                p_ += 5;
                return number_from(0.0);
            case 'n':
                p_ += 4;
                return Value{};
            default:
                return number();
        }
    }

    static Value number_from(double x) {
        Value v;
        v.kind = Value::Kind::Number;
        v.num = x;
        return v;
    }

    Value number() {
        const std::size_t start = p_;
        while (p_ < t_.size()
               && (std::isdigit(static_cast<unsigned char>(t_[p_])) || t_[p_] == '+' || t_[p_] == '-' || t_[p_] == '.'
                   || t_[p_] == 'e' || t_[p_] == 'E'))
            ++p_;
        return number_from(std::strtod(t_.substr(start, p_ - start).c_str(), nullptr));
    }

    std::string string() {
        expect('"');
        std::string out;
        while (p_ < t_.size() && t_[p_] != '"') {
            if (t_[p_] == '\\' && p_ + 1 < t_.size()) {
                ++p_;
                out.push_back(t_[p_] == 'n' ? '\n' : t_[p_]);
            }
            else {
                out.push_back(t_[p_]);
            }
            ++p_;
        }
        expect('"');
        return out;
    }

    Value array() {
        Value v;
        v.kind = Value::Kind::Array;
        v.arr = std::make_shared<Array>();
        expect('[');
        skip();
        if (peek() == ']') {
            ++p_;
            return v;
        }
        while (true) {
            skip();
            v.arr->push_back(value());
            skip();
            if (peek() == ',') {
                ++p_;
                continue;
            }
            expect(']');
            return v;
        }
    }

    Value object() {
        Value v;
        v.kind = Value::Kind::Object;
        v.obj = std::make_shared<Object>();
        expect('{');
        skip();
        if (peek() == '}') {
            ++p_;
            return v;
        }
        while (true) {
            skip();
            const std::string key = string();
            skip();
            expect(':');
            skip();
            v.obj->emplace(key, value());
            skip();
            if (peek() == ',') {
                ++p_;
                continue;
            }
            expect('}');
            return v;
        }
    }
};

// The directory of the tables.
inline std::string dir() {
    if (const char* env = std::getenv("EXA_DMRG_SU2_REF_DIR"))
        return env;
    return exa_dmrg_test::data_file("su2_ref");
}

// Load one table.
inline Value load(const std::string& name) {
    const std::string path = dir() + "/" + name;
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("reference table " + path + " is missing");
    std::stringstream buf;
    buf << f.rdbuf();
    return Parser(buf.str()).parse();
}

// A sector key "N,2S" of the exported tables.
struct Sector {
    int n = 0;
    int two_s = 0;
    bool operator<(const Sector& o) const { return n != o.n ? n < o.n : two_s < o.two_s; }
};

inline Sector sector(const std::string& key) {
    Sector s;
    std::sscanf(key.c_str(), "%d,%d", &s.n, &s.two_s);
    return s;
}

// One exported reduced operator: its rank, its particle-number shift and its dense blocks.
struct ReducedOp {
    int two_k = 0;
    int dn = 0;
    std::map<std::pair<Sector, Sector>, std::vector<std::vector<double>>> blocks;
};

inline ReducedOp reduced_op(const Value& v) {
    ReducedOp op;
    op.two_k = v["two_k"].i();
    op.dn = v["dn"].i();
    for (const Value& b : v["blocks"].a()) {
        std::vector<std::vector<double>> m;
        for (const Value& row : b["data"].a()) {
            std::vector<double> r;
            for (const Value& x : row.a())
                r.push_back(x.d());
            m.push_back(std::move(r));
        }
        op.blocks[{sector(b["bra"].s()), sector(b["ket"].s())}] = std::move(m);
    }
    return op;
}

} // namespace su2ref
