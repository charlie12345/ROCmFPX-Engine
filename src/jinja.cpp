// Copyright (c) ROCmFPX-Engine contributors. MIT License.
// Standalone, zero-dependency Jinja2 chat-template renderer for Hugging Face & GGUF LLMs.

#include "win_compat.h"

#include "rocmfpx/jinja.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocmfpx {

namespace {

// -----------------------------------------------------------------------------
// 1. Dynamic Jinja Value (JVal) with insertion-ordered dicts & mutable namespaces
// -----------------------------------------------------------------------------

struct JVal;
using JList = std::vector<JVal>;

struct JDict {
    std::vector<std::string> keys;
    std::vector<JVal>        vals;

    const JVal * find(const std::string & k) const;
    JVal *       find(const std::string & k);
    void         set(const std::string & k, JVal v);
    bool         erase(const std::string & k);
    bool         contains(const std::string & k) const { return find(k) != nullptr; }
};

struct JMacroDef {
    std::string                                        name;
    std::vector<std::string>                           param_names;
    std::vector<std::shared_ptr<struct Expr>>          param_defaults;
    std::vector<std::shared_ptr<struct Stmt>>          body;
};

struct JVal {
    enum Kind {
        UNDEF = 0,
        NONE,
        BOOL,
        INT,
        FLOAT,
        STR,
        LIST,
        DICT,
        NAMESPACE,
        MACRO,
        BUILTIN_JSON,
    };

    Kind                       kind = UNDEF;
    bool                       bval = false;
    int64_t                    ival = 0;
    double                     dval = 0.0;
    std::string                sval;
    std::shared_ptr<JList>     lval;
    std::shared_ptr<JDict>     mval;
    std::shared_ptr<JMacroDef> macro;

    static JVal make_undef() { return JVal{}; }
    static JVal make_none()  { JVal v; v.kind = NONE; return v; }
    static JVal make_bool(bool b) { JVal v; v.kind = BOOL; v.bval = b; return v; }
    static JVal make_int(int64_t i) { JVal v; v.kind = INT; v.ival = i; v.dval = (double) i; return v; }
    static JVal make_float(double d) { JVal v; v.kind = FLOAT; v.dval = d; return v; }
    static JVal make_str(std::string s) { JVal v; v.kind = STR; v.sval = std::move(s); return v; }
    static JVal make_list(JList xs = {}) {
        JVal v; v.kind = LIST; v.lval = std::make_shared<JList>(std::move(xs)); return v;
    }
    static JVal make_dict() {
        JVal v; v.kind = DICT; v.mval = std::make_shared<JDict>(); return v;
    }
    static JVal make_namespace() {
        JVal v; v.kind = NAMESPACE; v.mval = std::make_shared<JDict>(); return v;
    }
    static JVal make_macro(std::shared_ptr<JMacroDef> m) {
        JVal v; v.kind = MACRO; v.macro = std::move(m); return v;
    }
    static JVal make_builtin_json() {
        JVal v; v.kind = BUILTIN_JSON; return v;
    }

    bool is_undef() const { return kind == UNDEF; }
    bool is_none()  const { return kind == NONE; }
    bool is_num()   const { return kind == INT || kind == FLOAT; }
    bool is_str()   const { return kind == STR; }
    bool is_list()  const { return kind == LIST; }
    bool is_dict()  const { return kind == DICT || kind == NAMESPACE; }

    double as_double() const {
        if (kind == FLOAT) return dval;
        if (kind == INT)   return (double) ival;
        if (kind == BOOL)  return bval ? 1.0 : 0.0;
        if (kind == STR)   return std::strtod(sval.c_str(), nullptr);
        return 0.0;
    }

    int64_t as_int() const {
        if (kind == INT)   return ival;
        if (kind == FLOAT) return (int64_t) dval;
        if (kind == BOOL)  return bval ? 1 : 0;
        if (kind == STR)   return std::strtoll(sval.c_str(), nullptr, 10);
        return 0;
    }

    bool truthy() const {
        switch (kind) {
            case UNDEF:
            case NONE:      return false;
            case BOOL:      return bval;
            case INT:       return ival != 0;
            case FLOAT:     return dval != 0.0 && !std::isnan(dval);
            case STR:       return !sval.empty();
            case LIST:      return lval && !lval->empty();
            case DICT:      return mval && !mval->keys.empty();
            case NAMESPACE: return true;
            case MACRO:
            case BUILTIN_JSON: return true;
        }
        return false;
    }

    std::string to_string() const {
        switch (kind) {
            case UNDEF: return "";
            case NONE:  return "None";
            case BOOL:  return bval ? "True" : "False";
            case INT:   return std::to_string(ival);
            case FLOAT: {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", dval);
                return buf;
            }
            case STR:   return sval;
            case LIST:
            case DICT:
            case NAMESPACE: return json_dump(to_json());
            default:    return "";
        }
    }

    Json to_json() const {
        switch (kind) {
            case UNDEF:
            case NONE:  return Json::make_null();
            case BOOL:  return Json::make_bool(bval);
            case INT:   return Json::make_int(ival);
            case FLOAT: return Json::make_num(dval);
            case STR:   return Json::make_str(sval);
            case LIST: {
                Json a = Json::make_arr();
                if (lval) {
                    a.arr.reserve(lval->size());
                    for (const auto & el : *lval) a.arr.push_back(el.to_json());
                }
                return a;
            }
            case DICT:
            case NAMESPACE: {
                Json o = Json::make_obj();
                if (mval) {
                    for (size_t i = 0; i < mval->keys.size(); ++i) {
                        o.set(mval->keys[i], mval->vals[i].to_json());
                    }
                }
                return o;
            }
            default: return Json::make_null();
        }
    }

    static JVal from_json(const Json & j) {
        switch (j.type) {
            case Json::J_NULL: return make_none();
            case Json::J_BOOL: return make_bool(j.bval);
            case Json::J_NUM: {
                if (std::isfinite(j.nval) && std::floor(j.nval) == j.nval &&
                    j.nval >= -9007199254740992.0 && j.nval <= 9007199254740992.0) {
                    return make_int(j.ival);
                }
                return make_float(j.nval);
            }
            case Json::J_STR:  return make_str(j.sval);
            case Json::J_ARR: {
                JList xs;
                xs.reserve(j.arr.size());
                for (const auto & el : j.arr) xs.push_back(from_json(el));
                return make_list(std::move(xs));
            }
            case Json::J_OBJ: {
                JVal d = make_dict();
                for (size_t i = 0; i < j.keys.size(); ++i) {
                    d.mval->set(j.keys[i], from_json(j.vals[i]));
                }
                return d;
            }
        }
        return make_none();
    }
};

const JVal * JDict::find(const std::string & k) const {
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) return &vals[i];
    }
    return nullptr;
}

JVal * JDict::find(const std::string & k) {
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) return &vals[i];
    }
    return nullptr;
}

void JDict::set(const std::string & k, JVal v) {
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) {
            vals[i] = std::move(v);
            return;
        }
    }
    keys.push_back(k);
    vals.push_back(std::move(v));
}

bool JDict::erase(const std::string & k) {
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) {
            keys.erase(keys.begin() + (ptrdiff_t) i);
            vals.erase(vals.begin() + (ptrdiff_t) i);
            return true;
        }
    }
    return false;
}

// Pretty/canonical JSON serializer matching Python's json.dumps(..., ensure_ascii=..., indent=..., sort_keys=...)
std::string json_escape_opts(const std::string & s, bool ensure_ascii) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else if (ensure_ascii && c >= 0x80) {
                    // Decode UTF-8 codepoint -> \uXXXX (or surrogate pair)
                    uint32_t cp = 0;
                    size_t extra = 0;
                    if ((c & 0xE0) == 0xC0)      { cp = c & 0x1F; extra = 1; }
                    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
                    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
                    if (extra > 0 && i + extra < s.size()) {
                        for (size_t k = 1; k <= extra; ++k) {
                            cp = (cp << 6) | ((unsigned char) s[i + k] & 0x3Fu);
                        }
                        i += extra;
                        char buf[16];
                        if (cp <= 0xFFFF) {
                            std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                            out += buf;
                        } else {
                            cp -= 0x10000;
                            uint32_t hi = 0xD800 + (cp >> 10);
                            uint32_t lo = 0xDC00 + (cp & 0x3FF);
                            std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
                            out += buf;
                        }
                    } else {
                        out.push_back((char) c);
                    }
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string dump_jval_json(const JVal & v, bool ensure_ascii, int indent, bool sort_keys, int depth = 0) {
    auto nl_pad = [&](int d) -> std::string {
        if (indent < 0) return "";
        return "\n" + std::string((size_t) (d * indent), ' ');
    };
    switch (v.kind) {
        case JVal::UNDEF:
        case JVal::NONE:  return "null";
        case JVal::BOOL:  return v.bval ? "true" : "false";
        case JVal::INT:   return std::to_string(v.ival);
        case JVal::FLOAT: {
            if (!std::isfinite(v.dval)) return "null";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.15g", v.dval);
            return buf;
        }
        case JVal::STR:   return json_escape_opts(v.sval, ensure_ascii);
        case JVal::LIST: {
            if (!v.lval || v.lval->empty()) return "[]";
            std::string out = "[";
            for (size_t i = 0; i < v.lval->size(); ++i) {
                if (i > 0) out += (indent >= 0) ? "," : ", ";
                if (indent >= 0) out += nl_pad(depth + 1);
                out += dump_jval_json((*v.lval)[i], ensure_ascii, indent, sort_keys, depth + 1);
            }
            if (indent >= 0) out += nl_pad(depth);
            out.push_back(']');
            return out;
        }
        case JVal::DICT:
        case JVal::NAMESPACE: {
            if (!v.mval || v.mval->keys.empty()) return "{}";
            std::vector<size_t> order(v.mval->keys.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            if (sort_keys) {
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return v.mval->keys[a] < v.mval->keys[b];
                });
            }
            std::string out = "{";
            for (size_t oi = 0; oi < order.size(); ++oi) {
                const size_t idx = order[oi];
                if (oi > 0) out += (indent >= 0) ? "," : ", ";
                if (indent >= 0) out += nl_pad(depth + 1);
                out += json_escape_opts(v.mval->keys[idx], ensure_ascii);
                out += ": ";
                out += dump_jval_json(v.mval->vals[idx], ensure_ascii, indent, sort_keys, depth + 1);
            }
            if (indent >= 0) out += nl_pad(depth);
            out.push_back('}');
            return out;
        }
        default: return "null";
    }
}

bool jval_equal(const JVal & a, const JVal & b) {
    if (a.kind == b.kind) {
        switch (a.kind) {
            case JVal::UNDEF:
            case JVal::NONE:  return true;
            case JVal::BOOL:  return a.bval == b.bval;
            case JVal::INT:   return a.ival == b.ival;
            case JVal::FLOAT: return a.dval == b.dval;
            case JVal::STR:   return a.sval == b.sval;
            case JVal::LIST:
                if (!a.lval || !b.lval || a.lval->size() != b.lval->size()) return false;
                for (size_t i = 0; i < a.lval->size(); ++i) {
                    if (!jval_equal((*a.lval)[i], (*b.lval)[i])) return false;
                }
                return true;
            case JVal::DICT:
            case JVal::NAMESPACE:
                if (!a.mval || !b.mval || a.mval->keys.size() != b.mval->keys.size()) return false;
                for (size_t i = 0; i < a.mval->keys.size(); ++i) {
                    const JVal * bv = b.mval->find(a.mval->keys[i]);
                    if (!bv || !jval_equal(a.mval->vals[i], *bv)) return false;
                }
                return true;
            default: return false;
        }
    }
    if ((a.is_num() || a.kind == JVal::BOOL) && (b.is_num() || b.kind == JVal::BOOL)) {
        return a.as_double() == b.as_double();
    }
    return false;
}

int jval_compare(const JVal & a, const JVal & b) {
    if (a.is_str() && b.is_str()) {
        int c = a.sval.compare(b.sval);
        return (c < 0) ? -1 : (c > 0 ? 1 : 0);
    }
    if ((a.is_num() || a.kind == JVal::BOOL) && (b.is_num() || b.kind == JVal::BOOL)) {
        double da = a.as_double(), db = b.as_double();
        return (da < db) ? -1 : (da > db ? 1 : 0);
    }
    return a.to_string().compare(b.to_string());
}

bool jval_contains(const JVal & container, const JVal & item) {
    if (container.is_str()) {
        return container.sval.find(item.to_string()) != std::string::npos;
    }
    if (container.is_list() && container.lval) {
        for (const auto & el : *container.lval) {
            if (jval_equal(el, item)) return true;
        }
        return false;
    }
    if (container.is_dict() && container.mval) {
        return container.mval->contains(item.to_string());
    }
    return false;
}

std::string trim_chars(const std::string & s, const std::string * chars, bool left, bool right) {
    auto is_trim = [&](char c) -> bool {
        if (!chars) return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
        return chars->find(c) != std::string::npos;
    };
    size_t a = 0, b = s.size();
    if (left)  while (a < b && is_trim(s[a])) ++a;
    if (right) while (b > a && is_trim(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// -----------------------------------------------------------------------------
// 2. Expression Tokenizer & AST
// -----------------------------------------------------------------------------

enum class TokKind {
    END = 0,
    IDENT,
    INT,
    FLOAT,
    STR,
    LPAREN, RPAREN, LBRACK, RBRACK, LBRACE, RBRACE,
    DOT, COMMA, COLON, PIPE, TILDE,
    PLUS, MINUS, STAR, SLASH, DSLASH, PERCENT, DSTAR,
    EQ, NE, LT, LE, GT, GE, ASSIGN,
};

struct ETok {
    TokKind     kind = TokKind::END;
    std::string text;
    int64_t     ival = 0;
    double      dval = 0.0;
};

std::vector<ETok> lex_expr(const std::string & src) {
    std::vector<ETok> toks;
    size_t i = 0, n = src.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char) src[i])) ++i;
        if (i >= n) break;
        char c = src[i];
        // String literal ('...' or "...")
        if (c == '\'' || c == '"') {
            char q = c;
            ++i;
            std::string s;
            while (i < n && src[i] != q) {
                if (src[i] == '\\' && i + 1 < n) {
                    char e = src[++i];
                    switch (e) {
                        case 'n':  s.push_back('\n'); break;
                        case 'r':  s.push_back('\r'); break;
                        case 't':  s.push_back('\t'); break;
                        case '\\': s.push_back('\\'); break;
                        case '\'': s.push_back('\''); break;
                        case '"':  s.push_back('"');  break;
                        case 'b':  s.push_back('\b'); break;
                        case 'f':  s.push_back('\f'); break;
                        case 'u': {
                            if (i + 4 < n) {
                                uint32_t cp = 0;
                                bool ok = true;
                                for (int k = 1; k <= 4; ++k) {
                                    char hc = src[i + k];
                                    cp <<= 4;
                                    if (hc >= '0' && hc <= '9') cp |= (uint32_t) (hc - '0');
                                    else if (hc >= 'a' && hc <= 'f') cp |= (uint32_t) (hc - 'a' + 10);
                                    else if (hc >= 'A' && hc <= 'F') cp |= (uint32_t) (hc - 'A' + 10);
                                    else { ok = false; break; }
                                }
                                if (ok) {
                                    i += 4;
                                    if (cp < 0x80) s.push_back((char) cp);
                                    else if (cp < 0x800) {
                                        s.push_back((char) (0xC0 | (cp >> 6)));
                                        s.push_back((char) (0x80 | (cp & 0x3F)));
                                    } else {
                                        s.push_back((char) (0xE0 | (cp >> 12)));
                                        s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                                        s.push_back((char) (0x80 | (cp & 0x3F)));
                                    }
                                    break;
                                }
                            }
                            s.push_back('\\'); s.push_back('u');
                            break;
                        }
                        default: s.push_back('\\'); s.push_back(e); break;
                    }
                    ++i;
                } else {
                    s.push_back(src[i++]);
                }
            }
            if (i < n && src[i] == q) ++i;
            // Support Python/Jinja adjacent string literal concatenation: 'a' 'b' -> 'ab'
            if (!toks.empty() && toks.back().kind == TokKind::STR) {
                toks.back().text += s;
            } else {
                toks.push_back({ TokKind::STR, std::move(s), 0, 0.0 });
            }
            continue;
        }
        // Number
        if (std::isdigit((unsigned char) c)) {
            size_t b = i;
            bool is_f = false;
            while (i < n && std::isdigit((unsigned char) src[i])) ++i;
            if (i + 1 < n && src[i] == '.' && std::isdigit((unsigned char) src[i + 1])) {
                is_f = true;
                ++i;
                while (i < n && std::isdigit((unsigned char) src[i])) ++i;
            }
            if (i < n && (src[i] == 'e' || src[i] == 'E')) {
                is_f = true;
                ++i;
                if (i < n && (src[i] == '+' || src[i] == '-')) ++i;
                while (i < n && std::isdigit((unsigned char) src[i])) ++i;
            }
            std::string sub = src.substr(b, i - b);
            if (is_f) toks.push_back({ TokKind::FLOAT, sub, 0, std::strtod(sub.c_str(), nullptr) });
            else      toks.push_back({ TokKind::INT,   sub, std::strtoll(sub.c_str(), nullptr, 10), 0.0 });
            continue;
        }
        // Identifier / keyword
        if (std::isalpha((unsigned char) c) || c == '_') {
            size_t b = i;
            while (i < n && (std::isalnum((unsigned char) src[i]) || src[i] == '_')) ++i;
            toks.push_back({ TokKind::IDENT, src.substr(b, i - b), 0, 0.0 });
            continue;
        }
        // 2-char operators
        if (i + 1 < n) {
            std::string two = src.substr(i, 2);
            if (two == "==") { toks.push_back({ TokKind::EQ, two }); i += 2; continue; }
            if (two == "!=") { toks.push_back({ TokKind::NE, two }); i += 2; continue; }
            if (two == "<=") { toks.push_back({ TokKind::LE, two }); i += 2; continue; }
            if (two == ">=") { toks.push_back({ TokKind::GE, two }); i += 2; continue; }
            if (two == "//") { toks.push_back({ TokKind::DSLASH, two }); i += 2; continue; }
            if (two == "**") { toks.push_back({ TokKind::DSTAR, two }); i += 2; continue; }
        }
        // 1-char punctuation/operators
        ++i;
        switch (c) {
            case '(': toks.push_back({ TokKind::LPAREN, "(" }); break;
            case ')': toks.push_back({ TokKind::RPAREN, ")" }); break;
            case '[': toks.push_back({ TokKind::LBRACK, "[" }); break;
            case ']': toks.push_back({ TokKind::RBRACK, "]" }); break;
            case '{': toks.push_back({ TokKind::LBRACE, "{" }); break;
            case '}': toks.push_back({ TokKind::RBRACE, "}" }); break;
            case '.': toks.push_back({ TokKind::DOT, "." }); break;
            case ',': toks.push_back({ TokKind::COMMA, "," }); break;
            case ':': toks.push_back({ TokKind::COLON, ":" }); break;
            case '|': toks.push_back({ TokKind::PIPE, "|" }); break;
            case '~': toks.push_back({ TokKind::TILDE, "~" }); break;
            case '+': toks.push_back({ TokKind::PLUS, "+" }); break;
            case '-': toks.push_back({ TokKind::MINUS, "-" }); break;
            case '*': toks.push_back({ TokKind::STAR, "*" }); break;
            case '/': toks.push_back({ TokKind::SLASH, "/" }); break;
            case '%': toks.push_back({ TokKind::PERCENT, "%" }); break;
            case '<': toks.push_back({ TokKind::LT, "<" }); break;
            case '>': toks.push_back({ TokKind::GT, ">" }); break;
            case '=': toks.push_back({ TokKind::ASSIGN, "=" }); break;
            default:  throw std::runtime_error(std::string("unexpected character in Jinja expression: ") + c);
        }
    }
    toks.push_back({ TokKind::END, "" });
    return toks;
}

struct Expr {
    enum Kind {
        LIT, VAR, LIST_LIT, DICT_LIT, UNARY, BINARY, TERNARY,
        GETATTR, GETITEM, SLICE, CALL, FILTER, TEST,
    };
    Kind kind = LIT;
    JVal lit;
    std::string op_or_name;
    bool negated = false;
    std::shared_ptr<Expr> a, b, c;
    std::vector<std::shared_ptr<Expr>>               args;
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> kwargs;
    std::vector<std::pair<std::shared_ptr<Expr>, std::shared_ptr<Expr>>> dict_items;
};

using ExprPtr = std::shared_ptr<Expr>;

class ExprParser {
public:
    explicit ExprParser(std::vector<ETok> toks) : toks_(std::move(toks)) {}

    const ETok & peek(size_t off = 0) const {
        return (pos_ + off < toks_.size()) ? toks_[pos_ + off] : toks_.back();
    }
    const ETok & next() {
        const ETok & t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }
    bool match(TokKind k) {
        if (peek().kind == k) { next(); return true; }
        return false;
    }
    bool match_kw(const char * kw) {
        if (peek().kind == TokKind::IDENT && peek().text == kw) { next(); return true; }
        return false;
    }
    bool is_kw(const char * kw, size_t off = 0) const {
        const auto & t = peek(off);
        return t.kind == TokKind::IDENT && t.text == kw;
    }
    bool at_end() const { return peek().kind == TokKind::END; }

    ExprPtr parse_expr() { return parse_ternary(); }
    ExprPtr parse_no_ternary() { return parse_or(); }

    void parse_call_args(std::vector<ExprPtr> & args, std::vector<std::pair<std::string, ExprPtr>> & kwargs) {
        if (match(TokKind::RPAREN)) return;
        for (;;) {
            if (match(TokKind::DSTAR)) {
                kwargs.push_back({ "**", parse_expr() });
            } else if (peek().kind == TokKind::IDENT && peek(1).kind == TokKind::ASSIGN) {
                std::string kw = next().text;
                next(); // '='
                kwargs.push_back({ std::move(kw), parse_expr() });
            } else {
                args.push_back(parse_expr());
            }
            if (match(TokKind::COMMA)) {
                if (peek().kind == TokKind::RPAREN) { next(); return; }
                continue;
            }
            if (!match(TokKind::RPAREN)) throw std::runtime_error("expected ')' in call arguments");
            return;
        }
    }

private:
    ExprPtr parse_ternary() {
        ExprPtr e = parse_or();
        if (match_kw("if")) {
            ExprPtr cond = parse_or();
            ExprPtr el   = nullptr;
            if (match_kw("else")) {
                el = parse_ternary();
            } else {
                el = std::make_shared<Expr>();
                el->kind = Expr::LIT;
                el->lit  = JVal::make_str("");
            }
            auto node = std::make_shared<Expr>();
            node->kind = Expr::TERNARY;
            node->a = cond;
            node->b = e;
            node->c = el;
            return node;
        }
        return e;
    }

    ExprPtr parse_or() {
        ExprPtr e = parse_and();
        while (match_kw("or")) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = "or"; n->a = e; n->b = parse_and();
            e = n;
        }
        return e;
    }

    ExprPtr parse_and() {
        ExprPtr e = parse_not();
        while (match_kw("and")) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = "and"; n->a = e; n->b = parse_not();
            e = n;
        }
        return e;
    }

    ExprPtr parse_not() {
        if (match_kw("not")) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::UNARY; n->op_or_name = "not"; n->a = parse_not();
            return n;
        }
        return parse_compare();
    }

    ExprPtr parse_compare() {
        ExprPtr left = parse_concat();
        for (;;) {
            if (match(TokKind::EQ)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "=="; n->a = left; n->b = parse_concat(); left = n;
            } else if (match(TokKind::NE)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "!="; n->a = left; n->b = parse_concat(); left = n;
            } else if (match(TokKind::LT)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "<";  n->a = left; n->b = parse_concat(); left = n;
            } else if (match(TokKind::LE)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "<="; n->a = left; n->b = parse_concat(); left = n;
            } else if (match(TokKind::GT)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = ">";  n->a = left; n->b = parse_concat(); left = n;
            } else if (match(TokKind::GE)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = ">="; n->a = left; n->b = parse_concat(); left = n;
            } else if (match_kw("in")) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "in"; n->a = left; n->b = parse_concat(); left = n;
            } else if (is_kw("not") && is_kw("in", 1)) {
                next(); next();
                auto n = std::make_shared<Expr>(); n->kind = Expr::BINARY; n->op_or_name = "not in"; n->a = left; n->b = parse_concat(); left = n;
            } else if (match_kw("is")) {
                bool neg = match_kw("not");
                std::string tname = next().text;
                auto n = std::make_shared<Expr>();
                n->kind = Expr::TEST;
                n->op_or_name = tname;
                n->negated = neg;
                n->a = left;
                if (match(TokKind::LPAREN)) {
                    parse_call_args(n->args, n->kwargs);
                } else if (tname == "in" || tname == "equalto" || tname == "eq" || tname == "ne" ||
                           tname == "lt" || tname == "le" || tname == "gt" || tname == "ge" ||
                           tname == "divisibleby") {
                    n->args.push_back(parse_concat());
                }
                left = n;
            } else {
                break;
            }
        }
        return left;
    }

    ExprPtr parse_concat() {
        ExprPtr e = parse_add();
        while (match(TokKind::TILDE)) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = "~"; n->a = e; n->b = parse_add();
            e = n;
        }
        return e;
    }

    ExprPtr parse_add() {
        ExprPtr e = parse_mul();
        while (peek().kind == TokKind::PLUS || peek().kind == TokKind::MINUS) {
            std::string op = next().text;
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = op; n->a = e; n->b = parse_mul();
            e = n;
        }
        return e;
    }

    ExprPtr parse_mul() {
        ExprPtr e = parse_unary();
        while (peek().kind == TokKind::STAR || peek().kind == TokKind::SLASH ||
               peek().kind == TokKind::DSLASH || peek().kind == TokKind::PERCENT) {
            std::string op = next().text;
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = op; n->a = e; n->b = parse_unary();
            e = n;
        }
        return e;
    }

    ExprPtr parse_unary() {
        if (match(TokKind::MINUS)) {
            auto n = std::make_shared<Expr>(); n->kind = Expr::UNARY; n->op_or_name = "-"; n->a = parse_unary(); return n;
        }
        if (match(TokKind::PLUS)) {
            auto n = std::make_shared<Expr>(); n->kind = Expr::UNARY; n->op_or_name = "+"; n->a = parse_unary(); return n;
        }
        return parse_pow();
    }

    ExprPtr parse_pow() {
        ExprPtr e = parse_filter();
        if (match(TokKind::DSTAR)) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::BINARY; n->op_or_name = "**"; n->a = e; n->b = parse_unary();
            return n;
        }
        return e;
    }

    ExprPtr parse_filter() {
        ExprPtr e = parse_postfix();
        while (match(TokKind::PIPE)) {
            if (peek().kind != TokKind::IDENT) throw std::runtime_error("expected filter name after '|'");
            auto n = std::make_shared<Expr>();
            n->kind = Expr::FILTER;
            n->op_or_name = next().text;
            n->a = e;
            if (match(TokKind::LPAREN)) {
                parse_call_args(n->args, n->kwargs);
            }
            e = n;
        }
        return e;
    }

    ExprPtr parse_postfix() {
        ExprPtr e = parse_primary();
        for (;;) {
            if (match(TokKind::DOT)) {
                if (peek().kind != TokKind::IDENT && peek().kind != TokKind::INT) {
                    throw std::runtime_error("expected attribute name after '.'");
                }
                auto n = std::make_shared<Expr>();
                n->kind = Expr::GETATTR;
                n->a = e;
                n->op_or_name = next().text;
                e = n;
            } else if (match(TokKind::LBRACK)) {
                // Index [expr] or slice [start:stop[:step]]
                ExprPtr s1 = nullptr, s2 = nullptr, s3 = nullptr;
                bool is_slice = false;
                if (peek().kind != TokKind::COLON) s1 = parse_expr();
                if (match(TokKind::COLON)) {
                    is_slice = true;
                    if (peek().kind != TokKind::COLON && peek().kind != TokKind::RBRACK) s2 = parse_expr();
                    if (match(TokKind::COLON)) {
                        if (peek().kind != TokKind::RBRACK) s3 = parse_expr();
                    }
                }
                if (!match(TokKind::RBRACK)) throw std::runtime_error("expected ']'");
                auto n = std::make_shared<Expr>();
                if (is_slice) {
                    n->kind = Expr::SLICE;
                    n->a = e;
                    n->args = { s1, s2, s3 };
                } else {
                    n->kind = Expr::GETITEM;
                    n->a = e;
                    n->b = s1;
                }
                e = n;
            } else if (match(TokKind::LPAREN)) {
                auto n = std::make_shared<Expr>();
                n->kind = Expr::CALL;
                n->a = e;
                parse_call_args(n->args, n->kwargs);
                e = n;
            } else {
                break;
            }
        }
        return e;
    }

    ExprPtr parse_primary() {
        const ETok & t = peek();
        if (t.kind == TokKind::INT) {
            next();
            auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_int(t.ival); return n;
        }
        if (t.kind == TokKind::FLOAT) {
            next();
            auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_float(t.dval); return n;
        }
        if (t.kind == TokKind::STR) {
            next();
            auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_str(t.text); return n;
        }
        if (t.kind == TokKind::IDENT) {
            next();
            if (t.text == "true" || t.text == "True") {
                auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_bool(true); return n;
            }
            if (t.text == "false" || t.text == "False") {
                auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_bool(false); return n;
            }
            if (t.text == "none" || t.text == "None" || t.text == "null") {
                auto n = std::make_shared<Expr>(); n->kind = Expr::LIT; n->lit = JVal::make_none(); return n;
            }
            auto n = std::make_shared<Expr>(); n->kind = Expr::VAR; n->op_or_name = t.text; return n;
        }
        if (match(TokKind::LPAREN)) {
            if (match(TokKind::RPAREN)) {
                auto n = std::make_shared<Expr>(); n->kind = Expr::LIST_LIT; return n;
            }
            ExprPtr first = parse_expr();
            if (match(TokKind::COMMA)) {
                auto n = std::make_shared<Expr>();
                n->kind = Expr::LIST_LIT;
                n->args.push_back(first);
                if (!match(TokKind::RPAREN)) {
                    for (;;) {
                        n->args.push_back(parse_expr());
                        if (match(TokKind::COMMA)) {
                            if (match(TokKind::RPAREN)) break;
                            continue;
                        }
                        if (!match(TokKind::RPAREN)) throw std::runtime_error("expected ')' in tuple");
                        break;
                    }
                }
                return n;
            }
            if (!match(TokKind::RPAREN)) throw std::runtime_error("expected ')'");
            return first;
        }
        if (match(TokKind::LBRACK)) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::LIST_LIT;
            if (!match(TokKind::RBRACK)) {
                for (;;) {
                    n->args.push_back(parse_expr());
                    if (match(TokKind::COMMA)) {
                        if (match(TokKind::RBRACK)) break;
                        continue;
                    }
                    if (!match(TokKind::RBRACK)) throw std::runtime_error("expected ']'");
                    break;
                }
            }
            return n;
        }
        if (match(TokKind::LBRACE)) {
            auto n = std::make_shared<Expr>();
            n->kind = Expr::DICT_LIT;
            if (!match(TokKind::RBRACE)) {
                for (;;) {
                    ExprPtr k = parse_expr();
                    if (!match(TokKind::COLON)) throw std::runtime_error("expected ':' in dict literal");
                    ExprPtr v = parse_expr();
                    n->dict_items.push_back({ k, v });
                    if (match(TokKind::COMMA)) {
                        if (match(TokKind::RBRACE)) break;
                        continue;
                    }
                    if (!match(TokKind::RBRACE)) throw std::runtime_error("expected '}'");
                    break;
                }
            }
            return n;
        }
        throw std::runtime_error("unexpected token in Jinja expression: '" + t.text + "'");
    }

    std::vector<ETok> toks_;
    size_t            pos_ = 0;
};

ExprPtr parse_expression_str(const std::string & s) {
    ExprParser p(lex_expr(s));
    ExprPtr e = p.parse_expr();
    if (!p.at_end()) {
        throw std::runtime_error("trailing tokens in Jinja expression: '" + p.peek().text + "'");
    }
    return e;
}

// -----------------------------------------------------------------------------
// 3. Template Tokenizer & Statement AST
// -----------------------------------------------------------------------------

struct TChunk {
    enum Kind { TEXT, EXPR, STMT, COMMENT };
    Kind        kind = TEXT;
    std::string content;
    bool        trim_left  = false;
    bool        trim_right = false;
};

// Find matching close delimiter (e.g. "}}" or "%}") respecting string literals!
size_t find_close_delim(const std::string & tmpl, size_t start, const char * close2) {
    size_t i = start, n = tmpl.size();
    char in_q = 0;
    while (i + 1 < n) {
        char c = tmpl[i];
        if (in_q) {
            if (c == '\\' && i + 1 < n) { i += 2; continue; }
            if (c == in_q) in_q = 0;
            ++i;
            continue;
        }
        if (c == '\'' || c == '"') { in_q = c; ++i; continue; }
        if (c == close2[0] && tmpl[i + 1] == close2[1]) return i;
        ++i;
    }
    return std::string::npos;
}

std::vector<TChunk> tokenize_template(const std::string & tmpl) {
    std::vector<TChunk> out;
    size_t i = 0, n = tmpl.size();
    while (i < n) {
        size_t pos = tmpl.find('{', i);
        while (pos != std::string::npos && pos + 1 < n &&
               tmpl[pos + 1] != '{' && tmpl[pos + 1] != '%' && tmpl[pos + 1] != '#') {
            pos = tmpl.find('{', pos + 1);
        }
        if (pos == std::string::npos || pos + 1 >= n) {
            if (i < n) out.push_back({ TChunk::TEXT, tmpl.substr(i), false, false });
            break;
        }
        if (pos > i) {
            out.push_back({ TChunk::TEXT, tmpl.substr(i, pos - i), false, false });
        }
        const char tag_c = tmpl[pos + 1];
        const char * close2 = (tag_c == '{') ? "}}" : (tag_c == '%') ? "%}" : "#}";
        size_t end = (tag_c == '#') ? tmpl.find("#}", pos + 2) : find_close_delim(tmpl, pos + 2, close2);
        if (end == std::string::npos) {
            out.push_back({ TChunk::TEXT, tmpl.substr(pos), false, false });
            break;
        }
        size_t body_b = pos + 2;
        size_t body_e = end;
        bool tl = false, tr = false;
        if (body_b < body_e && (tmpl[body_b] == '-' || tmpl[body_b] == '+')) {
            tl = (tmpl[body_b] == '-');
            ++body_b;
        }
        if (body_e > body_b && (tmpl[body_e - 1] == '-' || tmpl[body_e - 1] == '+')) {
            tr = (tmpl[body_e - 1] == '-');
            --body_e;
        }
        TChunk ch;
        ch.kind       = (tag_c == '{') ? TChunk::EXPR : (tag_c == '%') ? TChunk::STMT : TChunk::COMMENT;
        ch.content    = tmpl.substr(body_b, body_e - body_b);
        ch.trim_left  = tl;
        ch.trim_right = tr;
        out.push_back(std::move(ch));
        i = end + 2;
    }

    // Apply Jinja2 whitespace control ({%- / -%}, {{- / -}}, {#- / -#}) on adjacent TEXT chunks.
    for (size_t k = 0; k < out.size(); ++k) {
        if (out[k].kind == TChunk::TEXT) continue;
        if (out[k].trim_left && k > 0 && out[k - 1].kind == TChunk::TEXT) {
            std::string & t = out[k - 1].content;
            while (!t.empty() && std::isspace((unsigned char) t.back())) t.pop_back();
        }
        if (out[k].trim_right && k + 1 < out.size() && out[k + 1].kind == TChunk::TEXT) {
            std::string & t = out[k + 1].content;
            size_t p = 0;
            while (p < t.size() && std::isspace((unsigned char) t[p])) ++p;
            t.erase(0, p);
        }
    }
    return out;
}

struct Stmt {
    enum Kind {
        TEXT, PRINT, IF, FOR, SET_EXPR, SET_BLOCK, MACRO, GENERATION, DO_EXPR, BREAK, CONTINUE,
    };
    Kind kind = TEXT;
    std::string text;
    ExprPtr     expr;
    ExprPtr     filter_expr;
    std::vector<std::pair<ExprPtr, std::vector<std::shared_ptr<Stmt>>>> branches;
    std::vector<std::shared_ptr<Stmt>>                                  body;
    std::vector<std::shared_ptr<Stmt>>                                  else_body;
    std::vector<std::string>                                            targets;
    std::string                                                         attr_name;
    std::shared_ptr<JMacroDef>                                          macro_def;
};

using StmtPtr = std::shared_ptr<Stmt>;

std::string trim_ws_str(const std::string & s) {
    return trim_chars(s, nullptr, true, true);
}

class TemplateParser {
public:
    explicit TemplateParser(std::vector<TChunk> chunks) : chunks_(std::move(chunks)) {}

    std::vector<StmtPtr> parse_until(const std::vector<std::string> & stop_kws, std::string * hit_kw = nullptr,
                                     std::string * hit_rest = nullptr) {
        std::vector<StmtPtr> stmts;
        while (pos_ < chunks_.size()) {
            const TChunk & ch = chunks_[pos_++];
            if (ch.kind == TChunk::COMMENT) continue;
            if (ch.kind == TChunk::TEXT) {
                if (!ch.content.empty()) {
                    auto st = std::make_shared<Stmt>();
                    st->kind = Stmt::TEXT;
                    st->text = ch.content;
                    stmts.push_back(st);
                }
                continue;
            }
            if (ch.kind == TChunk::EXPR) {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::PRINT;
                st->expr = parse_expression_str(ch.content);
                stmts.push_back(st);
                continue;
            }
            // STMT: split leading keyword
            std::string body = trim_ws_str(ch.content);
            size_t sp = 0;
            while (sp < body.size() && (std::isalnum((unsigned char) body[sp]) || body[sp] == '_')) ++sp;
            std::string kw   = body.substr(0, sp);
            std::string rest = trim_ws_str(body.substr(sp));

            for (const auto & sk : stop_kws) {
                if (kw == sk) {
                    if (hit_kw) *hit_kw = kw;
                    if (hit_rest) *hit_rest = rest;
                    return stmts;
                }
            }

            if (kw == "if") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::IF;
                ExprPtr cond = parse_expression_str(rest);
                for (;;) {
                    std::string hkw, hrest;
                    auto b = parse_until({ "elif", "else", "endif" }, &hkw, &hrest);
                    st->branches.push_back({ cond, std::move(b) });
                    if (hkw == "elif") {
                        cond = parse_expression_str(hrest);
                    } else if (hkw == "else") {
                        std::string hkw2;
                        st->else_body = parse_until({ "endif" }, &hkw2);
                        if (hkw2 != "endif") throw std::runtime_error("missing {% endif %}");
                        break;
                    } else if (hkw == "endif") {
                        break;
                    } else {
                        throw std::runtime_error("unclosed {% if %}");
                    }
                }
                stmts.push_back(st);
            } else if (kw == "for") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::FOR;
                auto toks = lex_expr(rest);
                ExprParser ep(toks);
                for (;;) {
                    if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected loop variable in {% for %}");
                    st->targets.push_back(ep.next().text);
                    if (!ep.match(TokKind::COMMA)) break;
                }
                if (!ep.match_kw("in")) throw std::runtime_error("expected 'in' in {% for %}");
                st->expr = ep.parse_no_ternary();
                if (ep.match_kw("if")) {
                    st->filter_expr = ep.parse_expr();
                }
                std::string hkw;
                st->body = parse_until({ "else", "endfor" }, &hkw);
                if (hkw == "else") {
                    std::string hkw2;
                    st->else_body = parse_until({ "endfor" }, &hkw2);
                    if (hkw2 != "endfor") throw std::runtime_error("missing {% endfor %}");
                } else if (hkw != "endfor") {
                    throw std::runtime_error("unclosed {% for %}");
                }
                stmts.push_back(st);
            } else if (kw == "set") {
                auto toks = lex_expr(rest);
                ExprParser ep(toks);
                std::vector<std::string> targets;
                std::string attr;
                if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected variable name in {% set %}");
                targets.push_back(ep.next().text);
                if (ep.match(TokKind::DOT)) {
                    if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected attr in {% set obj.attr = ... %}");
                    attr = ep.next().text;
                } else {
                    while (ep.match(TokKind::COMMA)) {
                        if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected target in {% set a, b = ... %}");
                        targets.push_back(ep.next().text);
                    }
                }
                if (ep.match(TokKind::ASSIGN)) {
                    auto st = std::make_shared<Stmt>();
                    st->kind      = Stmt::SET_EXPR;
                    st->targets   = std::move(targets);
                    st->attr_name = std::move(attr);
                    st->expr      = ep.parse_expr();
                    stmts.push_back(st);
                } else if (ep.at_end() && attr.empty() && targets.size() == 1) {
                    auto st = std::make_shared<Stmt>();
                    st->kind    = Stmt::SET_BLOCK;
                    st->targets = std::move(targets);
                    std::string hkw;
                    st->body = parse_until({ "endset" }, &hkw);
                    if (hkw != "endset") throw std::runtime_error("unclosed {% set %} block");
                    stmts.push_back(st);
                } else {
                    throw std::runtime_error("invalid {% set %} syntax: " + rest);
                }
            } else if (kw == "macro") {
                auto toks = lex_expr(rest);
                ExprParser ep(toks);
                auto m = std::make_shared<JMacroDef>();
                if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected macro name");
                m->name = ep.next().text;
                if (!ep.match(TokKind::LPAREN)) throw std::runtime_error("expected '(' in {% macro %}");
                if (!ep.match(TokKind::RPAREN)) {
                    for (;;) {
                        if (ep.peek().kind != TokKind::IDENT) throw std::runtime_error("expected parameter name in {% macro %}");
                        m->param_names.push_back(ep.next().text);
                        ExprPtr def_e = nullptr;
                        if (ep.match(TokKind::ASSIGN)) def_e = ep.parse_expr();
                        m->param_defaults.push_back(def_e);
                        if (ep.match(TokKind::COMMA)) {
                            if (ep.match(TokKind::RPAREN)) break;
                            continue;
                        }
                        if (!ep.match(TokKind::RPAREN)) throw std::runtime_error("expected ')' in {% macro %}");
                        break;
                    }
                }
                std::string hkw;
                m->body = parse_until({ "endmacro" }, &hkw);
                if (hkw != "endmacro") throw std::runtime_error("unclosed {% macro %}");
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::MACRO;
                st->macro_def = m;
                stmts.push_back(st);
            } else if (kw == "generation") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::GENERATION;
                std::string hkw;
                st->body = parse_until({ "endgeneration" }, &hkw);
                if (hkw != "endgeneration") throw std::runtime_error("unclosed {% generation %}");
                stmts.push_back(st);
            } else if (kw == "do") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::DO_EXPR;
                st->expr = parse_expression_str(rest);
                stmts.push_back(st);
            } else if (kw == "break") {
                auto st = std::make_shared<Stmt>(); st->kind = Stmt::BREAK; stmts.push_back(st);
            } else if (kw == "continue") {
                auto st = std::make_shared<Stmt>(); st->kind = Stmt::CONTINUE; stmts.push_back(st);
            } else {
                throw std::runtime_error("unsupported Jinja tag: {%" + kw + "%}");
            }
        }
        return stmts;
    }

private:
    std::vector<TChunk> chunks_;
    size_t              pos_ = 0;
};

// -----------------------------------------------------------------------------
// 4. Evaluator (Scoped Env, Loops, Macros, Filters, Tests, Methods)
// -----------------------------------------------------------------------------

struct BreakSignal {};
struct ContinueSignal {};

class Evaluator {
public:
    explicit Evaluator(JVal root_ctx) {
        scopes_.push_back(std::make_shared<JDict>());
        if (root_ctx.is_dict() && root_ctx.mval) {
            for (size_t i = 0; i < root_ctx.mval->keys.size(); ++i) {
                scopes_.back()->set(root_ctx.mval->keys[i], root_ctx.mval->vals[i]);
            }
        }
        scopes_.back()->set("json", JVal::make_builtin_json());
    }

    std::string render(const std::vector<StmtPtr> & stmts) {
        std::string out;
        exec_block(stmts, out);
        return out;
    }

private:
    static constexpr int MAX_DEPTH = 64;
    static constexpr int MAX_STEPS = 500000;

    void check_step() {
        if (++steps_ > MAX_STEPS) throw std::runtime_error("Jinja template exceeded maximum execution steps");
    }

    JVal lookup(const std::string & name) const {
        for (int i = (int) scopes_.size() - 1; i >= 0; --i) {
            if (const JVal * v = scopes_[(size_t) i]->find(name)) return *v;
        }
        return JVal::make_undef();
    }

    void set_var(const std::string & name, JVal val) {
        scopes_.back()->set(name, std::move(val));
    }

    void exec_block(const std::vector<StmtPtr> & stmts, std::string & out) {
        for (const auto & st : stmts) {
            exec_stmt(*st, out);
        }
    }

    void exec_stmt(const Stmt & st, std::string & out) {
        check_step();
        switch (st.kind) {
            case Stmt::TEXT:
                out += st.text;
                return;
            case Stmt::PRINT: {
                JVal v = eval(*st.expr);
                if (!v.is_undef() && !v.is_none()) out += v.to_string();
                return;
            }
            case Stmt::DO_EXPR:
                (void) eval(*st.expr);
                return;
            case Stmt::BREAK:
                throw BreakSignal{};
            case Stmt::CONTINUE:
                throw ContinueSignal{};
            case Stmt::GENERATION:
                exec_block(st.body, out);
                return;
            case Stmt::MACRO:
                if (st.macro_def) set_var(st.macro_def->name, JVal::make_macro(st.macro_def));
                return;
            case Stmt::SET_BLOCK: {
                std::string captured;
                exec_block(st.body, captured);
                set_var(st.targets[0], JVal::make_str(std::move(captured)));
                return;
            }
            case Stmt::SET_EXPR: {
                JVal val = eval(*st.expr);
                if (!st.attr_name.empty()) {
                    JVal obj = lookup(st.targets[0]);
                    if (!obj.is_dict() || !obj.mval) {
                        throw std::runtime_error("cannot set attribute '" + st.attr_name + "' on non-object '" + st.targets[0] + "'");
                    }
                    obj.mval->set(st.attr_name, std::move(val));
                } else if (st.targets.size() == 1) {
                    set_var(st.targets[0], std::move(val));
                } else if (val.is_list() && val.lval && val.lval->size() >= st.targets.size()) {
                    for (size_t i = 0; i < st.targets.size(); ++i) set_var(st.targets[i], (*val.lval)[i]);
                } else {
                    throw std::runtime_error("cannot unpack value in {% set %}");
                }
                return;
            }
            case Stmt::IF: {
                for (const auto & br : st.branches) {
                    if (eval(*br.first).truthy()) {
                        exec_block(br.second, out);
                        return;
                    }
                }
                exec_block(st.else_body, out);
                return;
            }
            case Stmt::FOR: {
                JVal seq = eval(*st.expr);
                JList items;
                if (seq.is_list() && seq.lval) {
                    items = *seq.lval;
                } else if (seq.is_dict() && seq.mval) {
                    for (const auto & k : seq.mval->keys) items.push_back(JVal::make_str(k));
                } else if (seq.is_str()) {
                    for (char ch : seq.sval) items.push_back(JVal::make_str(std::string(1, ch)));
                }
                // Apply optional `if cond` filter before computing loop.length/loop.last!
                if (st.filter_expr) {
                    JList filtered;
                    for (const auto & item : items) {
                        scopes_.push_back(std::make_shared<JDict>());
                        bind_loop_targets(st.targets, item);
                        bool keep = eval(*st.filter_expr).truthy();
                        scopes_.pop_back();
                        if (keep) filtered.push_back(item);
                    }
                    items = std::move(filtered);
                }
                if (items.empty()) {
                    exec_block(st.else_body, out);
                    return;
                }
                const size_t n = items.size();
                for (size_t idx = 0; idx < n; ++idx) {
                    check_step();
                    scopes_.push_back(std::make_shared<JDict>());
                    bind_loop_targets(st.targets, items[idx]);
                    JVal loop = JVal::make_dict();
                    loop.mval->set("index0",    JVal::make_int((int64_t) idx));
                    loop.mval->set("index",     JVal::make_int((int64_t) (idx + 1)));
                    loop.mval->set("revindex0", JVal::make_int((int64_t) (n - 1 - idx)));
                    loop.mval->set("revindex",  JVal::make_int((int64_t) (n - idx)));
                    loop.mval->set("first",     JVal::make_bool(idx == 0));
                    loop.mval->set("last",      JVal::make_bool(idx + 1 == n));
                    loop.mval->set("length",    JVal::make_int((int64_t) n));
                    if (idx > 0)     loop.mval->set("previtem", items[idx - 1]);
                    if (idx + 1 < n) loop.mval->set("nextitem", items[idx + 1]);
                    set_var("loop", std::move(loop));
                    bool do_break = false;
                    try {
                        exec_block(st.body, out);
                    } catch (const BreakSignal &) {
                        do_break = true;
                    } catch (const ContinueSignal &) {
                    }
                    scopes_.pop_back();
                    if (do_break) break;
                }
                return;
            }
        }
    }

    void bind_loop_targets(const std::vector<std::string> & targets, const JVal & item) {
        if (targets.size() == 1) {
            set_var(targets[0], item);
        } else if (item.is_list() && item.lval && item.lval->size() >= targets.size()) {
            for (size_t i = 0; i < targets.size(); ++i) set_var(targets[i], (*item.lval)[i]);
        } else {
            throw std::runtime_error("cannot unpack loop element");
        }
    }

    JVal eval(const Expr & e) {
        check_step();
        switch (e.kind) {
            case Expr::LIT: return e.lit;
            case Expr::VAR: return lookup(e.op_or_name);
            case Expr::LIST_LIT: {
                JList xs;
                xs.reserve(e.args.size());
                for (const auto & a : e.args) xs.push_back(eval(*a));
                return JVal::make_list(std::move(xs));
            }
            case Expr::DICT_LIT: {
                JVal d = JVal::make_dict();
                for (const auto & kv : e.dict_items) {
                    d.mval->set(eval(*kv.first).to_string(), eval(*kv.second));
                }
                return d;
            }
            case Expr::TERNARY:
                return eval(*e.a).truthy() ? eval(*e.b) : eval(*e.c);
            case Expr::UNARY: {
                JVal v = eval(*e.a);
                if (e.op_or_name == "not") return JVal::make_bool(!v.truthy());
                if (e.op_or_name == "-") {
                    if (v.kind == JVal::INT) return JVal::make_int(-v.ival);
                    return JVal::make_float(-v.as_double());
                }
                return v;
            }
            case Expr::BINARY: {
                if (e.op_or_name == "and") {
                    JVal l = eval(*e.a);
                    return l.truthy() ? eval(*e.b) : l;
                }
                if (e.op_or_name == "or") {
                    JVal l = eval(*e.a);
                    return l.truthy() ? l : eval(*e.b);
                }
                JVal l = eval(*e.a);
                JVal r = eval(*e.b);
                const std::string & op = e.op_or_name;
                if (op == "==")     return JVal::make_bool(jval_equal(l, r));
                if (op == "!=")     return JVal::make_bool(!jval_equal(l, r));
                if (op == "<")      return JVal::make_bool(jval_compare(l, r) < 0);
                if (op == "<=")     return JVal::make_bool(jval_compare(l, r) <= 0);
                if (op == ">")      return JVal::make_bool(jval_compare(l, r) > 0);
                if (op == ">=")     return JVal::make_bool(jval_compare(l, r) >= 0);
                if (op == "in")     return JVal::make_bool(jval_contains(r, l));
                if (op == "not in") return JVal::make_bool(!jval_contains(r, l));
                if (op == "~")      return JVal::make_str(l.to_string() + r.to_string());
                if (op == "+") {
                    if (l.is_str() || r.is_str()) return JVal::make_str(l.to_string() + r.to_string());
                    if (l.is_list() && r.is_list() && l.lval && r.lval) {
                        JList out = *l.lval;
                        out.insert(out.end(), r.lval->begin(), r.lval->end());
                        return JVal::make_list(std::move(out));
                    }
                    if (l.kind == JVal::INT && r.kind == JVal::INT) return JVal::make_int(l.ival + r.ival);
                    return JVal::make_float(l.as_double() + r.as_double());
                }
                if (op == "-") {
                    if (l.kind == JVal::INT && r.kind == JVal::INT) return JVal::make_int(l.ival - r.ival);
                    return JVal::make_float(l.as_double() - r.as_double());
                }
                if (op == "*") {
                    if (l.is_str() && r.kind == JVal::INT) {
                        std::string out;
                        int64_t rep = std::max<int64_t>(0, std::min<int64_t>(r.ival, 10000));
                        for (int64_t k = 0; k < rep; ++k) out += l.sval;
                        return JVal::make_str(std::move(out));
                    }
                    if (l.kind == JVal::INT && r.kind == JVal::INT) return JVal::make_int(l.ival * r.ival);
                    return JVal::make_float(l.as_double() * r.as_double());
                }
                if (op == "/") {
                    double d = r.as_double();
                    return JVal::make_float(d != 0.0 ? l.as_double() / d : 0.0);
                }
                if (op == "//") {
                    int64_t d = r.as_int();
                    return JVal::make_int(d != 0 ? (int64_t) std::floor(l.as_double() / (double) d) : 0);
                }
                if (op == "%") {
                    int64_t d = r.as_int();
                    return JVal::make_int(d != 0 ? (l.as_int() % d) : 0);
                }
                if (op == "**") {
                    return JVal::make_float(std::pow(l.as_double(), r.as_double()));
                }
                return JVal::make_undef();
            }
            case Expr::GETATTR: {
                JVal obj = eval(*e.a);
                if (obj.is_dict() && obj.mval) {
                    if (const JVal * v = obj.mval->find(e.op_or_name)) return *v;
                }
                if (obj.is_list() && obj.lval && !e.op_or_name.empty() && std::isdigit((unsigned char) e.op_or_name[0])) {
                    size_t idx = (size_t) std::strtoull(e.op_or_name.c_str(), nullptr, 10);
                    if (idx < obj.lval->size()) return (*obj.lval)[idx];
                }
                return JVal::make_undef();
            }
            case Expr::GETITEM: {
                JVal obj = eval(*e.a);
                JVal key = eval(*e.b);
                if (obj.is_dict() && obj.mval) {
                    if (const JVal * v = obj.mval->find(key.to_string())) return *v;
                    return JVal::make_undef();
                }
                if (obj.is_list() && obj.lval) {
                    int64_t idx = key.as_int();
                    int64_t n   = (int64_t) obj.lval->size();
                    if (idx < 0) idx += n;
                    if (idx >= 0 && idx < n) return (*obj.lval)[(size_t) idx];
                    return JVal::make_undef();
                }
                if (obj.is_str()) {
                    int64_t idx = key.as_int();
                    int64_t n   = (int64_t) obj.sval.size();
                    if (idx < 0) idx += n;
                    if (idx >= 0 && idx < n) return JVal::make_str(std::string(1, obj.sval[(size_t) idx]));
                    return JVal::make_str("");
                }
                return JVal::make_undef();
            }
            case Expr::SLICE: {
                JVal obj = eval(*e.a);
                int64_t n = 0;
                if (obj.is_list() && obj.lval) n = (int64_t) obj.lval->size();
                else if (obj.is_str())         n = (int64_t) obj.sval.size();
                else return JVal::make_undef();

                int64_t step = 1;
                if (e.args.size() > 2 && e.args[2]) {
                    JVal sv = eval(*e.args[2]);
                    if (!sv.is_none() && !sv.is_undef()) step = sv.as_int();
                }
                if (step == 0) throw std::runtime_error("slice step cannot be zero");

                int64_t start = (step > 0) ? 0 : (n - 1);
                int64_t stop  = (step > 0) ? n : -1;
                if (e.args.size() > 0 && e.args[0]) {
                    JVal v = eval(*e.args[0]);
                    if (!v.is_none() && !v.is_undef()) {
                        start = v.as_int();
                        if (start < 0) start += n;
                        if (step > 0) start = std::max<int64_t>(0, std::min<int64_t>(n, start));
                        else          start = std::max<int64_t>(-1, std::min<int64_t>(n - 1, start));
                    }
                }
                if (e.args.size() > 1 && e.args[1]) {
                    JVal v = eval(*e.args[1]);
                    if (!v.is_none() && !v.is_undef()) {
                        stop = v.as_int();
                        if (stop < 0) stop += n;
                        if (step > 0) stop = std::max<int64_t>(0, std::min<int64_t>(n, stop));
                        else          stop = std::max<int64_t>(-1, std::min<int64_t>(n - 1, stop));
                    }
                }
                if (obj.is_list()) {
                    JList out;
                    for (int64_t i = start; (step > 0) ? (i < stop) : (i > stop); i += step) {
                        out.push_back((*obj.lval)[(size_t) i]);
                    }
                    return JVal::make_list(std::move(out));
                } else {
                    std::string out;
                    for (int64_t i = start; (step > 0) ? (i < stop) : (i > stop); i += step) {
                        out.push_back(obj.sval[(size_t) i]);
                    }
                    return JVal::make_str(std::move(out));
                }
            }
            case Expr::TEST: {
                JVal v = eval(*e.a);
                JList args;
                for (const auto & a : e.args) args.push_back(eval(*a));
                bool res = eval_test(v, e.op_or_name, args);
                return JVal::make_bool(e.negated ? !res : res);
            }
            case Expr::FILTER: {
                JVal v = eval(*e.a);
                JList args;
                std::unordered_map<std::string, JVal> kw;
                for (const auto & a : e.args) args.push_back(eval(*a));
                for (const auto & p : e.kwargs) kw[p.first] = eval(*p.second);
                return eval_filter(v, e.op_or_name, args, kw);
            }
            case Expr::CALL: {
                JList args;
                std::unordered_map<std::string, JVal> kw;
                std::vector<std::pair<std::string, JVal>> kw_ordered;
                for (const auto & a : e.args) args.push_back(eval(*a));
                for (const auto & p : e.kwargs) {
                    JVal val = eval(*p.second);
                    if (p.first == "**") {
                        if (val.is_dict() && val.mval) {
                            for (size_t ki = 0; ki < val.mval->keys.size(); ++ki) {
                                kw[val.mval->keys[ki]] = val.mval->vals[ki];
                                kw_ordered.push_back({ val.mval->keys[ki], val.mval->vals[ki] });
                            }
                        }
                    } else {
                        kw[p.first] = val;
                        kw_ordered.push_back({ p.first, std::move(val) });
                    }
                }
                // Method call: obj.method(...)
                if (e.a->kind == Expr::GETATTR) {
                    JVal obj = eval(*e.a->a);
                    return eval_method(obj, e.a->op_or_name, args, kw);
                }
                // Function or macro call: name(...)
                if (e.a->kind == Expr::VAR) {
                    const std::string & fn = e.a->op_or_name;
                    JVal bound = lookup(fn);
                    if (bound.kind == JVal::MACRO && bound.macro) {
                        return call_macro(*bound.macro, args, kw);
                    }
                    return eval_builtin(fn, args, kw, kw_ordered);
                }
                JVal callee = eval(*e.a);
                if (callee.kind == JVal::MACRO && callee.macro) {
                    return call_macro(*callee.macro, args, kw);
                }
                throw std::runtime_error("object is not callable in Jinja expression");
            }
        }
        return JVal::make_undef();
    }

    JVal call_macro(const JMacroDef & m, const JList & args, const std::unordered_map<std::string, JVal> & kw) {
        if (++depth_ > MAX_DEPTH) throw std::runtime_error("Jinja macro recursion depth exceeded");
        scopes_.push_back(std::make_shared<JDict>());
        for (size_t i = 0; i < m.param_names.size(); ++i) {
            const std::string & pn = m.param_names[i];
            if (i < args.size()) {
                set_var(pn, args[i]);
            } else if (auto it = kw.find(pn); it != kw.end()) {
                set_var(pn, it->second);
            } else if (m.param_defaults[i]) {
                set_var(pn, eval(*m.param_defaults[i]));
            } else {
                set_var(pn, JVal::make_undef());
            }
        }
        std::string out;
        try {
            exec_block(m.body, out);
        } catch (...) {
            scopes_.pop_back();
            --depth_;
            throw;
        }
        scopes_.pop_back();
        --depth_;
        return JVal::make_str(std::move(out));
    }

    bool eval_test(const JVal & v, const std::string & name, const JList & args) {
        if (name == "defined")     return !v.is_undef();
        if (name == "undefined")   return v.is_undef();
        if (name == "none")        return v.is_none();
        if (name == "string")      return v.is_str();
        if (name == "mapping")     return v.is_dict();
        if (name == "iterable")    return v.is_list() || v.is_dict() || v.is_str();
        if (name == "sequence")    return v.is_list() || v.is_str();
        if (name == "number")      return v.is_num();
        if (name == "integer")     return v.kind == JVal::INT;
        if (name == "float")       return v.kind == JVal::FLOAT;
        if (name == "boolean")     return v.kind == JVal::BOOL;
        if (name == "true")        return v.kind == JVal::BOOL && v.bval;
        if (name == "false")       return v.kind == JVal::BOOL && !v.bval;
        if (name == "in" && !args.empty())          return jval_contains(args[0], v);
        if ((name == "eq" || name == "equalto") && !args.empty()) return jval_equal(v, args[0]);
        if (name == "ne" && !args.empty())          return !jval_equal(v, args[0]);
        if (name == "lt" && !args.empty())          return jval_compare(v, args[0]) < 0;
        if (name == "le" && !args.empty())          return jval_compare(v, args[0]) <= 0;
        if (name == "gt" && !args.empty())          return jval_compare(v, args[0]) > 0;
        if (name == "ge" && !args.empty())          return jval_compare(v, args[0]) >= 0;
        if (name == "odd")                          return (v.as_int() & 1) != 0;
        if (name == "even")                         return (v.as_int() & 1) == 0;
        if (name == "divisibleby" && !args.empty()) return args[0].as_int() != 0 && (v.as_int() % args[0].as_int()) == 0;
        return false;
    }

    JVal eval_filter(const JVal & v, const std::string & name, const JList & args,
                     const std::unordered_map<std::string, JVal> & kw) {
        if (name == "tojson") {
            bool ensure_ascii = false;
            int  indent       = -1;
            bool sort_keys    = false;
            if (!args.empty() && args[0].is_num()) indent = (int) args[0].as_int();
            if (auto it = kw.find("indent"); it != kw.end() && it->second.is_num()) indent = (int) it->second.as_int();
            if (auto it = kw.find("ensure_ascii"); it != kw.end()) ensure_ascii = it->second.truthy();
            if (auto it = kw.find("sort_keys"); it != kw.end())    sort_keys = it->second.truthy();
            return JVal::make_str(dump_jval_json(v, ensure_ascii, indent, sort_keys));
        }
        if (name == "fromjson") {
            Json j;
            JsonParser jp(v.to_string());
            if (jp.parse(j)) return JVal::from_json(j);
            return JVal::make_none();
        }
        if (name == "trim" || name == "strip") {
            std::string chs = !args.empty() ? args[0].to_string() : "";
            return JVal::make_str(trim_chars(v.to_string(), args.empty() ? nullptr : &chs, true, true));
        }
        if (name == "lstrip") {
            std::string chs = !args.empty() ? args[0].to_string() : "";
            return JVal::make_str(trim_chars(v.to_string(), args.empty() ? nullptr : &chs, true, false));
        }
        if (name == "rstrip") {
            std::string chs = !args.empty() ? args[0].to_string() : "";
            return JVal::make_str(trim_chars(v.to_string(), args.empty() ? nullptr : &chs, false, true));
        }
        if (name == "length" || name == "count") {
            if (v.is_str()) return JVal::make_int((int64_t) v.sval.size());
            if (v.is_list() && v.lval) return JVal::make_int((int64_t) v.lval->size());
            if (v.is_dict() && v.mval) return JVal::make_int((int64_t) v.mval->keys.size());
            return JVal::make_int(0);
        }
        if (name == "string") return JVal::make_str(v.to_string());
        if (name == "safe")   return v;
        if (name == "int")    return JVal::make_int(v.as_int());
        if (name == "float")  return JVal::make_float(v.as_double());
        if (name == "bool")   return JVal::make_bool(v.truthy());
        if (name == "abs")    return (v.kind == JVal::INT) ? JVal::make_int(std::abs(v.ival)) : JVal::make_float(std::abs(v.as_double()));
        if (name == "default" || name == "d") {
            JVal def_v = !args.empty() ? args[0] : JVal::make_str("");
            bool use_bool = (args.size() > 1 && args[1].truthy());
            if (auto it = kw.find("boolean"); it != kw.end()) use_bool = it->second.truthy();
            if (v.is_undef() || (use_bool && !v.truthy())) return def_v;
            return v;
        }
        if (name == "lower") {
            std::string s = v.to_string();
            for (char & c : s) c = (char) std::tolower((unsigned char) c);
            return JVal::make_str(std::move(s));
        }
        if (name == "upper") {
            std::string s = v.to_string();
            for (char & c : s) c = (char) std::toupper((unsigned char) c);
            return JVal::make_str(std::move(s));
        }
        if (name == "capitalize") {
            std::string s = v.to_string();
            if (!s.empty()) {
                s[0] = (char) std::toupper((unsigned char) s[0]);
                for (size_t i = 1; i < s.size(); ++i) s[i] = (char) std::tolower((unsigned char) s[i]);
            }
            return JVal::make_str(std::move(s));
        }
        if (name == "title") {
            std::string s = v.to_string();
            bool nw = true;
            for (char & c : s) {
                if (std::isalpha((unsigned char) c)) {
                    c = nw ? (char) std::toupper((unsigned char) c) : (char) std::tolower((unsigned char) c);
                    nw = false;
                } else {
                    nw = true;
                }
            }
            return JVal::make_str(std::move(s));
        }
        if (name == "replace" && args.size() >= 2) {
            JVal copy = v;
            return eval_method(copy, "replace", args, kw);
        }
        if (name == "items") {
            JList out;
            if (v.is_dict() && v.mval) {
                for (size_t i = 0; i < v.mval->keys.size(); ++i) {
                    out.push_back(JVal::make_list({ JVal::make_str(v.mval->keys[i]), v.mval->vals[i] }));
                }
            }
            return JVal::make_list(std::move(out));
        }
        if (name == "keys") {
            JList out;
            if (v.is_dict() && v.mval) {
                for (const auto & k : v.mval->keys) out.push_back(JVal::make_str(k));
            }
            return JVal::make_list(std::move(out));
        }
        if (name == "values") {
            JList out;
            if (v.is_dict() && v.mval) out = v.mval->vals;
            return JVal::make_list(std::move(out));
        }
        if (name == "list") {
            if (v.is_list()) return v;
            if (v.is_str()) {
                JList out;
                for (char ch : v.sval) out.push_back(JVal::make_str(std::string(1, ch)));
                return JVal::make_list(std::move(out));
            }
            if (v.is_dict() && v.mval) {
                JList out;
                for (const auto & k : v.mval->keys) out.push_back(JVal::make_str(k));
                return JVal::make_list(std::move(out));
            }
            return JVal::make_list();
        }
        if (name == "reverse") {
            if (v.is_list() && v.lval) {
                JList out = *v.lval;
                std::reverse(out.begin(), out.end());
                return JVal::make_list(std::move(out));
            }
            if (v.is_str()) {
                std::string s = v.sval;
                std::reverse(s.begin(), s.end());
                return JVal::make_str(std::move(s));
            }
            return v;
        }
        if (name == "sort") {
            JList out;
            if (v.is_list() && v.lval) out = *v.lval;
            else if (v.is_dict() && v.mval) {
                for (const auto & k : v.mval->keys) out.push_back(JVal::make_str(k));
            }
            bool rev = false;
            std::string attr;
            if (auto it = kw.find("reverse"); it != kw.end()) rev = it->second.truthy();
            if (auto it = kw.find("attribute"); it != kw.end() && it->second.is_str()) attr = it->second.sval;
            auto get_k = [&](const JVal & x) -> JVal {
                if (!attr.empty() && x.is_dict() && x.mval) {
                    if (const JVal * fv = x.mval->find(attr)) return *fv;
                    return JVal::make_undef();
                }
                if (x.is_list() && x.lval && !x.lval->empty()) return (*x.lval)[0];
                return x;
            };
            std::stable_sort(out.begin(), out.end(), [&](const JVal & a, const JVal & b) {
                int c = jval_compare(get_k(a), get_k(b));
                return rev ? (c > 0) : (c < 0);
            });
            return JVal::make_list(std::move(out));
        }
        if (name == "dictsort") {
            JList out;
            if (v.is_dict() && v.mval) {
                bool case_sens = !args.empty() ? args[0].truthy() : false;
                std::string by = (args.size() >= 2) ? args[1].to_string() : "key";
                bool rev       = (args.size() >= 3) ? args[2].truthy() : false;
                if (auto it = kw.find("case_sensitive"); it != kw.end()) case_sens = it->second.truthy();
                if (auto it = kw.find("by");             it != kw.end()) by = it->second.to_string();
                if (auto it = kw.find("reverse");        it != kw.end()) rev = it->second.truthy();

                std::vector<size_t> idx(v.mval->keys.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
                auto norm_str = [&](const std::string & s) -> std::string {
                    if (case_sens) return s;
                    std::string r = s;
                    for (char & c : r) c = (char) std::tolower((unsigned char) c);
                    return r;
                };
                std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                    int c = 0;
                    if (by == "value") {
                        c = jval_compare(v.mval->vals[a], v.mval->vals[b]);
                    } else {
                        c = norm_str(v.mval->keys[a]).compare(norm_str(v.mval->keys[b]));
                        if (c == 0) c = v.mval->keys[a].compare(v.mval->keys[b]);
                    }
                    return rev ? (c > 0) : (c < 0);
                });
                out.reserve(idx.size());
                for (size_t i : idx) {
                    out.push_back(JVal::make_list({ JVal::make_str(v.mval->keys[i]), v.mval->vals[i] }));
                }
            }
            return JVal::make_list(std::move(out));
        }
        if (name == "first") {
            if (v.is_list() && v.lval && !v.lval->empty()) return v.lval->front();
            if (v.is_str() && !v.sval.empty()) return JVal::make_str(std::string(1, v.sval.front()));
            return JVal::make_undef();
        }
        if (name == "last") {
            if (v.is_list() && v.lval && !v.lval->empty()) return v.lval->back();
            if (v.is_str() && !v.sval.empty()) return JVal::make_str(std::string(1, v.sval.back()));
            return JVal::make_undef();
        }
        if (name == "join") {
            std::string sep = !args.empty() ? args[0].to_string() : "";
            std::string out;
            if (v.is_list() && v.lval) {
                for (size_t i = 0; i < v.lval->size(); ++i) {
                    if (i > 0) out += sep;
                    out += (*v.lval)[i].to_string();
                }
            }
            return JVal::make_str(std::move(out));
        }
        if ((name == "selectattr" || name == "rejectattr") && !args.empty() && v.is_list() && v.lval) {
            const bool keep_match = (name == "selectattr");
            const std::string attr = args[0].to_string();
            const std::string test_name = (args.size() >= 2) ? args[1].to_string() : "";
            JList test_args;
            for (size_t i = 2; i < args.size(); ++i) test_args.push_back(args[i]);
            JList out;
            for (const auto & item : *v.lval) {
                JVal fv = (item.is_dict() && item.mval && item.mval->find(attr)) ? *item.mval->find(attr) : JVal::make_undef();
                bool ok = test_name.empty() ? fv.truthy() : eval_test(fv, test_name, test_args);
                if (ok == keep_match) out.push_back(item);
            }
            return JVal::make_list(std::move(out));
        }
        if (name == "map" && v.is_list() && v.lval) {
            JList out;
            if (auto it = kw.find("attribute"); it != kw.end()) {
                const std::string attr = it->second.to_string();
                const auto dit = kw.find("default");
                const JVal def_v = (dit != kw.end()) ? dit->second : JVal::make_undef();
                for (const auto & item : *v.lval) {
                    if (item.is_dict() && item.mval && item.mval->find(attr)) out.push_back(*item.mval->find(attr));
                    else out.push_back(def_v);
                }
                return JVal::make_list(std::move(out));
            }
            if (!args.empty()) {
                const std::string fn = args[0].to_string();
                JList fargs(args.begin() + 1, args.end());
                for (const auto & item : *v.lval) out.push_back(eval_filter(item, fn, fargs, {}));
                return JVal::make_list(std::move(out));
            }
        }
        if (name == "indent") {
            int width = !args.empty() ? (int) args[0].as_int() : 4;
            bool first = (args.size() > 1 && args[1].truthy());
            std::string pad((size_t) std::max(0, width), ' ');
            std::string s = v.to_string();
            std::string out = first ? pad : "";
            for (size_t i = 0; i < s.size(); ++i) {
                out.push_back(s[i]);
                if (s[i] == '\n' && i + 1 < s.size() && s[i + 1] != '\n') out += pad;
            }
            return JVal::make_str(std::move(out));
        }
        return v;
    }

    JVal eval_method(JVal & obj, const std::string & m, const JList & args,
                     const std::unordered_map<std::string, JVal> & kw) {
        // Builtin json.loads / json.dumps
        if (obj.kind == JVal::BUILTIN_JSON) {
            if (m == "loads" && !args.empty()) {
                Json j;
                JsonParser jp(args[0].to_string());
                if (jp.parse(j)) return JVal::from_json(j);
                return JVal::make_none();
            }
            if (m == "dumps" && !args.empty()) {
                return eval_filter(args[0], "tojson", JList(args.begin() + 1, args.end()), kw);
            }
        }
        // Dict / Namespace methods
        if (obj.is_dict() && obj.mval) {
            if (m == "get") {
                if (args.empty()) return JVal::make_none();
                if (const JVal * v = obj.mval->find(args[0].to_string())) return *v;
                return (args.size() >= 2) ? args[1] : JVal::make_none();
            }
            if (m == "items")  return eval_filter(obj, "items", {}, {});
            if (m == "keys")   return eval_filter(obj, "keys", {}, {});
            if (m == "values") return eval_filter(obj, "values", {}, {});
            if (m == "copy") {
                JVal c = (obj.kind == JVal::NAMESPACE) ? JVal::make_namespace() : JVal::make_dict();
                *c.mval = *obj.mval;
                return c;
            }
            if (m == "update" && !args.empty() && args[0].is_dict() && args[0].mval) {
                for (size_t i = 0; i < args[0].mval->keys.size(); ++i) {
                    obj.mval->set(args[0].mval->keys[i], args[0].mval->vals[i]);
                }
                return JVal::make_none();
            }
            if (m == "pop" && !args.empty()) {
                const std::string k = args[0].to_string();
                if (const JVal * v = obj.mval->find(k)) {
                    JVal copy = *v;
                    obj.mval->erase(k);
                    return copy;
                }
                return (args.size() >= 2) ? args[1] : JVal::make_none();
            }
        }
        // List methods
        if (obj.is_list() && obj.lval) {
            if (m == "append" && !args.empty()) {
                obj.lval->push_back(args[0]);
                return JVal::make_none();
            }
            if (m == "extend" && !args.empty() && args[0].is_list() && args[0].lval) {
                obj.lval->insert(obj.lval->end(), args[0].lval->begin(), args[0].lval->end());
                return JVal::make_none();
            }
            if (m == "pop") {
                if (obj.lval->empty()) return JVal::make_none();
                int64_t idx = !args.empty() ? args[0].as_int() : ((int64_t) obj.lval->size() - 1);
                if (idx < 0) idx += (int64_t) obj.lval->size();
                if (idx >= 0 && idx < (int64_t) obj.lval->size()) {
                    JVal res = (*obj.lval)[(size_t) idx];
                    obj.lval->erase(obj.lval->begin() + (ptrdiff_t) idx);
                    return res;
                }
                return JVal::make_none();
            }
            if (m == "copy") return JVal::make_list(*obj.lval);
            if (m == "count" && !args.empty()) {
                int64_t cnt = 0;
                for (const auto & el : *obj.lval) {
                    if (jval_equal(el, args[0])) ++cnt;
                }
                return JVal::make_int(cnt);
            }
            if (m == "index" && !args.empty()) {
                for (size_t i = 0; i < obj.lval->size(); ++i) {
                    if (jval_equal((*obj.lval)[i], args[0])) return JVal::make_int((int64_t) i);
                }
                return JVal::make_int(-1);
            }
        }
        // String methods
        if (obj.is_str()) {
            const std::string & s = obj.sval;
            if (m == "strip")  return eval_filter(obj, "strip", args, kw);
            if (m == "lstrip") return eval_filter(obj, "lstrip", args, kw);
            if (m == "rstrip") return eval_filter(obj, "rstrip", args, kw);
            if (m == "lower")  return eval_filter(obj, "lower", {}, {});
            if (m == "upper")  return eval_filter(obj, "upper", {}, {});
            if (m == "title")  return eval_filter(obj, "title", {}, {});
            if (m == "capitalize") return eval_filter(obj, "capitalize", {}, {});
            if (m == "startswith" && !args.empty()) {
                auto check = [&](const std::string & p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; };
                if (args[0].is_list() && args[0].lval) {
                    for (const auto & p : *args[0].lval) if (check(p.to_string())) return JVal::make_bool(true);
                    return JVal::make_bool(false);
                }
                return JVal::make_bool(check(args[0].to_string()));
            }
            if (m == "endswith" && !args.empty()) {
                auto check = [&](const std::string & p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; };
                if (args[0].is_list() && args[0].lval) {
                    for (const auto & p : *args[0].lval) if (check(p.to_string())) return JVal::make_bool(true);
                    return JVal::make_bool(false);
                }
                return JVal::make_bool(check(args[0].to_string()));
            }
            if (m == "replace" && args.size() >= 2) {
                const std::string old_s = args[0].to_string();
                const std::string new_s = args[1].to_string();
                int64_t limit = (args.size() >= 3) ? args[2].as_int() : -1;
                if (old_s.empty()) return obj;
                std::string out;
                size_t cur = 0;
                int64_t cnt = 0;
                while (cur < s.size()) {
                    size_t pos = (limit < 0 || cnt < limit) ? s.find(old_s, cur) : std::string::npos;
                    if (pos == std::string::npos) { out.append(s, cur, std::string::npos); break; }
                    out.append(s, cur, pos - cur);
                    out += new_s;
                    cur = pos + old_s.size();
                    ++cnt;
                }
                return JVal::make_str(std::move(out));
            }
            if (m == "split") {
                JList out;
                int64_t maxsplit = (args.size() >= 2) ? args[1].as_int() : -1;
                if (args.empty() || args[0].is_none()) {
                    size_t i = 0;
                    int64_t sp = 0;
                    while (i < s.size()) {
                        while (i < s.size() && std::isspace((unsigned char) s[i])) ++i;
                        if (i >= s.size()) break;
                        if (maxsplit >= 0 && sp >= maxsplit) {
                            out.push_back(JVal::make_str(s.substr(i)));
                            break;
                        }
                        size_t b = i;
                        while (i < s.size() && !std::isspace((unsigned char) s[i])) ++i;
                        out.push_back(JVal::make_str(s.substr(b, i - b)));
                        ++sp;
                    }
                } else {
                    const std::string sep = args[0].to_string();
                    if (sep.empty()) { out.push_back(obj); return JVal::make_list(std::move(out)); }
                    size_t cur = 0;
                    int64_t sp = 0;
                    while (true) {
                        size_t pos = (maxsplit < 0 || sp < maxsplit) ? s.find(sep, cur) : std::string::npos;
                        if (pos == std::string::npos) {
                            out.push_back(JVal::make_str(s.substr(cur)));
                            break;
                        }
                        out.push_back(JVal::make_str(s.substr(cur, pos - cur)));
                        cur = pos + sep.size();
                        ++sp;
                    }
                }
                return JVal::make_list(std::move(out));
            }
            if (m == "rsplit" && !args.empty() && !args[0].is_none()) {
                const std::string sep = args[0].to_string();
                int64_t maxsplit = (args.size() >= 2) ? args[1].as_int() : -1;
                JList out;
                if (sep.empty()) { out.push_back(obj); return JVal::make_list(std::move(out)); }
                size_t end = s.size();
                int64_t sp = 0;
                while (true) {
                    size_t pos = (maxsplit < 0 || sp < maxsplit)
                                     ? (end >= sep.size() ? s.rfind(sep, end - sep.size()) : std::string::npos)
                                     : std::string::npos;
                    if (pos == std::string::npos) {
                        out.push_back(JVal::make_str(s.substr(0, end)));
                        break;
                    }
                    out.push_back(JVal::make_str(s.substr(pos + sep.size(), end - (pos + sep.size()))));
                    end = pos;
                    ++sp;
                }
                std::reverse(out.begin(), out.end());
                return JVal::make_list(std::move(out));
            }
            if (m == "splitlines") {
                JList out;
                size_t i = 0;
                while (i < s.size()) {
                    size_t b = i;
                    while (i < s.size() && s[i] != '\n' && s[i] != '\r') ++i;
                    out.push_back(JVal::make_str(s.substr(b, i - b)));
                    if (i < s.size() && s[i] == '\r') ++i;
                    if (i < s.size() && s[i] == '\n') ++i;
                }
                return JVal::make_list(std::move(out));
            }
            if (m == "join" && !args.empty()) {
                return eval_filter(args[0], "join", { obj }, {});
            }
            if (m == "find" && !args.empty()) {
                size_t p = s.find(args[0].to_string());
                return JVal::make_int(p == std::string::npos ? -1 : (int64_t) p);
            }
            if (m == "count" && !args.empty()) {
                const std::string sub = args[0].to_string();
                if (sub.empty()) return JVal::make_int((int64_t) s.size() + 1);
                int64_t cnt = 0;
                size_t cur = 0;
                while ((cur = s.find(sub, cur)) != std::string::npos) { ++cnt; cur += sub.size(); }
                return JVal::make_int(cnt);
            }
        }
        // Fallback: safe no-op for undefined objects
        if (obj.is_undef() || obj.is_none()) {
            if (m == "get") return (args.size() >= 2) ? args[1] : JVal::make_none();
            if (m == "items" || m == "keys" || m == "values") return JVal::make_list();
            if (m == "startswith" || m == "endswith") return JVal::make_bool(false);
            if (m == "strip" || m == "lstrip" || m == "rstrip") return JVal::make_str("");
        }
        throw std::runtime_error("unsupported Jinja method '." + m + "()'");
    }

    JVal eval_builtin(const std::string & fn, const JList & args,
                      const std::unordered_map<std::string, JVal> & kw,
                      const std::vector<std::pair<std::string, JVal>> & kw_ordered) {
        if (fn == "namespace") {
            JVal ns = JVal::make_namespace();
            if (!args.empty() && args[0].is_dict() && args[0].mval) {
                for (size_t i = 0; i < args[0].mval->keys.size(); ++i) {
                    ns.mval->set(args[0].mval->keys[i], args[0].mval->vals[i]);
                }
            }
            for (const auto & p : kw_ordered) ns.mval->set(p.first, p.second);
            return ns;
        }
        if (fn == "dict") {
            JVal d = JVal::make_dict();
            if (!args.empty() && args[0].is_dict() && args[0].mval) {
                for (size_t i = 0; i < args[0].mval->keys.size(); ++i) {
                    d.mval->set(args[0].mval->keys[i], args[0].mval->vals[i]);
                }
            }
            for (const auto & p : kw_ordered) d.mval->set(p.first, p.second);
            return d;
        }
        if (fn == "range") {
            int64_t start = 0, stop = 0, step = 1;
            if (args.size() == 1)      { stop = args[0].as_int(); }
            else if (args.size() == 2) { start = args[0].as_int(); stop = args[1].as_int(); }
            else if (args.size() >= 3) { start = args[0].as_int(); stop = args[1].as_int(); step = args[2].as_int(); }
            if (step == 0) throw std::runtime_error("range() step cannot be zero");
            JList out;
            for (int64_t i = start; (step > 0) ? (i < stop) : (i > stop); i += step) {
                out.push_back(JVal::make_int(i));
                if (out.size() > 100000) break;
            }
            return JVal::make_list(std::move(out));
        }
        if (fn == "len" && !args.empty())   return eval_filter(args[0], "length", {}, {});
        if (fn == "str")                    return JVal::make_str(args.empty() ? "" : args[0].to_string());
        if (fn == "int")                    return JVal::make_int(args.empty() ? 0 : args[0].as_int());
        if (fn == "float")                  return JVal::make_float(args.empty() ? 0.0 : args[0].as_double());
        if (fn == "bool")                   return JVal::make_bool(!args.empty() && args[0].truthy());
        if (fn == "list")                   return args.empty() ? JVal::make_list() : eval_filter(args[0], "list", {}, {});
        if (fn == "strftime_now") {
            std::string fmt = !args.empty() ? args[0].to_string() : "%Y-%m-%d";
            std::time_t t = std::time(nullptr);
            std::tm tm_buf = fpx::localtime_local(t);
            char buf[256] = {};
            std::strftime(buf, sizeof(buf), fmt.c_str(), &tm_buf);
            return JVal::make_str(buf);
        }
        if (fn == "raise_exception") {
            std::string msg = !args.empty() ? args[0].to_string() : "template raised exception";
            throw std::runtime_error("raise_exception: " + msg);
        }
        (void) kw;
        throw std::runtime_error("unknown Jinja function '" + fn + "'");
    }

    std::vector<std::shared_ptr<JDict>> scopes_;
    int                                 depth_ = 0;
    int                                 steps_ = 0;
};

// Normalize OpenAI-format messages into HF Jinja2 chat template conventions:
// - Parse tool_calls[].function.arguments JSON strings into dicts (required by Qwen3.8/Qwen4/MiniCPM5/Llama3!)
// - Map "developer" -> "system" if template doesn't reference "developer"
// - Mirror reasoning <-> reasoning_content when one is present
Json normalize_messages_for_jinja(const Json & messages, const std::string & tmpl) {
    const bool tmpl_knows_dev = (tmpl.find("developer") != std::string::npos);
    static const std::string kDsImgTok = "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>";
    const bool sanitize_ds_img = (tmpl.find(kDsImgTok) != std::string::npos);
    auto clean_text = [&](std::string s) -> std::string {
        if (sanitize_ds_img && s.find(kDsImgTok) != std::string::npos) {
            size_t p = 0;
            while ((p = s.find(kDsImgTok, p)) != std::string::npos) {
                s.replace(p, kDsImgTok.size(), "[deepseek_image]");
                p += 16;
            }
        }
        return s;
    };
    Json out = Json::make_arr();
    if (!messages.is_arr()) return out;

    for (const auto & m : messages.arr) {
        if (!m.is_obj()) continue;
        Json nm = Json::make_obj();
        for (size_t i = 0; i < m.keys.size(); ++i) {
            const std::string & k = m.keys[i];
            const Json & v        = m.vals[i];
            if (k == "role" && v.is_str()) {
                nm.set(k, Json::make_str((!tmpl_knows_dev && v.sval == "developer") ? "system" : v.sval));
            } else if (k == "tool_calls" && v.is_arr()) {
                Json ntcs = Json::make_arr();
                for (const auto & tc : v.arr) {
                    if (!tc.is_obj()) continue;
                    Json ntc = tc;
                    if (const Json * fn = tc.get("function"); fn && fn->is_obj()) {
                        Json nfn = *fn;
                        if (const Json * a = fn->get("arguments"); a && a->is_str()) {
                            Json parsed;
                            JsonParser jp(a->sval);
                            if (jp.parse(parsed) && parsed.is_obj()) {
                                nfn.set("arguments", std::move(parsed));
                            } else if (a->sval.empty()) {
                                nfn.set("arguments", Json::make_obj());
                            } else {
                                Json raw_obj = Json::make_obj();
                                raw_obj.set("_raw", Json::make_str(a->sval));
                                nfn.set("arguments", std::move(raw_obj));
                            }
                        } else if (!a || a->is_null()) {
                            nfn.set("arguments", Json::make_obj());
                        }
                        ntc.set("function", std::move(nfn));
                    }
                    ntcs.arr.push_back(std::move(ntc));
                }
                nm.set(k, std::move(ntcs));
            } else if (k == "content" && v.is_null()) {
                // Keep empty string when content is null (prevents NoneType errors in simple templates)
                nm.set(k, Json::make_str(""));
            } else if (k == "content" && v.is_arr()) {
                // Flatten OpenAI multimodal content part arrays ([{"type":"text","text":"..."}, {"type":"image_url",...}])
                // into plain text so text-only chat templates never crash or dump base64 image payloads into the prompt!
                std::string flat;
                bool saw_img = false;
                for (const auto & part : v.arr) {
                    if (part.is_str()) {
                        flat += part.sval;
                    } else if (part.is_obj()) {
                        const std::string tp = part.str_or("type", "");
                        if (tp == "text" || tp == "input_text" || tp == "output_text" || tp.empty()) {
                            flat += part.str_or("text", "");
                        } else if (tp == "image" || tp == "image_url") {
                            saw_img = true;
                        }
                    }
                }
                if (flat.empty() && saw_img) flat = "[image omitted: text-only model]";
                nm.set(k, Json::make_str(clean_text(std::move(flat))));
            } else if ((k == "content" || k == "reasoning_content" || k == "reasoning" || k == "thinking") && v.is_str()) {
                nm.set(k, Json::make_str(clean_text(v.sval)));
            } else {
                nm.set(k, v);
            }
        }
        // Mirror reasoning_content <-> reasoning when only one is provided
        if (nm.get("reasoning_content") && !nm.get("reasoning")) {
            nm.set("reasoning", *nm.get("reasoning_content"));
        } else if (nm.get("reasoning") && !nm.get("reasoning_content")) {
            nm.set("reasoning_content", *nm.get("reasoning"));
        }
        out.arr.push_back(std::move(nm));
    }
    return out;
}

bool ends_with_open_think(const std::string & prompt, const std::string & ts, const std::string & te) {
    if (ts.empty() || te.empty()) return false;
    size_t pos_s = prompt.rfind(ts);
    if (pos_s == std::string::npos) return false;
    size_t pos_e = prompt.rfind(te);
    return (pos_e == std::string::npos || pos_e < pos_s);
}

// Built-in canonical fallback templates for models without an embedded chat_template.
const char * kFallbackChatML =
    "{%- if tools %}"
    "{{- '<|im_start|>system\\n' }}"
    "{%- if messages and messages[0].role == 'system' %}{{- messages[0].content + '\\n\\n' }}{%- endif %}"
    "{{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n"
    "You are provided with function signatures within <tools></tools> XML tags:\\n<tools>' }}"
    "{%- for tool in tools %}{{- '\\n' + (tool | tojson) }}{%- endfor %}"
    "{{- '\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n"
    "<tool_call>\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n</tool_call><|im_end|>\\n' }}"
    "{%- elif messages and messages[0].role == 'system' %}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for m in messages %}"
    "{%- if not (loop.first and m.role == 'system') %}"
    "{%- if m.role == 'tool' %}"
    "{{- '<|im_start|>user\\n<tool_response>\\n' + (m.content | string) + '\\n</tool_response><|im_end|>\\n' }}"
    "{%- elif m.role == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if m.content %}{{- m.content }}{%- endif %}"
    "{%- if m.tool_calls %}{%- for tc in m.tool_calls %}"
    "{{- '\\n<tool_call>\\n{\"name\": ' + (tc.function.name | tojson) + ', \"arguments\": ' + (tc.function.arguments | tojson) + '}\\n</tool_call>' }}"
    "{%- endfor %}{%- endif %}"
    "{{- '<|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>' + m.role + '\\n' + (m.content | string) + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

const char * kFallbackLlama3 =
    "{{- bos_token }}"
    "{%- if tools or (messages and messages[0].role == 'system') %}"
    "{{- '<|start_header_id|>system<|end_header_id|>\\n\\n' }}"
    "{%- if messages and messages[0].role == 'system' %}{{- messages[0].content }}{%- endif %}"
    "{%- if tools %}"
    "{{- '\\n\\nEnvironment: ipython\\nCutting Knowledge Date: December 2023\\n\\n"
    "You have access to the following functions. To call a function, respond with <|python_tag|>{\"name\": \"...\", \"parameters\": {...}}<|eom_id|>:\\n' }}"
    "{%- for tool in tools %}{{- (tool | tojson) + '\\n' }}{%- endfor %}"
    "{%- endif %}"
    "{{- '<|eot_id|>' }}"
    "{%- endif %}"
    "{%- for m in messages %}"
    "{%- if not (loop.first and m.role == 'system') %}"
    "{%- if m.role == 'tool' %}"
    "{{- '<|start_header_id|>ipython<|end_header_id|>\\n\\n' + (m.content | string) + '<|eot_id|>' }}"
    "{%- elif m.role == 'assistant' %}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{%- if m.content %}{{- m.content }}{%- endif %}"
    "{%- if m.tool_calls %}{%- for tc in m.tool_calls %}"
    "{{- '<|python_tag|>{\"name\": ' + (tc.function.name | tojson) + ', \"parameters\": ' + (tc.function.arguments | tojson) + '}' }}"
    "{%- endfor %}{{- '<|eom_id|>' }}{%- else %}{{- '<|eot_id|>' }}{%- endif %}"
    "{%- else %}"
    "{{- '<|start_header_id|>' + m.role + '<|end_header_id|>\\n\\n' + (m.content | string) + '<|eot_id|>' }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{%- endif %}";

const char * kFallbackMistral =
    "{{- bos_token }}"
    "{%- set ns = namespace(sys='') %}"
    "{%- if messages and messages[0].role == 'system' %}{%- set ns.sys = messages[0].content + '\\n\\n' %}{%- endif %}"
    "{%- for m in messages %}"
    "{%- if not (loop.first and m.role == 'system') %}"
    "{%- if m.role == 'user' %}"
    "{%- if tools and loop.last %}{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}{%- endif %}"
    "{{- '[INST]' + ns.sys + (m.content | string) + '[/INST]' }}"
    "{%- set ns.sys = '' %}"
    "{%- elif m.role == 'tool' %}"
    "{{- '[TOOL_RESULTS]{\"content\": ' + ((m.content | string) | tojson) + '}[/TOOL_RESULTS]' }}"
    "{%- elif m.role == 'assistant' %}"
    "{%- if m.content %}{{- m.content }}{%- endif %}"
    "{%- if m.tool_calls %}{{- '[TOOL_CALLS]' + (m.tool_calls | tojson) }}{%- endif %}"
    "{{- eos_token }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}";

const char * kFallbackGemma =
    "{{- bos_token }}"
    "{%- set ns = namespace(sys='') %}"
    "{%- if messages and messages[0].role == 'system' %}{%- set ns.sys = messages[0].content + '\\n\\n' %}{%- endif %}"
    "{%- for m in messages %}"
    "{%- if not (loop.first and m.role == 'system') %}"
    "{%- set role = 'model' if m.role == 'assistant' else 'user' %}"
    "{{- '<start_of_turn>' + role + '\\n' + (ns.sys if role == 'user' else '') + (m.content | string) + '<end_of_turn>\\n' }}"
    "{%- if role == 'user' %}{%- set ns.sys = '' %}{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<start_of_turn>model\\n' }}{%- endif %}";

const char * kFallbackDeepSeek =
    "{{- bos_token }}"
    "{%- if messages and messages[0].role == 'system' %}{{- messages[0].content }}{%- endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'user' %}{{- '<\xef\xbd\x9c" "User\xef\xbd\x9c>' + (m.content | string) }}"
    "{%- elif m.role == 'assistant' %}{{- '<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>' + (m.content | string) + eos_token }}"
    "{%- elif m.role == 'tool' %}{{- '<\xef\xbd\x9c" "User\xef\xbd\x9c>' + (m.content | string) }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>' }}{%- endif %}";

} // namespace

// -----------------------------------------------------------------------------
// 5. Public API
// -----------------------------------------------------------------------------

JinjaRenderResult render_jinja_template(const std::string & tmpl, const Json & context) {
    JinjaRenderResult res;
    try {
        // Standard Jinja2 default (keep_trailing_newline=False, matching HuggingFace transformers / vLLM):
        // strip a single trailing POSIX EOF newline from the template source (explicit {{- '\n' }} is preserved).
        std::string src = tmpl;
        if (!src.empty() && src.back() == '\n') {
            src.pop_back();
            if (!src.empty() && src.back() == '\r') src.pop_back();
        }
        auto chunks = tokenize_template(src);
        TemplateParser tp(std::move(chunks));
        auto ast = tp.parse_until({});
        Evaluator ev(JVal::from_json(context));
        res.text = ev.render(ast);
        res.ok   = true;
    } catch (const std::exception & ex) {
        res.ok    = false;
        res.error = ex.what();
    }
    return res;
}

JinjaRenderResult render_chat_template(const std::string & tmpl,
                                       const Json & messages,
                                       const Json * tools,
                                       bool add_generation_prompt,
                                       const std::string & bos_token,
                                       const std::string & eos_token,
                                       const Json * extra_kwargs) {
    Json ctx = Json::make_obj();
    ctx.set("messages", normalize_messages_for_jinja(messages, tmpl));
    if (tools && tools->is_arr() && !tools->arr.empty()) {
        ctx.set("tools", *tools);
    }
    ctx.set("add_generation_prompt", Json::make_bool(add_generation_prompt));
    ctx.set("bos_token", Json::make_str(bos_token));
    ctx.set("eos_token", Json::make_str(eos_token));

    if (extra_kwargs && extra_kwargs->is_obj()) {
        for (size_t i = 0; i < extra_kwargs->keys.size(); ++i) {
            ctx.set(extra_kwargs->keys[i], extra_kwargs->vals[i]);
        }
    }

    JinjaRenderResult res = render_jinja_template(tmpl, ctx);
    if (res.ok) {
        res.thinking_open = ends_with_open_think(res.text, "<think>", "</think>") ||
                            ends_with_open_think(res.text, "<thought>", "</thought>") ||
                            ends_with_open_think(res.text, "<|thought|>", "<|/thought|>") ||
                            ends_with_open_think(res.text, "<|channel>thought\n", "<channel|>");
    }
    return res;
}

std::string select_fallback_chat_template(const ModelConfig & cfg, const SimpleTokenizer & tok) {
    if (tok.find_token_id("<|im_start|>") >= 0 && tok.find_token_id("<|im_end|>") >= 0) {
        return kFallbackChatML;
    }
    if (tok.find_token_id("<|start_header_id|>") >= 0 && tok.find_token_id("<|eot_id|>") >= 0) {
        return kFallbackLlama3;
    }
    if (tok.find_token_id("<start_of_turn>") >= 0 && tok.find_token_id("<end_of_turn>") >= 0) {
        return kFallbackGemma;
    }
    if (tok.find_token_id("<\xef\xbd\x9c" "User\xef\xbd\x9c>") >= 0 ||
        cfg.architecture.find("deepseek") != std::string::npos) {
        return kFallbackDeepSeek;
    }
    if (tok.find_token_id("[INST]") >= 0 || cfg.architecture.find("mistral") != std::string::npos) {
        return kFallbackMistral;
    }
    return kFallbackChatML;
}

ChatTemplateProfile build_chat_template_profile(const ModelConfig & cfg,
                                                const SimpleTokenizer & tok,
                                                const std::string & override_tmpl) {
    ChatTemplateProfile prof;
    if (!override_tmpl.empty()) {
        prof.effective_tmpl = override_tmpl;
        prof.family         = "custom-jinja";
    } else if (!cfg.chat_template.empty()) {
        prof.effective_tmpl = cfg.chat_template;
        prof.family         = "embedded-jinja";
    } else {
        prof.effective_tmpl = select_fallback_chat_template(cfg, tok);
        if (prof.effective_tmpl == kFallbackLlama3)        prof.family = "llama3";
        else if (prof.effective_tmpl == kFallbackMistral)  prof.family = "mistral";
        else if (prof.effective_tmpl == kFallbackGemma)    prof.family = "gemma";
        else if (prof.effective_tmpl == kFallbackDeepSeek) prof.family = "deepseek";
        else                                               prof.family = "chatml";
    }

    // Auto-detect thinking delimiters from template + tokenizer vocab.
    struct ThinkPair { const char * s; const char * e; };
    static const ThinkPair kPairs[] = {
        { "<|channel>thought\n", "<channel|>"   },
        { "[THINK]",             "[/THINK]"     },
        { "<think>",             "</think>"     },
        { "<thought>",           "</thought>"   },
        { "<|thought|>",         "<|/thought|>" },
        { "<|thinking|>",        "<|/thinking|>" },
    };
    for (const auto & tp : kPairs) {
        const bool in_tmpl = (prof.effective_tmpl.find(tp.e) != std::string::npos);
        const bool in_tok  = (tok.find_token_id(tp.e) >= 0);
        if (in_tmpl || in_tok) {
            prof.think_start    = tp.s;
            prof.think_end      = tp.e;
            prof.id_think_start = tok.find_token_id(tp.s);
            prof.id_think_end   = tok.find_token_id(tp.e);
            break;
        }
    }

    // Auto-detect tool-calling dialects present in template or tokenizer.
    const std::string & t = prof.effective_tmpl;
    prof.uses_minicpm_xml  = (t.find("<function name=\"") != std::string::npos) || (cfg.architecture == "minicpm5_moe");
    prof.uses_llama_python = (t.find("<|python_tag|>") != std::string::npos) || (tok.find_token_id("<|python_tag|>") >= 0);
    prof.uses_mistral_tc   = (t.find("[TOOL_CALLS]") != std::string::npos) || (tok.find_token_id("[TOOL_CALLS]") >= 0);
    prof.uses_deepseek_tc  = (t.find("tool\xe2\x96\x81" "call") != std::string::npos);
    prof.uses_dsml_tc      = (t.find("\xef\xbd\x9c" "DSML\xef\xbd\x9c") != std::string::npos) ||
                             (cfg.architecture == "deepseek41");
    prof.uses_glm_tc       = (t.find("<arg_key>") != std::string::npos);
    prof.uses_gemma4_tc    = (t.find("<|tool_call>") != std::string::npos) || (tok.find_token_id("<|tool_call>") >= 0);

    // Auto-collect canonical end-of-turn stop token IDs present in this model's vocabulary.
    static const char * kStopToks[] = {
        "<|im_end|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<end_of_turn>",
        "<turn|>",
        "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
        "<|endoftext|>",
        "<|return|>",
        "</s>",
    };
    for (const char * st : kStopToks) {
        const int32_t id = tok.find_token_id(st);
        if (id >= 0 && std::find(prof.stop_token_ids.begin(), prof.stop_token_ids.end(), id) == prof.stop_token_ids.end()) {
            prof.stop_token_ids.push_back(id);
        }
    }
    if (cfg.eos_token_id >= 0 &&
        std::find(prof.stop_token_ids.begin(), prof.stop_token_ids.end(), cfg.eos_token_id) == prof.stop_token_ids.end()) {
        prof.stop_token_ids.push_back(cfg.eos_token_id);
    }
    for (int32_t eid : cfg.extra_eos_token_ids) {
        if (eid >= 0 &&
            std::find(prof.stop_token_ids.begin(), prof.stop_token_ids.end(), eid) == prof.stop_token_ids.end()) {
            prof.stop_token_ids.push_back(eid);
        }
    }
    if (prof.uses_glm_tc || t.find("<|observation|>") != std::string::npos) {
        for (const char * gst : { "<|user|>", "<|observation|>" }) {
            const int32_t gid = tok.find_token_id(gst);
            if (gid >= 0 &&
                std::find(prof.stop_token_ids.begin(), prof.stop_token_ids.end(), gid) == prof.stop_token_ids.end()) {
                prof.stop_token_ids.push_back(gid);
            }
        }
    }
    if (prof.uses_gemma4_tc) {
        const int32_t trid = tok.find_token_id("<|tool_response>");
        if (trid >= 0 &&
            std::find(prof.stop_token_ids.begin(), prof.stop_token_ids.end(), trid) == prof.stop_token_ids.end()) {
            prof.stop_token_ids.push_back(trid);
        }
    }
    return prof;
}

} // namespace rocmfpx
