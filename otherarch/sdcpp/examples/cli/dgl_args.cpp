#include "dgl.h"

#include <cctype>
#include <set>
#include <stdexcept>
#include <string_view>

#include "json.hpp"

namespace {

    bool is_name_start(char c) {
        return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
    }

    bool is_digit(char c) {
        return c >= '0' && c <= '9';
    }

    struct Literal {
        size_t begin;
        size_t end;
        std::string_view type;
    };

    // Scan value boundaries for substitution. The DGL compiler validates each value's grammar.
    class VarScanner {
        std::string_view source_;
        size_t offset_;

        char current() const {
            return offset_ < source_.size() ? source_[offset_] : '\0';
        }

        char peek() {
            while (offset_ < source_.size()) {
                if (std::isspace(static_cast<unsigned char>(current()))) {
                    ++offset_;
                } else if (current() == '#' || source_.substr(offset_, 2) == "//") {
                    const auto newline = source_.find('\n', offset_);
                    offset_            = newline == std::string_view::npos ? source_.size() : newline;
                } else {
                    break;
                }
            }
            return current();
        }

        void skip_string() {
            ++offset_;
            while (offset_ < source_.size()) {
                const char c = source_[offset_++];
                if (c == '"')
                    return;
                if (c == '\\' && offset_ < source_.size())
                    ++offset_;
            }
            throw std::runtime_error("unterminated DGL string");
        }

        void skip_container() {
            std::string closing;
            do {
                const char c = peek();
                switch (c) {
                    case '[':
                        closing.push_back(']');
                        break;
                    case '{':
                        closing.push_back('}');
                        break;
                    case '(':
                        closing.push_back(')');
                        break;
                    case ']':
                    case '}':
                    case ')':
                        if (c != closing.back())
                            throw std::runtime_error("mismatched DGL literal delimiters");
                        closing.pop_back();
                        break;
                    case '"':
                        skip_string();
                        continue;
                    case '\0':
                        throw std::runtime_error("unterminated DGL literal");
                    default:
                        break;
                }
                ++offset_;
            } while (!closing.empty());
        }

        void digits() {
            if (!is_digit(current()))
                throw std::runtime_error("expected a digit in DGL number");
            do {
                ++offset_;
            } while (is_digit(current()));
        }

        std::string_view number() {
            if (current() == '+' || current() == '-') {
                ++offset_;
                peek();
            }
            digits();
            bool floating = false;
            if (current() == '.') {
                floating = true;
                ++offset_;
                digits();
            }
            if (current() == 'e' || current() == 'E') {
                floating = true;
                ++offset_;
                if (current() == '+' || current() == '-')
                    ++offset_;
                digits();
            }
            return floating ? "float" : "integer";
        }

    public:
        explicit VarScanner(std::string_view source, size_t offset = 0)
            : source_(source), offset_(offset) {}

        bool take(char c) {
            if (peek() != c)
                return false;
            ++offset_;
            return true;
        }

        bool done() {
            peek();
            return offset_ == source_.size();
        }

        std::string_view name() {
            if (!is_name_start(peek()))
                return {};
            const size_t begin = offset_++;
            while (is_name_start(current()) || is_digit(current()))
                ++offset_;
            return source_.substr(begin, offset_ - begin);
        }

        Literal literal() {
            peek();
            const size_t begin = offset_;
            size_t groups      = 0;
            while (take('('))
                ++groups;

            const char c = peek();
            std::string_view type;
            if (c == '"') {
                skip_string();
                type = "string";
            } else if (c == '[' || c == '{') {
                skip_container();
                type = c == '[' ? "list" : "dict";
            } else if (is_digit(c) || c == '+' || c == '-') {
                type = number();
            } else {
                const auto word = name();
                if (word != "true" && word != "false")
                    throw std::runtime_error("expected a DGL literal");
                type = "boolean";
            }
            for (; groups > 0; --groups) {
                if (!take(')'))
                    throw std::runtime_error("expected ')' after DGL literal");
            }
            return {begin, offset_, type};
        }
    };

    std::string override_value(const std::string& value, std::string_view type) {
        if (type == "string")
            return nlohmann::json(value).dump();
        VarScanner scanner(value);
        const auto literal = scanner.literal();
        if (!scanner.done())
            throw std::runtime_error("expected a single DGL literal");
        if (literal.type != type)
            throw std::runtime_error("expected a DGL " + std::string(type) + " literal");
        return value.substr(literal.begin, literal.end - literal.begin);
    }

}  // namespace

void apply_dgl_args(std::string& source, const DGLScriptArgs& args) {
    struct Replacement {
        Literal literal;
        std::string value;
    };
    const size_t bom = source.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0;
    VarScanner script(source, bom);
    std::vector<Replacement> replacements;
    std::set<std::string_view> matched;
    if (script.name() == "var") {
        if (!script.take('{'))
            throw std::runtime_error("expected '{' after DGL var");
        while (!script.take('}')) {
            const auto name = script.name();
            if (name.empty() || !script.take('='))
                throw std::runtime_error("expected NAME=VALUE or '}' in DGL var block");
            auto literal = script.literal();
            script.take(';');

            const auto arg = args.find(name);
            if (arg == args.end() || !matched.insert(name).second)
                continue;
            try {
                auto value = override_value(arg->second, literal.type);
                // A closing parenthesis in the original value can separate it from the next name.
                if (literal.end < source.size() && is_name_start(source[literal.end]))
                    value += ' ';
                replacements.push_back({literal, std::move(value)});
            } catch (const std::exception& error) {
                throw std::runtime_error("invalid --dgl-arg '" + arg->first + "': " + error.what());
            }
        }
    }
    for (const auto& arg : args) {
        if (!matched.count(arg.first))
            throw std::runtime_error("unknown --dgl-arg '" + arg.first + "' in DGL var block");
    }
    for (auto it = replacements.rbegin(); it != replacements.rend(); ++it) {
        source.replace(it->literal.begin, it->literal.end - it->literal.begin, it->value);
    }
}
