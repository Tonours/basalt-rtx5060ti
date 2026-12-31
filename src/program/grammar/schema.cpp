// src/program/grammar/schema.cpp - see schema.hpp. The JSON-schema conversion is a port of llama.cpp's
// json-schema-to-grammar (schema_convert.cpp, json_schema.cpp); this file dispatches requests to the answer and tool-call grammars.
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/reply_form.hpp"

#include <stdexcept>

#include "grammar_cache.hpp"
#include "schema_internal.hpp"

namespace basalt::program::grammar {

std::string json_schema_to_gbnf(const JsonValue& schema, std::string& err, const std::string& header) {
    try {
        const SchemaDocument doc = build_schema_document(schema);
        if (header.empty()) return schema_document_to_gbnf(doc);
        SchemaConverter c;
        c.add_rule("root", gbnf_format_literal(header) + " " + c.add_schema("answer", *doc.root));
        c.check_errors();
        return c.format_grammar();
    } catch (const std::invalid_argument& e) {
        err = std::string("schema: ") + e.what();
    } catch (const std::runtime_error& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
    }
    return "";
}

std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err, const std::string& header) {
    JsonValue schema;
    if (!JsonReader::parse(schema_json, schema, err)) return "";
    return json_schema_to_gbnf(schema, err, header);
}

namespace {

using Type = JsonValue::Type;

const JsonValue& default_object_schema() {
    static const JsonValue obj = [] {
        JsonValue v;
        v.type = Type::Object;
        JsonValue s;
        s.type = Type::String;
        s.s = "object";
        v.set("type", std::move(s));
        return v;
    }();
    return obj;
}

void collect_names(const JsonValue& tools, std::vector<std::string>& names) {
    for (const JsonValue& t : tools.items) {
        const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
        const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
        if (nm && nm->is(Type::String)) names.push_back(nm->s);
    }
}

/// "parallel": false (parallel_tool_calls: false) limits a reply to one call
bool parallel_calls(const JsonValue& req) {
    const JsonValue* p = req.get("parallel");
    return !(p && p->is(Type::Bool) && !p->b);
}
}  // namespace

RequestGrammar grammar_from_request(const JsonValue& req, std::string& err) {
    err.clear();
    RequestGrammar out;
    const JsonValue* kind = req.is(Type::Object) ? req.get("kind") : nullptr;
    if (!kind || !kind->is(Type::String)) {
        err = "grammar: missing kind";
        return out;
    }
    if (const JsonValue* think = req.get("think"); think && think->is(Type::Bool)) out.think = think->b;
    std::string gbnf;
    if (kind->s == "text") {   // no grammar
        if (const JsonValue* calls = req.get("calls"); calls && calls->is(Type::Bool)) out.calls = calls->b;
        return out;
    }
    if (kind->s == "json_object" || kind->s == "json_schema") {
        const JsonValue* schema = &default_object_schema();
        if (kind->s == "json_schema") {
            schema = req.get("schema");
            if (!schema) {
                err = "grammar: json_schema needs a schema";
                return out;
            }
        }
        if (const JsonValue* tools = req.get("tools")) {   // tool calls or the JSON answer, from the first answer token
            if (!tools->is(Type::Array)) {
                err = "grammar: tools needs an array";
                return out;
            }
            collect_names(*tools, out.call_names);
            ToolGrammarOptions opt;
            opt.multiple_calls = parallel_calls(req);
            opt.take_head = !tool_form().call_start.empty();
            gbnf = tool_call_gbnf(*tools, opt, err, schema);
        } else {
            gbnf = json_schema_to_gbnf(*schema, err, reply_form().answer_header);
        }
        out.unique_json_keys = out.call_names.empty() || tool_form().json_args;
        if (const std::string& header = reply_form().answer_header; !header.empty()) {   // the grammar starts at the answer's header or a call
            out.triggers.words = {header};
            if (!out.call_names.empty()) {
                if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
                else out.triggers.words.push_back(tool_form().trigger);
            }
            out.triggers.once = true;
        }
    } else if (kind->s == "gbnf") {
        // a grammar written out: the raw-completion API's request field, held from the first generated token
        const JsonValue* text = req.get("bnf");
        if (!text || !text->is(Type::String)) {
            err = "grammar: gbnf needs a string";
            return out;
        }
        out.grammar = Grammar::parse(text->s, err);
        return out;
    } else if (kind->s == "tools") {
        const JsonValue* tools = req.get("tools");
        if (!tools || !tools->is(Type::Array)) {
            err = "grammar: tools needs an array";
            return out;
        }
        std::string only;   // a named choice
        if (const JsonValue* tc = req.get("tool_choice")) {
            if (tc->is(Type::String) && tc->s == "none") return out;
            if (tc->is(Type::String) && tc->s == "required") out.must_call = true;
            if (tc->is(Type::Object)) {
                const JsonValue* ty = tc->get("type");
                if (ty && ty->is(Type::String)) {
                    if (ty->s == "none") return out;
                    if (ty->s == "any" || ty->s == "required") out.must_call = true;
                }
                const JsonValue* fn = tc->get("function");
                const JsonValue* nm = fn && fn->is(Type::Object) ? fn->get("name") : tc->get("name");
                if (nm && nm->is(Type::String) && !nm->s.empty()) {
                    only = nm->s;
                    out.must_call = true;
                }
            }
        }
        JsonValue filtered;
        const JsonValue* active_list = tools;
        if (!only.empty()) {
            filtered.type = Type::Array;
            for (const JsonValue& t : tools->items) {
                const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
                const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
                if (nm && nm->is(Type::String) && nm->s == only) filtered.items.push_back(t);
            }
            active_list = &filtered;
        }
        collect_names(*active_list, out.call_names);
        ToolGrammarOptions opt;
        opt.multiple_calls = parallel_calls(req);
        opt.include_head = out.must_call && !out.think && !tool_form().call_head.empty();
        opt.take_head = !tool_form().call_start.empty();
        gbnf = tool_call_gbnf(*active_list, opt, err);
        out.unique_json_keys = tool_form().json_args;
        if (!opt.include_head) {
            if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
            else out.triggers.words = {tool_form().trigger};
            out.triggers.once = !opt.multiple_calls;   // parallel_tool_calls: false: the call is the last thing before the end
        }
    } else {
        err = "grammar: unknown kind '" + kind->s + "'";
        return out;
    }
    if (gbnf.empty()) return out;
    out.grammar = Grammar::parse(gbnf, err);
    return out;
}

RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err) {
    err.clear();
    const uint64_t tf_ep = tool_form_epoch();
    const uint64_t rf_ep = reply_form_epoch();
    RequestGrammar out;
    if (lookup_cached_request(tf_ep, rf_ep, grammar_json, out)) return out;
    JsonValue req;
    if (!JsonReader::parse(grammar_json, req, err)) return out;
    out = grammar_from_request(req, err);
    if (err.empty() && tf_ep == tool_form_epoch() && rf_ep == reply_form_epoch()) {
        store_cached_request(tf_ep, rf_ep, grammar_json, out);
    }
    return out;
}

}  // namespace basalt::program::grammar
