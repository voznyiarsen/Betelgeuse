#include "parsers.h"

// Inkling 2 (Inkling-2-Mini) format:
// - Each assistant message starts with <|message_model|>, which the model emits itself.
// - Reasoning:  <|content_thinking|>{reasoning}<|end_message|>
// - Content:    <|content_text|>{content}<|end_message|>
// - Tool call:  {function name}<|content_invoke_tool_json|>{...}<|end_message|>
//
// The function name is emitted as plain text in front of the JSON marker, so the
// autoparser folds the analysis probe name into the tool section marker and real
// tool calls never parse. Use a dedicated parser that skips that name and reads
// it from the JSON payload instead.

namespace {

constexpr const char * THINK_START = "<|content_thinking|>";
constexpr const char * TEXT_START  = "<|content_text|>";
constexpr const char * TOOL_START  = "<|content_invoke_tool_json|>";
constexpr const char * MSG_END     = "<|end_message|>";

// the template makes one message block per content part, but a media marker comes inside the text of a message
// <header><|content_text|>{media}text<|end_message|> --> <header>{media}<|end_message|><header><|content_text|>text<|end_message|>
void inkling_split_media(common_chat_prompt & prompt) {
    const std::string TEXT      = "<|content_text|>";
    const std::string END       = "<|end_message|>";
    const std::string MEDIA_BEG = "<__media_";
    const std::string MEDIA_END = "__>";

    std::vector<common_chat_prompt_part> out;
    for (size_t i = 0; i < prompt.parts.size(); i++) {
        const auto & part = prompt.parts[i];
        const bool in_text_block = part.is_input && part.text.find(MEDIA_BEG) != std::string::npos &&
            !out.empty() && !out.back().is_input && string_ends_with(out.back().text, TEXT) &&
            i + 1 < prompt.parts.size() && !prompt.parts[i + 1].is_input && string_starts_with(prompt.parts[i + 1].text, END);
        const size_t header_pos = in_text_block ? out.back().text.rfind("<|message_") : std::string::npos;
        if (header_pos == std::string::npos) {
            out.push_back(part);
            continue;
        }
        const std::string header = out.back().text.substr(header_pos, out.back().text.size() - TEXT.size() - header_pos);

        std::string rest = part.text;
        for (bool first = true; !rest.empty(); first = false) {
            const size_t beg      = rest.find(MEDIA_BEG);
            const size_t end      = beg == std::string::npos ? beg : rest.find(MEDIA_END, beg);
            const bool   is_media = beg == 0 && end != std::string::npos;
            const size_t len      = is_media ? end + MEDIA_END.size() : (end == std::string::npos ? rest.size() : beg);
            if (!first) {
                out.push_back({ END + header + (is_media ? "" : TEXT), false });
            } else if (is_media) {
                // mtmd opens the media block
                out.back().text.resize(out.back().text.size() - TEXT.size());
            }
            out.push_back({ rest.substr(0, len), true });
            rest.erase(0, len);
        }
    }
    prompt.parts = std::move(out);
}

}  // namespace

common_chat_params common_chat_params_init_inkling2(const common_chat_template & tmpl,
                                                    const autoparser::generation_params & inputs) {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;
    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = { MSG_END };
    data.preserved_tokens   = { "<|message_model|>", THINK_START, TEXT_START, TOOL_START, MSG_END };

    inkling_split_media(data.prompt);

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|message_model|>"   },
        { COMMON_CHAT_ROLE_USER,      "<|message_user|>"    },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|message_system|>"  },
        { COMMON_CHAT_ROLE_TOOL,      "<|message_tool|>"    },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;
        data.generation_prompt += THINK_START + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += std::string(MSG_END) + TEXT_START + msg.render_content() + MSG_END;
        }
        data.prompt.append(data.generation_prompt);
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto header    = p.literal("<|message_model|>");
        auto reasoning = p.eps();
        if (extract_reasoning) {
            reasoning = p.zero_or_more(p.optional(header) + THINK_START + p.reasoning(p.until(MSG_END)) + MSG_END);
        }

        if (has_response_format) {
            return reasoning + p.optional(header) + p.optional(p.literal(TEXT_START)) +
                   p.content(p.schema(p.json(), "response-format", inputs.json_schema)) + p.optional(p.literal(MSG_END)) + p.end();
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                auto              params   = common_chat_tool_parameters(function);

                auto body = p.tool_open(p.literal("{")) + p.space() +
                            p.literal("\"name\"") + p.space() + p.literal(":") + p.space() +
                            p.literal("\"") + p.tool_name(p.literal(name)) + p.literal("\"") + p.space() +
                            p.literal(",") + p.space() +
                            p.literal("\"args\"") + p.space() + p.literal(":") + p.space() +
                            p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", params)) +
                            p.space() + p.tool_close(p.literal("}"));
                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(body));
            });

            // Whatever precedes the JSON marker is the function name rendered by the
            // template. Drop it instead of exposing it as assistant content. Keep the
            // name-skipping inside the trigger rule so the grammar covers all calls.
            auto call       = p.until(TOOL_START) + TOOL_START + tool_choice + MSG_END;
            auto max_calls  = inputs.parallel_tool_calls ? -1 : 1;
            auto calls      = p.trigger_rule("tool-call", p.repeat(call, 1, max_calls));
            auto tool_part  = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? calls : p.optional(calls);
            auto content_msg = p.optional(header) + TEXT_START + p.content(p.until(MSG_END)) + MSG_END;

            return reasoning + p.zero_or_more(content_msg) + tool_part + p.end();
        }

        auto content_msg = p.rule("content",
            p.optional(header) + p.optional(p.literal(TEXT_START)) + p.content(p.until_one_of({MSG_END, TOOL_START})) + p.literal(MSG_END));
        auto truncated_tail = p.optional(header) + p.optional(p.literal(TEXT_START)) + p.until(TOOL_START) + p.rest();
        return reasoning + p.zero_or_more(content_msg) + p.optional(truncated_tail) + p.end();
    });

    if (include_grammar) {
        data.grammar_lazy = !(has_response_format || (has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED));
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });
        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, TOOL_START },
        };
    }

    return data;
}
