"""kindi's render() against the model's own chat template (INK2_TEST_TEMPLATE), and the
reasoning-effort handling of a request. CPU only.

jinja2 is not installed here, so the expected prompts are written out by hand from the template, case by case
(each string below is what the template emits; render() adds only the generation prompt ``<|message_model|>``).
When jinja2 is importable and the template file exists, the same matrix is also rendered with the real template
(HF's tojson: ensure_ascii off) and compared byte for byte."""
import json
import os
import unittest

from kindi.inkling2p.gen import Inkling2Backend, render, effort_level
from tests.inkling2p.test_inkling2_turn import TEXT, END, K, run
from tests.inkling2p.test_inkling2_xml_tool_calls import be

GEN = "<|message_model|>"
TEMPLATE = os.environ.get("INK2_TEST_TEMPLATE", "")


def E(x):
    return "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>" % x


def M(role, text):
    return "<|message_%s|><|content_text|>%s<|end_message|>" % (role, text)


TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
TD = ('<|message_system|>tool_declare<|content_xml|>'
      '[{"description":"d","name":"f","parameters":{"type":"object"},"type":"function"}]<|end_message|>')
U = {"role": "user", "content": "hi"}
S1 = {"role": "system", "content": "s1"}
S2 = {"role": "system", "content": "s2"}
CALLS = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"b": 1, "a": {"z": 1, "y": 2}}}}]

# (name, messages, tools, effort, expected prompt without the generation prompt)
CASES = [
    ("no system", [U], None, "none", E("0") + M("user", "hi")),
    ("system", [S1, U], None, "high", M("system", "s1") + E("0.9") + M("user", "hi")),
    ("two systems", [S1, S2, U], None, "low", M("system", "s1") + M("system", "s2") + E("0.2") + M("user", "hi")),
    ("only system", [S1], None, "medium", M("system", "s1") + E("0.7")),
    ("no messages", [], None, "none", E("0")),
    ("tools", [U], TOOLS, "none", TD + E("0") + M("user", "hi")),
    ("tools and system", [S1, U], TOOLS, "xhigh", TD + M("system", "s1") + E("0.99") + M("user", "hi")),
    ("minimal", [U], None, "minimal", E("0.1") + M("user", "hi")),
    ("max", [U], None, "max", E("0.99") + M("user", "hi")),
    ("float 0.5", [U], None, 0.5, E("0.5") + M("user", "hi")),
    ("float 0.0", [U], None, 0.0, E("0") + M("user", "hi")),
    ("int 0", [U], None, 0, E("0") + M("user", "hi")),
    ("numeric string", [U], None, " 0.35 ", E("0.35") + M("user", "hi")),
    ("name with spaces", [U], None, " high ", E("0.9") + M("user", "hi")),
    ("assistant reasoning, text and a call", [U, {"role": "assistant", "reasoning_content": " R ", "content": "A", "tool_calls": CALLS},
                                              {"role": "tool", "tool_call_id": "c1", "content": "res"}, U], None, "low",
     E("0.2") + M("user", "hi")
     + "<|message_model|><|content_thinking|> R <|end_message|>"
     + M("model", "A")
     + '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":{"z":1,"y":2},"b":1}}<|end_message|>'
     + "<|content_model_end_sampling|>"
     + "<|message_tool|>f<|content_text|>res<|end_message|>" + M("user", "hi")),
    ("assistant call without text", [U, {"role": "assistant", "content": "", "tool_calls": CALLS}], None, "none",
     E("0") + M("user", "hi")
     + '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":{"z":1,"y":2},"b":1}}<|end_message|>'
     + "<|content_model_end_sampling|>"),
    ("assistant reasoning only", [U, {"role": "assistant", "reasoning_content": "R", "content": ""}], None, "none",
     E("0") + M("user", "hi") + "<|message_model|><|content_thinking|>R<|end_message|><|content_model_end_sampling|>"),
    ("assistant plain, empty content", [U, {"role": "assistant", "content": ""}], None, "none",
     E("0") + M("user", "hi") + M("model", "") + "<|content_model_end_sampling|>"),
    ("tool result by name", [U, {"role": "tool", "name": "g", "content": "r"}], None, "none",
     E("0") + M("user", "hi") + "<|message_tool|>g<|content_text|>r<|end_message|>"),
    ("tool result, unknown call id", [U, {"role": "tool", "tool_call_id": "zz", "content": "r"}], None, "none",
     E("0") + M("user", "hi") + "<|message_tool|><|content_text|>r<|end_message|>"),
    ("content parts", [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"},
                                                    {"type": "image_url", "image_url": {"url": "x"}}, "c"]}], None, "none",
     E("0") + M("user", "a") + M("user", "b") + "<|message_user|><|content_image|><|unused_200054|><|end_message|>" + M("user", "c")),
    ("unicode in a tool call", [U, {"role": "assistant", "content": "x", "tool_calls": [
        {"function": {"name": "f", "arguments": {"k": "é<&"}}}]}], None, "none",
     E("0") + M("user", "hi") + M("model", "x")
     + '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"k":"é<&"}}<|end_message|>'
     + "<|content_model_end_sampling|>"),
    ("none content", [{"role": "user", "content": None}], None, "none", E("0")),
]


class AgainstTemplate(unittest.TestCase):
    def test_every_case_matches_the_template(self):
        for name, msgs, tools, eff, want in CASES:
            with self.subTest(name):
                self.assertEqual(render(msgs, eff, tools), want + GEN)

    def test_string_arguments_are_parsed_like_the_openai_wire_form(self):
        """the template wants parsed arguments (it says: canonicalize upstream); kindi does it here"""
        calls = [{"function": {"name": "f", "arguments": '{"b": 1, "a": 2}'}}]
        got = render([U, {"role": "assistant", "content": "", "tool_calls": calls}], "none")
        self.assertIn('{"name":"f","args":{"a":2,"b":1}}', got)

    def test_template_errors_are_value_errors(self):
        for msgs in ([{"role": "wizard", "content": "x"}], [{"content": "x"}],
                     [{"role": "assistant", "name": "g", "content": "x", "tool_calls": CALLS}],
                     [{"role": "assistant", "content": "", "tool_calls": [{"function": {"arguments": {}}}]}],
                     [{"role": "assistant", "content": [{"type": "image_url"}]}],
                     [{"role": "user", "content": [{"type": "input_audio"}]}],
                     [{"role": "user", "content": [{"type": "video"}]}]):
            with self.subTest(msgs), self.assertRaises(ValueError):
                render(msgs, "none")

    @unittest.skipUnless(os.path.exists(TEMPLATE) and __import__("importlib").util.find_spec("jinja2"),
                         "needs jinja2 and the model's chat_template.jinja")
    def test_cases_match_the_real_template_rendered_by_jinja(self):
        import jinja2
        from jinja2.ext import Extension  # noqa: F401

        class Gen(Extension):
            tags = {"generation"}

            def parse(self, parser):
                next(parser.stream)
                return jinja2.nodes.CallBlock(self.call_method("_r"), [], [], parser.parse_statements(("name:endgeneration",), drop_needle=True)).set_lineno(1)

            def _r(self, caller):
                return caller()
        env = jinja2.Environment(extensions=[Gen])

        def raise_exception(m):
            raise ValueError(m)
        env.globals["raise_exception"] = raise_exception
        env.policies["json.dumps_function"] = lambda o, **kw: json.dumps(o, ensure_ascii=False, **kw)
        env.filters["tojson"] = lambda o, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            o, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        tpl = env.from_string(open(TEMPLATE).read())
        for name, msgs, tools, eff, _ in CASES:
            if isinstance(eff, str) and eff.strip() not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                continue          # numeric strings are kindi's extension (the template rejects them)
            with self.subTest(name):
                self.assertEqual(render(msgs, eff, tools), tpl.render(messages=msgs, tools=tools, reasoning_effort=eff) + GEN)


class EffortValues(unittest.TestCase):
    def test_levels(self):
        for eff, want in (("none", "0"), ("minimal", "0.1"), ("low", "0.2"), ("medium", "0.7"), ("high", "0.9"),
                          ("xhigh", "0.99"), ("max", "0.99"), (0, "0"), (0.0, "0"), (0.5, "0.5"), (0.99, "0.99"),
                          ("0.25", "0.25"), (" medium ", "0.7"), ("0", "0")):
            with self.subTest(eff):
                self.assertEqual(effort_level(eff), want)

    def test_invalid_values_are_errors(self):
        for eff in ("bogus", "", "1.0", 1, 1.0, -0.1, 0.995, 5, True, False, float("nan"), float("inf"), [], {}):
            with self.subTest(eff), self.assertRaises(ValueError):
                effort_level(eff)

    def test_render_rejects_what_the_template_rejects(self):
        for eff in ("bogus", 1.5, -1):
            with self.subTest(eff), self.assertRaises(ValueError):
                render([U], eff)

    def test_none_means_kindi_s_default_none_level(self):
        self.assertEqual(render([U], None), E("0") + M("user", "hi") + GEN)


class EffortSources(unittest.TestCase):
    eff = staticmethod(lambda req, cfg=None: Inkling2Backend._effort(req, cfg or {}))
    src = staticmethod(lambda req, cfg=None: Inkling2Backend._effort_source(req, cfg or {}))

    def test_order_of_sources(self):
        both = {"reasoning_effort": "low", "reasoning": {"effort": "high"},
                "chat_template_kwargs": {"reasoning_effort": "medium"}}
        self.assertEqual(self.eff(both, {"reasoning_effort": "max"}), "low")
        self.assertEqual(self.eff(dict(both, reasoning_effort=None), {"reasoning_effort": "max"}), "high")
        self.assertEqual(self.eff(dict(both, reasoning_effort=None, reasoning=None), {"reasoning_effort": "max"}), "medium")
        self.assertEqual(self.eff({}, {"reasoning_effort": "max"}), "max")
        self.assertEqual(self.src(both), "request.reasoning_effort")
        self.assertEqual(self.src({"reasoning": {"effort": "low"}}), "request.reasoning.effort")
        self.assertEqual(self.src({"chat_template_kwargs": {"reasoning_effort": "low"}}), "chat_template_kwargs.reasoning_effort")
        self.assertEqual(self.src({}, {"reasoning_effort": "low"}), "config.reasoning_effort")

    def test_numeric_zero_is_a_value_not_an_absence(self):
        self.assertEqual(self.eff({"reasoning_effort": 0, "enable_thinking": True}), 0)
        self.assertEqual(self.eff({"reasoning_effort": 0.0}, {"reasoning_effort": "high"}), 0.0)

    def test_enable_thinking_default_is_unchanged(self):
        self.assertEqual(self.eff({}), "none")
        self.assertEqual(self.eff({"enable_thinking": True}), "0.9")
        self.assertEqual(self.eff({"chat_template_kwargs": {"enable_thinking": True}}), "0.9")
        self.assertEqual(self.eff({"enable_thinking": False}, {"reasoning_effort": ""}), "none")
        self.assertEqual(self.src({}), "default")
        self.assertEqual(self.src({"enable_thinking": True}), "enable_thinking")

    def test_invalid_effort_is_an_error_not_a_substitution(self):
        for req in ({"reasoning_effort": "bogus"}, {"reasoning": {"effort": 2}},
                    {"chat_template_kwargs": {"reasoning_effort": "x"}}):
            with self.subTest(req), self.assertRaises(ValueError):
                self.eff(req)

    def test_request_with_bad_effort_fails_before_generation_and_good_ones_are_reported(self):
        b = be([TEXT, 20, END])
        with self.assertRaises(ValueError) as cm:
            list(b.generate(K, {"messages": [U], "reasoning_effort": "bogus", "_kindi_check": True}))
        self.assertIn("bogus", str(cm.exception))
        done = run(be([TEXT, 20, END]), reasoning_effort="low")[-1][1]
        self.assertEqual((done["effort"], done["effort_level"], done["effort_source"]), ("low", "0.2", "request.reasoning_effort"))
        done = run(be([TEXT, 20, END]), reasoning={"effort": 0.5})[-1][1]
        self.assertEqual((done["effort"], done["effort_level"]), ("0.5", "0.5"))
        done = run(be([TEXT, 20, END]))[-1][1]
        self.assertEqual((done["effort"], done["effort_level"], done["effort_source"]), ("none", "0", "default"))

    def test_the_prompt_of_a_request_is_the_template_rendering_at_its_effort(self):
        b = be([TEXT, 20, END])
        req = {"messages": [S1, U], "reasoning_effort": "high", "tools": TOOLS, "_kindi_check": True}
        g = b.generate(K, req)
        try:
            while True:
                next(g)
        except StopIteration as e:
            ids = list(e.value)
        self.assertEqual(ids, b.tok.encode(TD + M("system", "s1") + E("0.9") + M("user", "hi") + GEN))


if __name__ == "__main__":
    unittest.main()
