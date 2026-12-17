import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import koboldcpp

TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"},
    "content": {"type": "string"},
    "mode": {"type": "integer"},
    "ratio": {"type": "number"},
    "append": {"type": "boolean"},
    "lines": {"type": "array"},
    "meta": {"type": "object"},
    "retries": {"type": ["integer", "null"]},
}}}}]

MINIMAX = '<minimax:tool_call><invoke name="write_file">{params}</invoke></minimax:tool_call>'
MUSE = '<atem:function_calls><atem:invoke name="write_file">{params}</atem:invoke></atem:function_calls>'


def minimax_params(values):
    return "".join(f'<parameter name="{k}">{v}</parameter>' for k, v in values.items())


def muse_params(values):
    return "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in values.items())


class TextArgumentTests(unittest.TestCase):
    def setUp(self):
        self.saved_template = koboldcpp.cached_chat_template
        koboldcpp.cached_chat_template = "<|eom|>"

    def tearDown(self):
        koboldcpp.cached_chat_template = self.saved_template

    def arguments(self, template, params, values):
        calls = koboldcpp.repack_toolcall_tags(template.format(params=params(values)), TOOLS)
        self.assertEqual(len(calls), 1)
        return calls[0]["arguments"]

    # A write_file call whose string content is itself JSON / a number / a boolean:
    # the content must reach the tool exactly as the model wrote it.
    def test_string_parameters_keep_their_text(self):
        contents = ['{"a": 1}', '[1, 2]', 'true', '1.10', '1e3', 'null', '007']
        for template, params in ((MINIMAX, minimax_params), (MUSE, muse_params)):
            for content in contents:
                with self.subTest(template=template[:12], content=content):
                    args = self.arguments(template, params, {"path": "a.json", "content": content})
                    self.assertEqual(args["content"], content)

    def test_typed_parameters_are_converted_from_text(self):
        values = {"mode": "420", "ratio": "0.5", "append": "true", "lines": "[1, 2]",
                  "meta": '{"k": "v"}', "retries": "3"}
        expected = {"mode": 420, "ratio": 0.5, "append": True, "lines": [1, 2],
                    "meta": {"k": "v"}, "retries": 3}
        for template, params in ((MINIMAX, minimax_params), (MUSE, muse_params)):
            with self.subTest(template=template[:12]):
                self.assertEqual(self.arguments(template, params, values), expected)

    def test_muse_boolean_with_surrounding_whitespace(self):
        args = self.arguments(MUSE, muse_params, {"append": "\ntrue\n"})
        self.assertIs(args["append"], True)


if __name__ == "__main__":
    unittest.main()
