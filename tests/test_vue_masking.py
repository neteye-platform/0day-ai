"""Vue SFC masking keeps only the <script> bodies for tree-sitter."""

import pytest

from utils.general import masked_source_for_parsing


@pytest.mark.parametrize("close", ["</script>", "</SCRIPT >", "</script\t\n bar>"])
def test_script_body_kept_for_any_end_tag_form(close):
    src = f"<template><p/></template>\n<script>\nconst a = 1;\n{close}\n"
    masked = masked_source_for_parsing(src, "c.vue")
    assert "const a = 1;" in masked
    assert "template" not in masked
    assert len(masked) == len(src)


def test_script_prefixed_name_does_not_end_the_block():
    src = "<script>\nconst m = '</script-not-a-tag>';\nimport x from 'y';\n</script>\n"
    masked = masked_source_for_parsing(src, "c.vue")
    assert "import x from 'y';" in masked
