Token ids for `scripts/likelihood_check.sh`, for the tokenizer that Qwen3.6-35B and Qwen4-35B share.

| File | Tokens | Text |
|---|---|---|
| `prose.ids` | 2,048 | *Five Children and It*, Project Gutenberg 778, from character 60,000 |
| `code.ids` | 2,048 | `QwenMetalModel.swift` at `878c53e`, from byte 60,000 |
| `docs.ids` | 2,048 | `docs/CACHE_AB.md` and `docs/CACHE_SUITE.md` at `878c53e` |
| `nonenglish.ids` | 2,048 | Wikipedia, 1,024 tokens each: German "Wattenmeer (Nordsee)" (revision 272376955) and Chinese "京杭大运河" (revision 96023571) |
| `long.ids` | 4,096 | Wikipedia, English "Lighthouse of Alexandria" (revision 1393532555) |

Wikipedia text is CC BY-SA 4.0.
