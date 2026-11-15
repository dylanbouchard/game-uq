# watermarking

Four text watermarks for language models that we run ourselves with Hugging Face Transformers:
KGW, Gumbel, SynthID and DiPmark. The code adds a watermark while a model writes, and it tests
a finished text for that watermark.

## Contents

1. [How watermarking works](#how-watermarking-works)
   - [How a model writes](#how-a-model-writes)
   - [What a watermark is](#what-a-watermark-is)
   - [Green list (KGW)](#green-list-kgw)
   - [Lottery (Gumbel)](#lottery-gumbel)
   - [Coin flips (SynthID)](#coin-flips-synthid)
   - [Secret order (DiPmark)](#secret-order-dipmark)
   - [Side by side](#side-by-side)
2. [Why these four](#why-these-four)
3. [How the code runs](#how-the-code-runs)
4. [Use](#use)
5. [Good to know](#good-to-know)
6. [Words used in the papers](#words-used-in-the-papers)

## How watermarking works

This part starts from zero. It uses one example throughout: the unfinished sentence
"For dinner I will have ___".

### How a model writes

![Picture 1: how a model writes](pictures/1-how-a-model-writes.svg)

A language model writes one *token* at a time. A token is a short piece of text: a word or a
piece of a word. In this example pizza, pasta, rice and soup are one token each. For every
token the model does two things:

1. It gives every possible next token a probability: the chance that this token comes next.
   Here: pizza 50%, pasta 25%, rice 15%, soup 10%.
2. It picks one token at random by these probabilities, like a raffle in which pizza holds 50
   of the 100 tickets.

These numbers are the *token probabilities*. Papers write a token probability as *p*:
"p(pizza) = 0.5" means that the token pizza has a probability of 50%. A real model knows many
thousands of tokens and gives each one a probability; the example keeps four.

### What a watermark is

![Picture 2: what a watermark is](pictures/2-what-a-watermark-is.svg)

A watermark is a hidden pattern in the token choices. It lets the owner of a model check later
whether a text came from that model. It has three parts:

- **A secret key:** a number only the owner knows.
- **A scrambler:** a fixed recipe that takes the key and the last few tokens and returns one
  number between 0 and 1 for every candidate token, for example pizza 0.60, pasta 0.90,
  rice 0.70 and soup 0.95. The numbers look random, but the same key and the same previous
  tokens always give the same numbers.
- **A writer and a checker:** the writer (the model) lets these secret numbers tilt its token
  choice. The checker has the key, works out the same numbers for a finished text and tests
  whether the chosen tokens fit them better than luck allows.

To someone without the key the text looks ordinary. The four watermarks differ only in how the
writer uses the secret numbers.

### Green list (KGW)

![Picture 3: the green list](pictures/3-green-list-kgw.svg)

- **Writer:** at every position the secret numbers mark about a quarter of all tokens as
  "green". Each green token's probability is multiplied by about 7.4, and then all
  probabilities are scaled back so that they add up to 100%.
- **Example:** pasta and soup are green. Pasta rises from 25% to 57.1% and soup from 10% to
  22.8%. Pizza falls from 50% to 15.5% and rice from 15% to 4.6%.
- **Checker:** counts green tokens. Normal text has about 25 green tokens in 100. Watermarked
  text has clearly more, for example 45.

### Lottery (Gumbel)

![Picture 4: the lottery](pictures/4-lottery-gumbel.svg)

- **Writer:** there is no random pick. Each token gets a score, and the token with the highest
  score is written.
- **Score:** take the token's secret number and multiply it by itself as many times as
  "1 ÷ probability" says. Pizza has a probability of 50% and 1 ÷ 0.5 = 2, so its score is
  0.60 × 0.60 = 0.36. Pasta has 25%, so four times: 0.90 × 0.90 × 0.90 × 0.90 = 0.66. Rice
  gets 0.09 and soup 0.60, so pasta wins.
- **Why this is fair:** a number below 1 shrinks each time it is multiplied by itself. The
  secret number of an unlikely token is multiplied many times, so that token wins only when
  its number is very close to 1. Over all possible keys, each token wins exactly as often as
  its probability says.
- **Checker:** looks at the secret numbers of the written tokens. In normal text they are
  spread evenly between 0 and 1. In watermarked text they pile up near 1.
- **Note:** the same key and the same previous tokens always give the same winner.

### Coin flips (SynthID)

![Picture 5: coin flips](pictures/5-coin-flips-synthid.svg)

- **Writer:** the scrambler gives each token a secret coin, heads or tails. Heads tokens gain
  probability and tails tokens lose some.
- **Example, one round:** pasta and rice have heads, and together they hold 40%. The
  probability of every heads token is multiplied by 1.6 (2 − 0.40) and that of every tails
  token by 0.6 (1 − 0.40). Pizza goes from 50% to 30%, pasta from 25% to 40%, rice from 15% to
  24% and soup from 10% to 6%.
- **Repeat:** this is done 30 times, each time with fresh secret coins.
- **Checker:** counts heads among the coins of the written tokens. Normal text gives about
  half heads. Watermarked text gives clearly more.

### Secret order (DiPmark)

![Picture 6: the secret order](pictures/6-secret-order-dipmark.svg)

- **Writer:** the scrambler puts all tokens in a secret order, and their probabilities are
  laid end to end on a line from 0 to 100: soup 0–10, pizza 10–60, rice 60–75, pasta 75–100.
  The first 40 of the line is thrown away, the stretch from 40 to 60 is kept, and the stretch
  from 60 to 100 counts double.
- **Example:** soup lies in the thrown-away part and gets 0%. Pizza keeps only its piece from
  40 to 60, so 20%. Rice and pasta lie in the doubled part and get 30% and 50%.
- **Checker:** counts how many written tokens come from the second half of the secret order.
  Normal text gives about half. Watermarked text gives more.

### Side by side

| Watermark | What the writer does | What the checker counts | Token probabilities unchanged on average over many keys? |
|---|---|---|---|
| Green list (KGW) | Boosts green tokens. | Green tokens (normal: 25 in 100). | No. The dinner probabilities become 44.6%, 26.0%, 17.2% and 12.2%. |
| Lottery (Gumbel) | Writes the token with the highest score. | Secret numbers near 1. | Yes |
| Coin flips (SynthID) | Nudges heads tokens up, over 30 rounds. | Heads (normal: half). | Yes |
| Secret order (DiPmark) | Drops the start of the order and doubles the end. | Tokens from the second half (normal: half). | Yes |

With one key, every watermark changes the token probabilities. The last column asks whether
these changes cancel out when the key is a different one every time.

## Why these four

Uncertainty scores read two things: the token probabilities, and how much repeated answers to
the same prompt differ. A watermark can disturb both. The four were picked because they differ
in exactly these two respects: each stands for one main design, and together they span the
range from mild to extreme.

| Watermark | Why it is in the set |
|---|---|
| KGW (Kirchenbauer et al. 2023) | The baseline that most watermark papers compare against, and the only one of the four that changes the token probabilities even on average over keys. |
| Gumbel (Aaronson 2022) | The extreme case: one key and one prompt always give the same answer, so repeated answers do not differ at all. |
| SynthID (Dathathri et al. 2024) | The one in real use: Google runs it in Gemini, and Anthropic describes Claude's text watermark as a version of it. It also ships with Hugging Face Transformers. |
| DiPmark (Wu et al. 2024) | The mildest of the three that keep the token probabilities on average, to see whether even a gentle watermark matters. With `alpha=0.5` it is the γ-reweight of Hu et al. (2024). |

**Note on Claude.** Anthropic does not publish the key or the settings of Claude's watermark,
so our `SynthID` class is the same kind of method, not a copy of Claude's. Ours looks at the
last 4 tokens and does 30 rounds of coin flips. Source, read in November 2026:
[How Claude's text watermarking works](https://www.anthropic.com/news/claude-text-watermark).

What the set covers:

- **Changed token probabilities.** KGW shifts them even on average over keys. The other three
  keep them on average over keys ("unbiased") and change them only for a given key.
- **Less variety under one key.** The three unbiased ones form a ladder: for a given key,
  DiPmark removes a small part of the randomness of the next-token choice, SynthID most of it
  and Gumbel all of it. KGW can lower or raise it.
- **One simple pattern.** In all four, the key and the last few tokens decide how the token
  probabilities change. So each is a few lines on the same hash, runs through the same
  generation path and has a simple test.

Left out to keep the code short: variants of these designs (Unigram, SWEET, GumbelSoft) and
watermarks that need an extra model or a slow test (SIR, SemStamp, EXP-edit). A new watermark
of the same pattern is one class with `reweight` and `test` in `schemes.py`.

## How the code runs

**Where it runs.** On a computer we control, with the model loaded by Hugging Face
Transformers. The watermark has to step in every time the model picks a token, so the model
must run in the same place as this code.

- The first run downloads the model files from the Hugging Face Hub. After that they are read
  from disk. Some models, such as Meta's Llama, need an access approval on the Hub first.
- A small model such as Qwen3-0.6B runs on a laptop. Larger models need a graphics card (GPU);
  a free Kaggle or Colab notebook has one.
- So far the code has been run on a Mac with Qwen3-0.6B.

**Writing an answer** (`generate`). The model writes one token at a time. For every token:

1. The model reads the text so far and gives every token it knows a probability.
2. The temperature is applied, and only the `top_k` most likely tokens stay as candidates
   (50 by default).
3. The key and the last few tokens are scrambled into secret numbers for these candidates
   (`hashing.py`).
4. The watermark changes the candidates' probabilities with these numbers (`reweight` in
   `schemes.py`).
5. One candidate is drawn at random by the new probabilities and added to the text.

This repeats until the answer is complete. With `scheme=None`, steps 3 and 4 are skipped,
which gives the same model without a watermark.

**Checking a text** (`detect`). This needs the key and the text, but not the model:

1. For every token of the answer, the secret numbers are worked out again from the key and the
   tokens before it.
2. The watermark adds up its evidence, for example the number of green tokens for KGW.
3. The result is compared with what a text without the watermark would give. This gives a
   z-score and a p-value, see [Words used in the papers](#words-used-in-the-papers).

**Files.**

| File | What is in it |
|---|---|
| `hashing.py` | The scrambler: the keyed hash that all secret numbers come from. |
| `schemes.py` | The four watermarks. Each one changes the token probabilities (`reweight`) and tests a text for the watermark (`detect`). |
| `processor.py` | `WatermarkProcessor` and `generate`, which plug a watermark into the model's own `generate`. |
| `pictures/` | The pictures on this page. |

## Use

Run from the repository root with `PYTHONPATH=src`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from watermarking import KGW, generate

name = "Qwen/Qwen3-0.6B"  # any causal language model
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

inputs = tok("The history of the bicycle began", return_tensors="pt")
prompt_len = inputs["input_ids"].shape[1]

scheme = KGW()  # or Gumbel(), SynthID(), DiPmark(); None means no watermark
out = generate(model, inputs, scheme, key=42, temperature=1.0, top_k=50, max_new_tokens=150)

print(tok.decode(out[0, prompt_len:], skip_special_tokens=True))
print(scheme.detect(42, out[0], prompt_len))  # {"z": ..., "p": ..., "n": ...}
```

A large `z` and a small `p` mean that the text carries the watermark of that key. Without a
watermark, or with the wrong key, `z` is around 0. Here `p` is the p-value of the test, not a
token probability; see [Words used in the papers](#words-used-in-the-papers).

## Good to know

- **Inputs.** `inputs` is the dict a tokenizer returns (`input_ids` and `attention_mask`). For
  a chat model, get it from `tok.apply_chat_template(messages, add_generation_prompt=True,
  return_tensors="pt", return_dict=True)`.
- **Order of sampling.** Temperature, then top-k, then the watermark, then the random draw.
  `generate` switches off the model's own sampling defaults (temperature, top-k, top-p,
  repetition penalty), so only the settings you pass apply. `scheme=None` is the unwatermarked
  baseline through exactly the same path.
- **Keys.** `key` is one integer for the whole batch, or a tensor with one key per row, for
  example `key=torch.arange(8)` with `num_return_sequences=8`. With one shared key, Gumbel
  returns the same answer to the same prompt every time; the other three still vary.
- **Repeated contexts.** SynthID and DiPmark leave a step unwatermarked when its last 4 tokens
  were already the context of an earlier step of the same answer, as both papers do. Detection
  skips those steps too.
- **Detection.** Pass the whole row (prompt and answer) plus `prompt_len`, so the first answer
  tokens have their context. In a batch, first cut off the padding after the end of an answer:

  ```python
  answer = row[prompt_len:]
  answer = answer[answer != tok.pad_token_id]
  scheme.detect(key, torch.cat([row[:prompt_len], answer]), prompt_len)
  ```
- **Token probabilities.** `generate(..., output_scores=True, return_dict_in_generate=True)`
  returns the watermarked log-probabilities of every step in `.scores`.
- **Tests.** `python -m pytest tests` from the repository root.

## Words used in the papers

- **Token:** the piece of text a model writes in one step: a word or a piece of a word.
- **Token probability, or p:** the chance that a token comes next, as the model computes it.
  The probabilities of all tokens add up to 100%. It is a different thing from the p-value
  below.
- **Temperature and top-k:** two common settings for the random pick. A temperature above 1
  makes the token probabilities more even, and one below 1 makes them less even. Top-k keeps
  only the k most likely tokens.
- **Key:** the secret number.
- **Hash or PRF:** the scrambler.
- **Seed:** what the scrambler makes from the key and the last few tokens, before it turns it
  into one number per candidate.
- **Context width:** how many previous tokens go into the scrambler: 1 for KGW and 4 for the
  other three.
- **γ (gamma) and δ (delta):** KGW's two settings. `gamma=0.25` is the share of all tokens
  that is green. `delta=2.0` is the size of the boost; it multiplies a green token's
  probability by about 7.4.
- **Unbiased or distortion-free:** averaged over many keys, the token probabilities stay as
  the model had them.
- **z-score:** how far the checker's count is above what text without the watermark gives,
  measured in typical luck swings. 45 green tokens in 100 instead of 25 is a z-score of 4.6.
  Luck alone gets above 4 about once in 30,000 texts.
- **p-value:** the chance that a text without the watermark scores this high by luck.
