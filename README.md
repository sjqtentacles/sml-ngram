# sml-ngram

[![CI](https://github.com/sjqtentacles/sml-ngram/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-ngram/actions/workflows/ci.yml)

An **n-gram language model** with smoothing in pure Standard ML — train on a
list of token sequences ("sentences"), then estimate the conditional
probability `P(w | context)`, score sentences by log-probability, and report
corpus **perplexity** on held-out text. Two smoothing schemes are built in:
**add-k** (Laplace at `k = 1`) and an **interpolated backoff** down to an
add-one unigram base, so every n-gram — seen or not — gets a strictly positive
probability and, for any fixed context, the probabilities form a proper
distribution. No FFI, no external dependencies, and **deterministic**,
byte-identically under both [MLton](http://mlton.org/) and
[Poly/ML](https://www.polyml.org/).

This is a *token-sequence language model* — distinct from a Markov-chain
transition matrix. The object of interest is the distribution `P(w | context)`
and the perplexity it induces, with explicit smoothing of unseen events.

## Status

- 76 assertions, green on MLton and Poly/ML.
- Basis library only; no vendored dependencies, builds standalone.
- Pure and deterministic across compilers: no FFI, no wall-clock, no ambient
  randomness, no threads. The same corpus and config always produce the same
  model, and every probability is the same pure arithmetic across runs and
  compilers.

## Install

With [`smlpkg`](https://github.com/diku-dk/smlpkg):

```
smlpkg add github.com/sjqtentacles/sml-ngram
smlpkg sync
```

Include the MLB from your own:

```
local
  $(SML_LIB)/basis/basis.mlb
  lib/github.com/sjqtentacles/sml-ngram/... (via smlpkg)
in
  ...
end
```

This brings `structure Ngram` into scope.

## Quick start

```sml
val tok = String.tokens (fn c => c = #" ")

val corpus =
  List.map tok
    [ "the cat sat on the mat"
    , "the dog sat on the log"
    , "the cat and the dog played" ]

(* train an add-one (Laplace) bigram model *)
val m = Ngram.train Ngram.laplace corpus
(* or positionally: Ngram.trainN 2 corpus *)

(* conditional probability of the LAST token given the preceding context *)
val p1 = Ngram.prob m ["cat", "sat"]      (* P(sat | cat), smoothed, in (0,1] *)
val p2 = Ngram.prob m ["mat", "cat"]      (* unseen bigram -> still > 0        *)

(* log-probabilities and identities *)
val lp = Ngram.logprob m ["cat", "sat"]   (* = Math.ln (Ngram.prob m ["cat","sat"]) *)
val sl = Ngram.sentenceLogProb m (tok "the cat sat")

(* perplexity over a held-out set (lower = better fit) *)
val pp = Ngram.perplexity m (List.map tok ["the cat sat on the mat"])

(* backoff smoothing instead of add-k *)
val b  = Ngram.train { order = 2, smoothing = Ngram.Backoff 0.4 } corpus
```

## API (`signature NGRAM`)

```sml
type model

datatype smoothing =
    AddK of real      (* additive pseudo-count k > 0 (k = 1.0 is Laplace) *)
  | Backoff of real   (* interpolation weight d in (0, 1)                  *)

type config = { order : int, smoothing : smoothing }

val laplace : config                              (* bigram, add-one        *)
val train   : config -> string list list -> model
val trainN  : int -> string list list -> model    (* positional n, add-one  *)
val order   : model -> int
val vocab   : model -> string list                (* real tokens + eos      *)
val eos     : string                              (* end-of-sentence marker *)
val prob            : model -> string list -> real
val logprob         : model -> string list -> real
val sentenceLogProb : model -> string list -> real
val perplexity      : model -> string list list -> real
```

### Smoothing

Smoothing is chosen by the `smoothing` field of the `config` passed to `train`:

- **`AddK k`** — additive (Laplace) smoothing with pseudo-count `k > 0`:

  ```
  P(w | ctx) = (count(ctx, w) + k) / (count(ctx) + k * |V|)
  ```

  where `|V|` is the size of the prediction space: the reported vocabulary
  (real tokens plus `eos`) plus one reserved out-of-vocabulary class. `AddK 1.0`
  is Laplace / add-one and equals the `laplace` config.

- **`Backoff d`** — interpolated backoff: weight `d ∈ (0,1)` goes to the highest
  available order, `(1 - d)` is recursively handed to the next-lower order, down
  to an add-one–smoothed unigram base. An unseen context contributes nothing and
  passes all its weight down. Because the unigram base is add-one smoothed,
  every n-gram gets a strictly positive probability and each fixed-context
  distribution sums to 1.

### Conventions

- **Sentence boundaries.** Training pads each sentence with `(n-1)` start
  markers and one end marker. A bigram on `["the","cat"]` sees
  `(<s>, the)`, `(the, cat)`, `(cat, </s>)`. The start marker is internal
  and cannot collide with any token, whatever characters it contains; a token
  equal to the string `eos` is read as the end marker. `vocab` reports real
  tokens plus `eos` (a genuine prediction target), never the start marker.
- **Out-of-vocabulary.** Any token never seen in training is folded into a
  single OOV class, so two distinct unseen targets get identical probability.
  For a fixed context, `(Σ over vocab of P(w|ctx)) + P(<unknown>|ctx) = 1`.
- **`prob`'s argument** is an n-gram whose *last* token is the target and whose
  earlier tokens are the context. A short list is left-padded with the start
  marker; a long list uses only its final `order` tokens. The empty list raises
  `Empty`.
- **`perplexity`** is `exp(- ΣlogP / N)` where `N` counts each real token plus
  one `eos` per sentence; it raises `Domain` on a corpus with no predicted
  tokens.

## Build & test

```
make test        # MLton
make test-poly   # Poly/ML
make all-tests   # both
make example     # build + run examples/demo.sml
make clean
```

Both compilers run the same strict-TDD suite (65 assertions). Every real-valued
check uses an explicit epsilon or a strict `<` on the reals themselves — never
stringified-real equality, since `Real.toString` differs across compilers. The
suite covers: training/config validation, vocabulary invariants, the core
"conditional distribution sums to 1" property (add-k and backoff, across
orders), nonzero probability for unseen n-grams under both smoothers, the
`logprob = ln prob` identity, `sentenceLogProb` as a sum of per-step
log-probabilities, and the modelling property that perplexity on training-like
text is lower than on foreign text.

## Example

`make example` trains on a six-sentence corpus and prints deterministic
probabilities, sentence log-probabilities, and familiar-vs-foreign perplexity
(byte-identical under MLton and Poly/ML):

```
=== sml-ngram demo ===========================================

Training corpus (6 sentences)
  the cat sat on the mat
  the cat sat on the hat
  the dog sat on the log
  the dog ran in the park
  a cat and a dog
  the cat and the dog played

Order: 2   |vocab| (incl </s>): 15

Add-one (Laplace) conditional probabilities P(w | context)
  P(sat | cat)    = 0.1500
  P(dog | the)    = 0.1538
  P(cat | mat)    = 0.0588   (unseen -> smoothed, still > 0)
  P(</s> | played)= 0.1176

Backoff (d = 0.4) conditional probabilities
  P(sat | cat)    = 0.2421
  P(cat | mat)    = 0.0526   (backs off to lower order)

Sentence log-probabilities (add-one bigram)
  logP(the cat sat) = ~8.0126
  logP(the dog ran) = ~8.3069

Perplexity (lower = better fit)
  familiar text : 6.3051
  foreign  text : 16.8722
  => the model perplexes less on text resembling its training data

==============================================================
```

### Poly/ML note

CI builds Poly/ML 5.9.1 from source rather than using the Ubuntu package
(Poly/ML 5.7.1), whose X86 code generator can crash on some inputs. See
`.github/workflows/ci.yml`.

## License

MIT — see [LICENSE](LICENSE).
