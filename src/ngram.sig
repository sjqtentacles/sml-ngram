(* ngram.sig

   A pure n-gram language model with smoothing. A model is trained on a list of
   token sequences ("sentences"). It estimates the conditional probability of a
   token given the preceding (n-1) tokens of context, can score whole sentences
   by log-probability, and reports perplexity over a held-out corpus.

   This is a token-sequence language model -- distinct from a Markov-chain
   transition matrix: the object of interest is the probability distribution
   P(w | context) and the corpus-level perplexity it induces, with explicit
   smoothing so that unseen n-grams still receive nonzero probability.

   Everything is built on Basis-library `int`/`real`/`string` values threaded
   through pure helpers, so the structure is deterministic and behaves
   identically under MLton and Poly/ML. There is no FFI, no wall-clock, no
   ambient randomness, and no threads: the same training corpus and config
   always produce the same model, and every probability is computed by the same
   pure arithmetic across runs, machines, and compilers.

   Sentence boundaries
   -------------------
   Training pads each sentence with (n-1) start markers and one end marker, so a
   bigram model trained on ["the","cat"] sees the n-grams
     (<s>, the), (the, cat), (cat, </s>).
   The start marker is internal and cannot collide with a real token, whatever
   characters the token contains. The end marker is the string `eos`; a token
   equal to `eos` inside a sentence is read as that marker. `vocab` reports only real tokens plus the end-of-sentence marker
   `eos` (which is a genuine prediction target), never the start marker.

   Smoothing
   ---------
   Smoothing is selected by the `smoothing` field of the `config` passed to
   `train`:

     - `AddK k`     additive (Laplace) smoothing with pseudo-count `k > 0`.
                    `AddK 1.0` is Laplace / add-one. Probabilities are
                      P(w|ctx) = (count(ctx,w) + k) / (count(ctx) + k*|V|)
                    where |V| is the size of the prediction space (the reported
                    vocabulary -- real tokens plus eos -- plus one reserved
                    out-of-vocabulary class).

     - `Backoff d`  interpolated backoff: a mixing weight `d` in (0,1) is the
                    share given to the highest available order and `(1 - d)` is
                    recursively handed to the (n-1)-gram, then the (n-2)-gram,
                    ..., down to an add-one--smoothed unigram base. When a
                    context is entirely unseen its order contributes nothing and
                    all of its weight passes down. Because the unigram base is
                    add-one smoothed, every n-gram -- seen or not -- gets a
                    strictly positive probability, and for a fixed context the
                    probabilities form a proper distribution that sums to 1 over
                    the prediction space. *)

signature NGRAM =
sig
  (* A trained language model. Abstract: build it with `train`. *)
  type model

  (* Smoothing strategy; see the structure-level comment. *)
  datatype smoothing =
      AddK of real      (* additive pseudo-count k > 0 (k = 1.0 is Laplace) *)
    | Backoff of real   (* interpolation weight d in (0, 1) *)

  (* Training configuration. `order` is the n in "n-gram" (n >= 1). *)
  type config = { order : int, smoothing : smoothing }

  (* A sensible default: bigram model with add-one (Laplace) smoothing. *)
  val laplace : config

  (* `train cfg corpus` estimates a model from `corpus`, a list of sentences
     where each sentence is a list of tokens (in order). The order `n` may also
     be passed positionally via `trainN` below. Raises `Domain` if the order is
     < 1 or the smoothing parameter is out of range, nan or infinite. *)
  val train : config -> string list list -> model

  (* `trainN n corpus` is `train` with the convenient positional `n`, using the
     default add-one smoothing. This matches the curried `int -> sentences`
     shape: `trainN 2 corpus`. *)
  val trainN : int -> string list list -> model

  (* The model's order (the n in n-gram). *)
  val order : model -> int

  (* The vocabulary: the sorted, de-duplicated list of real tokens seen in
     training plus the end-of-sentence marker `eos`. Together with a single
     reserved out-of-vocabulary ("unknown") class, these are the prediction
     targets that a conditional distribution sums over: for any fixed context,
       (sum over `vocab` of P(w|ctx)) + P(<unknown>|ctx) = 1.
     Any token never seen in training is mapped to that one OOV class, so two
     distinct unseen targets receive identical probability. *)
  val vocab : model -> string list

  (* The end-of-sentence marker, a member of `vocab` and a valid final token of
     any n-gram passed to `prob`. *)
  val eos : string

  (* `prob m ngram` is the smoothed conditional probability of the *last* token
     of `ngram` given the preceding tokens as context. `ngram` should have
     length `order m`; a shorter list is left-padded with the start marker, and
     a longer list uses only its final `order m` tokens as context+target. The
     result is always in (0, 1]: unseen n-grams still get nonzero probability.
     Tokens never seen in training are treated as a single out-of-vocabulary
     class. Raises `Empty` on the empty list. *)
  val prob : model -> string list -> real

  (* `logprob m ngram` is `Math.ln (prob m ngram)`; always finite and <= 0. *)
  val logprob : model -> string list -> real

  (* `sentenceLogProb m sentence` is the total log-probability of `sentence`
     under the model: the sum of `logprob` over the padded n-grams of the
     sentence, including the transition into the end-of-sentence marker. The
     empty sentence scores `logprob` of just (context -> eos). *)
  val sentenceLogProb : model -> string list -> real

  (* `perplexity m corpus` is the corpus perplexity
       exp( - (sum of sentenceLogProb) / N )
     where N is the total number of predicted tokens (each real token plus one
     end-of-sentence marker per sentence). Lower is better; a model perplexes
     less on data that resembles its training corpus. Raises `Domain` if the
     corpus contains no predicted tokens at all. *)
  val perplexity : model -> string list list -> real
end
