(* test_train.sml -- training, configuration, vocabulary, and the model's
   structural invariants.

   Training corpus (see Support): six short sentences over a small shared
   vocabulary, repetitive enough that counts are easy to reason about. *)

structure TrainTests =
struct
  open Support
  structure N = Ngram

  fun run () =
    let
      val () = Harness.section "order is preserved from the config"
      val () = Harness.checkInt "laplace default is a bigram"
                 (2, N.order bigram)
      val () = Harness.checkInt "trainN 3 -> trigram"
                 (3, N.order (N.trainN 3 corpus))
      val () = Harness.checkInt "trainN 1 -> unigram"
                 (1, N.order (N.trainN 1 corpus))

      val () = Harness.section "vocabulary is sorted, de-duplicated, real tokens + eos"
      val v = N.vocab bigram
      (* The corpus words plus the end-of-sentence marker, sorted. The start
         marker must NOT appear -- it is never a prediction target. *)
      val expected =
        let
          val words =
            ["a","and","cat","dog","hat","in","log","mat","on","park","played","ran","sat","the"]
        in
          (* eos sorts where String.compare puts it; build by inserting. *)
          words
        end
      (* eos is in the vocabulary ... *)
      val () = Harness.checkBool "eos is in vocab"
                 (true, List.exists (fn w => w = N.eos) v)
      (* ... and every real corpus word is too. *)
      val () = Harness.checkBool "all corpus words in vocab"
                 (true, List.all (fn w => List.exists (fn x => x = w) v) expected)
      (* The start marker (whatever it is) is not a real token, so the only
         vocab member not in `expected` should be eos: |v| = |expected| + 1. *)
      val () = Harness.checkInt "vocab size = distinct words + eos"
                 (List.length expected + 1, List.length v)
      (* Vocab is strictly ascending (sorted, de-duplicated). *)
      fun ascending [] = true
        | ascending [_] = true
        | ascending (x :: y :: rest) =
            String.compare (x, y) = LESS andalso ascending (y :: rest)
      val () = Harness.checkBool "vocab strictly ascending" (true, ascending v)

      val () = Harness.section "vocabulary is stable across smoothing choice"
      val v2 = N.vocab (N.train { order = 2, smoothing = N.Backoff 0.4 } corpus)
      val () = Harness.checkStringList "vocab independent of smoothing" (v, v2)

      val () = Harness.section "invalid configs are rejected"
      val () = Harness.checkRaises "order 0 raises"
                 (fn () => N.train { order = 0, smoothing = N.AddK 1.0 } corpus)
      val () = Harness.checkRaises "negative order raises"
                 (fn () => N.trainN ~1 corpus)
      val () = Harness.checkRaises "AddK 0 raises"
                 (fn () => N.train { order = 2, smoothing = N.AddK 0.0 } corpus)
      val () = Harness.checkRaises "AddK negative raises"
                 (fn () => N.train { order = 2, smoothing = N.AddK ~0.5 } corpus)
      val () = Harness.checkRaises "Backoff 0 raises"
                 (fn () => N.train { order = 2, smoothing = N.Backoff 0.0 } corpus)
      val () = Harness.checkRaises "Backoff > 1 raises"
                 (fn () => N.train { order = 2, smoothing = N.Backoff 1.5 } corpus)

      fun domain name smoothing =
        Harness.check name
          ((ignore (N.train { order = 2, smoothing = smoothing } corpus); false)
           handle Domain => true)
      val nan = 0.0 / 0.0
      val () = domain "AddK nan raises Domain" (N.AddK nan)
      val () = domain "AddK inf raises Domain" (N.AddK Real.posInf)
      val () = domain "Backoff nan raises Domain" (N.Backoff nan)
      val () = domain "Backoff inf raises Domain" (N.Backoff Real.posInf)
      val () = domain "Backoff 1 raises Domain" (N.Backoff 1.0)

      val () = Harness.section "empty corpus still trains (vocab = {eos})"
      val em = N.trainN 2 []
      val () = Harness.checkStringList "empty-corpus vocab is just eos"
                 ([N.eos], N.vocab em)
    in
      ()
    end
end
