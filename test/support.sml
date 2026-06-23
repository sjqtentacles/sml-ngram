(* support.sml -- shared helpers for the sml-ngram tests.

   Every probability is floating point, so comparisons go through an explicit
   epsilon (`approx`) rather than string or structural equality: `Real.toString`
   differs between MLton and Poly/ML, and the closed-form expectations only
   match up to rounding. A loose `eps` (1e-9) pins the algebraic identities
   (e.g. a conditional distribution summing to 1, logprob = ln prob); the
   ordering checks on perplexity use strict `<` on the reals themselves, never
   on stringified reals. *)

structure Support =
struct
  structure N = Ngram

  val eps = 1E~9

  fun approx (a, b) = Real.abs (a - b) <= eps

  (* approx with a caller-supplied tolerance. *)
  fun approxTol tol (a, b) = Real.abs (a - b) <= tol

  fun checkApprox name (expected, actual) =
    Harness.check name (approx (expected, actual))

  fun checkApproxTol tol name (expected, actual) =
    Harness.check name (approxTol tol (expected, actual))

  (* Sum a list of reals left-to-right. *)
  fun sumReals xs = List.foldl (op +) 0.0 xs

  (* Sum P(w | ctx) over the whole prediction space for a fixed context `ctx`
     (a token list of length order-1). The prediction space is the reported
     vocabulary plus one representative out-of-vocabulary token standing in for
     the single OOV/unknown class; including it makes the sum a genuine 1.0.
     Each n-gram is ctx @ [w]. *)
  fun condDistSum m ctx =
    let
      val oovRep = "<<oov-representative-zzz>>"
      val targets = N.vocab m @ [oovRep]
    in
      sumReals (List.map (fn w => N.prob m (ctx @ [w])) targets)
    end

  (* A small fixed training corpus reused across suites. Deliberately
     repetitive so counts are easy to reason about and so trained-like data is
     clearly more probable than foreign data. *)
  fun tokens s = String.tokens (fn c => c = #" ") s

  val corpus =
    List.map tokens
      [ "the cat sat on the mat"
      , "the cat sat on the hat"
      , "the dog sat on the log"
      , "the dog ran in the park"
      , "a cat and a dog"
      , "the cat and the dog played" ]

  (* Held-out data that looks like the training corpus. *)
  val familiar =
    List.map tokens
      [ "the cat sat on the mat"
      , "the dog sat on the log" ]

  (* Foreign data sharing little vocabulary / structure with training. *)
  val foreign =
    List.map tokens
      [ "quantum flux capacitor overload imminent"
      , "zebra xylophone jubilantly quizzed walruses" ]

  (* Default bigram add-one model used across suites. *)
  val bigram = N.train N.laplace corpus
end
