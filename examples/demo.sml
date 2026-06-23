(* demo.sml

   A tour of `sml-ngram`: trains n-gram language models on a tiny corpus, then
   shows conditional probabilities (with smoothing), sentence log-probabilities,
   and perplexity on familiar vs. foreign held-out text. Output is fully
   deterministic and byte-identical across MLton and Poly/ML -- no clocks, no
   randomness.

   Build and run with `make example`. *)

structure N = Ngram

fun line s = print (s ^ "\n")
fun tokens s = String.tokens (fn c => c = #" ") s

(* Format a real with a fixed number of decimals (StandardML `Real.fmt` is
   identical enough across compilers at this precision for a demo). *)
fun fmt r = Real.fmt (StringCvt.FIX (SOME 4)) r

val corpus =
  List.map tokens
    [ "the cat sat on the mat"
    , "the cat sat on the hat"
    , "the dog sat on the log"
    , "the dog ran in the park"
    , "a cat and a dog"
    , "the cat and the dog played" ]

val bigram = N.train N.laplace corpus
val backoff = N.train { order = 2, smoothing = N.Backoff 0.4 } corpus

val familiar = List.map tokens [ "the cat sat on the mat" ]
val foreign  = List.map tokens [ "quantum flux capacitor overload imminent" ]

val () = line "=== sml-ngram demo ==========================================="
val () = line ""
val () = line "Training corpus (6 sentences)"
val () = List.app (fn s => line ("  " ^ String.concatWith " " s)) corpus
val () = line ""
val () = line ("Order: " ^ Int.toString (N.order bigram)
               ^ "   |vocab| (incl </s>): " ^ Int.toString (List.length (N.vocab bigram)))
val () = line ""

val () = line "Add-one (Laplace) conditional probabilities P(w | context)"
val () = line ("  P(sat | cat)    = " ^ fmt (N.prob bigram ["cat", "sat"]))
val () = line ("  P(dog | the)    = " ^ fmt (N.prob bigram ["the", "dog"]))
val () = line ("  P(cat | mat)    = " ^ fmt (N.prob bigram ["mat", "cat"]) ^ "   (unseen -> smoothed, still > 0)")
val () = line ("  P(</s> | played)= " ^ fmt (N.prob bigram ["played", N.eos]))
val () = line ""

val () = line "Backoff (d = 0.4) conditional probabilities"
val () = line ("  P(sat | cat)    = " ^ fmt (N.prob backoff ["cat", "sat"]))
val () = line ("  P(cat | mat)    = " ^ fmt (N.prob backoff ["mat", "cat"]) ^ "   (backs off to lower order)")
val () = line ""

val () = line "Sentence log-probabilities (add-one bigram)"
val () = List.app
           (fn s => line ("  logP(" ^ String.concatWith " " s ^ ") = "
                          ^ fmt (N.sentenceLogProb bigram s)))
           [ tokens "the cat sat", tokens "the dog ran" ]
val () = line ""

val () = line "Perplexity (lower = better fit)"
val () = line ("  familiar text : " ^ fmt (N.perplexity bigram familiar))
val () = line ("  foreign  text : " ^ fmt (N.perplexity bigram foreign))
val () = line ("  => the model perplexes less on text resembling its training data")
val () = line ""
val () = line "=============================================================="
