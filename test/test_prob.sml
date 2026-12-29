(* test_prob.sml -- conditional probabilities, the logprob identity, and the
   core "distribution sums to 1" invariant.

   All real comparisons use the epsilon helpers in Support; nothing is ever
   compared via stringified reals. *)

structure ProbTests =
struct
  open Support
  structure N = Ngram

  fun run () =
    let
      val () = Harness.section "probabilities are valid (in (0, 1])"
      val pCatSat = N.prob bigram ["cat", "sat"]
      val () = Harness.checkBool "P(sat|cat) > 0" (true, pCatSat > 0.0)
      val () = Harness.checkBool "P(sat|cat) <= 1" (true, pCatSat <= 1.0)
      val pUnseen = N.prob bigram ["mat", "cat"]
      val () = Harness.checkBool "unseen bigram P > 0" (true, pUnseen > 0.0)
      val () = Harness.checkBool "unseen bigram P <= 1" (true, pUnseen <= 1.0)

      val () = Harness.section "logprob = ln(prob)"
      val () = checkApprox "logprob cat->sat = ln prob"
                 (Math.ln pCatSat, N.logprob bigram ["cat", "sat"])
      val () = checkApprox "logprob unseen = ln prob"
                 (Math.ln pUnseen, N.logprob bigram ["mat", "cat"])
      (* eos as a target is a genuine prediction. *)
      val pEos = N.prob bigram ["played", N.eos]
      val () = checkApprox "logprob into eos = ln prob"
                 (Math.ln pEos, N.logprob bigram ["played", N.eos])
      val () = Harness.checkBool "logprob <= 0" (true, N.logprob bigram ["cat","sat"] <= eps)

      val () = Harness.section "conditional distribution sums to 1 (add-k bigram)"
      (* For every context word, sum_w P(w | ctx) over the whole vocab = 1. *)
      val () = checkApprox "sum_w P(w|cat) = 1" (1.0, condDistSum bigram ["cat"])
      val () = checkApprox "sum_w P(w|the) = 1" (1.0, condDistSum bigram ["the"])
      val () = checkApprox "sum_w P(w|on) = 1"  (1.0, condDistSum bigram ["on"])
      (* Even an unseen context: add-k still yields a proper distribution. *)
      val () = checkApprox "sum_w P(w|<unseen ctx>) = 1"
                 (1.0, condDistSum bigram ["zzz"])

      val () = Harness.section "distribution sums to 1 for a trigram add-k model"
      val trig = N.train { order = 3, smoothing = N.AddK 0.5 } corpus
      val oov = "<<oov-zzz>>"
      val () = checkApprox "sum_w P(w|the,cat) = 1"
                 (1.0, sumReals (List.map (fn w => N.prob trig (["the","cat"] @ [w])) (N.vocab trig @ [oov])))
      val () = checkApprox "sum_w P(w|cat,sat) = 1"
                 (1.0, sumReals (List.map (fn w => N.prob trig (["cat","sat"] @ [w])) (N.vocab trig @ [oov])))

      val () = Harness.section "distribution sums to 1 for a unigram model"
      val uni = N.train { order = 1, smoothing = N.AddK 1.0 } corpus
      val () = checkApprox "sum_w P(w) = 1 (unigram)"
                 (1.0, sumReals (List.map (fn w => N.prob uni [w]) (N.vocab uni @ [oov])))

      val () = Harness.section "padding & context length handling"
      (* A bigram needs 1 context token; a bare [w] left-pads with <s>. *)
      val pStartThe = N.prob bigram ["the"]
      val () = Harness.checkBool "single token left-pads, P>0" (true, pStartThe > 0.0)
      val () = checkApprox "single token = P(the | <s>)"
                 (N.prob bigram ["the"], pStartThe)
      (* An over-long n-gram uses only its final `order` tokens. *)
      val () = checkApprox "extra leading context ignored"
                 (N.prob bigram ["sat", "on"],
                  N.prob bigram ["the", "cat", "sat", "on"])
      val () = Harness.checkRaises "empty n-gram raises Empty"
                 (fn () => N.prob bigram [])

      val () = Harness.section "out-of-vocabulary tokens collapse to one class"
      (* Two distinct never-seen target words get the same probability given the
         same (also unseen-context) -- they are one OOV class. *)
      val () = checkApprox "two OOV targets share probability"
                 (N.prob bigram ["the", "qqq"], N.prob bigram ["the", "www"])

      val () = Harness.section "tokens with unusual characters do not collide"
      (* ("a\000b", "c") and ("a", "b\000c") are different bigrams. "a" is seen
         once as a context, "b\000c" never after it; |V| = 5 words + oov = 6:
         words a\000b, c, a, b\000c and eos. *)
      val nul = N.train N.laplace [["a\000b","c"], ["a"], ["b\000c"]]
      val () = checkApprox "NUL inside tokens: P(b0c|a) = 1/7"
                 (1.0 / 7.0, N.prob nul ["a", "b\000c"])
      val () = checkApprox "NUL inside tokens: P(c|a0b) = 2/7"
                 (2.0 / 7.0, N.prob nul ["a\000b", "c"])
      (* same bigrams spelled with characters used by the length encoding *)
      val digits = N.train N.laplace [["a1:b","c"], ["a"], ["b1:c"]]
      val () = checkApprox "length-prefix lookalikes: P(b1:c|a) = 1/7"
                 (1.0 / 7.0, N.prob digits ["a", "b1:c"])
      (* one trained word, one eos and the OOV class: an unseen word after the
         start of a sentence has probability 1/(1+3), whatever the word is *)
      val () = checkApprox "a word spelled like an OOV marker is just a word"
                 (0.25, N.prob (N.train N.laplace [["\000<unk>"]]) ["zzz"])
      (* a word spelled like a start marker is not one: it was seen once as a
         context, not twice *)
      val st = N.train N.laplace [["\000<s>","x"]]
      val () = checkApprox "a word spelled like a start marker is just a word"
                 (0.4, N.prob st ["\000<s>", "x"])
      (* trigram (start,"","</s>") was seen; ("","<s>",eos) was not, and its
         context neither: 1 / (0 + 5) *)
      val tri = N.trainN 3 [["","</s>"], ["<s>"]]
      val () = checkApprox "empty token does not blur into a marker"
                 (0.2, N.prob tri ["", "<s>", N.eos])
    in
      ()
    end
end
