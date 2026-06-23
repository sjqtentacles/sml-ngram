(* test_perplexity.sml -- sentence log-probability, the perplexity definition,
   and the central modelling property: a model perplexes less on data that
   resembles its training corpus than on foreign data.

   All comparisons are tolerance-based or strict `<` on the reals themselves;
   no stringified-real equality anywhere. *)

structure PerplexityTests =
struct
  open Support
  structure N = Ngram

  fun run () =
    let
      val () = Harness.section "sentenceLogProb = sum of per-step logprobs"
      (* For a bigram model the sentence "the cat" expands to the padded
         n-grams (<s>,the),(the,cat),(cat,</s>); sentenceLogProb is their
         logprob sum. We reconstruct that sum via the public prob API by
         left-padding each prefix. *)
      val sent = ["the", "cat"]
      val manual =
        Math.ln (N.prob bigram ["the"])               (* <s> the  *)
        + Math.ln (N.prob bigram ["the", "cat"])       (* the cat  *)
        + Math.ln (N.prob bigram ["cat", N.eos])       (* cat </s> *)
      val () = checkApprox "sentenceLogProb matches manual sum"
                 (manual, N.sentenceLogProb bigram sent)

      val () = Harness.section "sentence log-probabilities are finite & <= 0"
      val slp = N.sentenceLogProb bigram ["the","cat","sat","on","the","mat"]
      val () = Harness.checkBool "sentenceLogProb <= 0" (true, slp <= eps)
      val () = Harness.checkBool "sentenceLogProb is finite"
                 (true, Real.isFinite slp)
      (* Empty sentence is still scored (just the <s>... -> eos transition). *)
      val () = Harness.checkBool "empty sentence scored, <= 0"
                 (true, N.sentenceLogProb bigram [] <= eps)

      val () = Harness.section "perplexity is positive and finite"
      val ppFam = N.perplexity bigram familiar
      val () = Harness.checkBool "perplexity > 0" (true, ppFam > 0.0)
      val () = Harness.checkBool "perplexity finite" (true, Real.isFinite ppFam)

      val () = Harness.section "perplexity: familiar data perplexes less than foreign"
      val ppForeign = N.perplexity bigram foreign
      val () = Harness.checkBool "PP(familiar) < PP(foreign)"
                 (true, ppFam < ppForeign)
      (* Same property under add-k trigram and under backoff. *)
      val trig = N.train { order = 3, smoothing = N.AddK 0.5 } corpus
      val () = Harness.checkBool "trigram PP(familiar) < PP(foreign)"
                 (true, N.perplexity trig familiar < N.perplexity trig foreign)
      val bo = N.train { order = 2, smoothing = N.Backoff 0.4 } corpus
      val () = Harness.checkBool "backoff PP(familiar) < PP(foreign)"
                 (true, N.perplexity bo familiar < N.perplexity bo foreign)

      val () = Harness.section "perplexity relates to sentence log-prob"
      (* For a single sentence, PP = exp(- logprob / numPredicted). The padded
         "the cat" has 3 predicted tokens (cat, eos, and the first real word
         after start padding -> actually: real tokens + eos = 2 + 1 = 3). *)
      val one = ["the", "cat"]
      val n = 2 + 1  (* |sentence| real tokens + 1 eos *)
      val expectedPP =
        Math.exp (~ (N.sentenceLogProb bigram one) / Real.fromInt n)
      val () = checkApproxTol 1E~6 "single-sentence PP = exp(-LL/N)"
                 (expectedPP, N.perplexity bigram [one])

      val () = Harness.section "perplexity on empty / degenerate corpora"
      (* A corpus of only empty sentences still has predicted tokens (one eos
         each), so perplexity is defined and positive. *)
      val () = Harness.checkBool "corpus of empty sentences has positive PP"
                 (true, N.perplexity bigram [[], []] > 0.0)
      (* A corpus with no sentences at all has no predicted tokens -> Domain. *)
      val () = Harness.checkRaises "empty corpus -> Domain"
                 (fn () => N.perplexity bigram [])
    in
      ()
    end
end
