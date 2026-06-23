(* test_smoothing.sml -- the smoothing variants: add-k (Laplace at k=1) and
   backoff. Core property: an unseen n-gram still gets nonzero probability, and
   each variant induces a proper distribution over the prediction space. *)

structure SmoothingTests =
struct
  open Support
  structure N = Ngram

  val oov = "<<oov-zzz>>"
  fun distSum m ctx =
    sumReals (List.map (fn w => N.prob m (ctx @ [w])) (N.vocab m @ [oov]))

  fun run () =
    let
      val () = Harness.section "add-k: unseen n-grams are nonzero"
      val lap = N.train { order = 2, smoothing = N.AddK 1.0 } corpus
      val k05 = N.train { order = 2, smoothing = N.AddK 0.5 } corpus
      (* "mat cat" never occurs; "the cat" does. Both must be > 0. *)
      val () = Harness.checkBool "Laplace: unseen bigram > 0"
                 (true, N.prob lap ["mat", "cat"] > 0.0)
      val () = Harness.checkBool "AddK 0.5: unseen bigram > 0"
                 (true, N.prob k05 ["mat", "cat"] > 0.0)
      (* Wholly unseen context still yields nonzero, proper probabilities. *)
      val () = Harness.checkBool "Laplace: unseen context > 0"
                 (true, N.prob lap ["zzz", "qqq"] > 0.0)

      val () = Harness.section "laplace config = AddK 1.0"
      val () = checkApprox "laplace P matches AddK 1.0 (seen)"
                 (N.prob lap ["cat", "sat"], N.prob bigram ["cat", "sat"])
      val () = checkApprox "laplace P matches AddK 1.0 (unseen)"
                 (N.prob lap ["mat", "cat"], N.prob bigram ["mat", "cat"])

      val () = Harness.section "add-k: a seen n-gram beats an unseen one"
      val () = Harness.checkBool "P(sat|cat) > P(cat|mat)"
                 (true, N.prob lap ["cat","sat"] > N.prob lap ["mat","cat"])
      (* Smaller k concentrates more mass on observed events, so the seen
         transition is at least as probable under k=0.5 as under k=1.0. *)
      val () = Harness.checkBool "smaller k raises seen-event probability"
                 (true, N.prob k05 ["cat","sat"] > N.prob lap ["cat","sat"])

      val () = Harness.section "add-k: distribution sums to 1"
      val () = checkApprox "AddK 0.5 sum_w P(w|the) = 1" (1.0, distSum k05 ["the"])
      val () = checkApprox "AddK 0.5 sum_w P(w|unseen) = 1" (1.0, distSum k05 ["zzz"])

      val () = Harness.section "backoff: unseen n-grams are nonzero"
      val bo = N.train { order = 2, smoothing = N.Backoff 0.4 } corpus
      val bo3 = N.train { order = 3, smoothing = N.Backoff 0.4 } corpus
      val () = Harness.checkBool "Backoff bigram: unseen > 0"
                 (true, N.prob bo ["mat", "cat"] > 0.0)
      val () = Harness.checkBool "Backoff bigram: unseen context > 0"
                 (true, N.prob bo ["zzz", "qqq"] > 0.0)
      val () = Harness.checkBool "Backoff trigram: unseen > 0"
                 (true, N.prob bo3 ["mat","hat","log"] > 0.0)

      val () = Harness.section "backoff: distribution sums to 1"
      val () = checkApprox "Backoff sum_w P(w|the) = 1" (1.0, distSum bo ["the"])
      val () = checkApprox "Backoff sum_w P(w|cat) = 1" (1.0, distSum bo ["cat"])
      val () = checkApprox "Backoff sum_w P(w|unseen ctx) = 1"
                 (1.0, distSum bo ["zzz"])
      val () = checkApprox "Backoff trigram sum_w P(w|the,cat) = 1"
                 (1.0, sumReals (List.map (fn w => N.prob bo3 (["the","cat"] @ [w])) (N.vocab bo3 @ [oov])))

      val () = Harness.section "backoff: a seen n-gram beats an unseen one"
      val () = Harness.checkBool "Backoff P(sat|cat) > P(cat|mat)"
                 (true, N.prob bo ["cat","sat"] > N.prob bo ["mat","cat"])
      (* logprob identity holds for backoff too. *)
      val () = checkApprox "Backoff logprob = ln prob"
                 (Math.ln (N.prob bo ["cat","sat"]), N.logprob bo ["cat","sat"])
    in
      ()
    end
end
