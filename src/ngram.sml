(* ngram.sml -- pure n-gram language model with add-k and interpolated-backoff
   smoothing. See ngram.sig for the contract.

   Implementation notes
   --------------------
   * Counts are kept in sorted association lists keyed by a string that encodes
     the n-gram unambiguously: every token carries a tag, and words also carry
     their length, so no token content can imitate a boundary marker or a
     separator. Lookups walk the sorted list; everything is deterministic and
     Basis-only.
   * Sorting uses a hand-written merge sort (no `ListMergeSort`, which is not in
     the Basis and is unavailable / non-portable). The sort is stable and order
     is byte-identical under MLton and Poly/ML.
   * The model retains counts for every order from 1..n so that interpolated
     backoff can consult lower orders. Add-k only ever consults order n and the
     unigram total. *)

structure Ngram :> NGRAM =
struct
  val eos = "\000</s>"

  (* Tokens as the model sees them. The start marker and the out-of-vocabulary
     class have no string form, so no caller's token can equal them; the string
     `eos` always means the end marker. *)
  datatype token = Start | End | Unk | Word of string

  fun ofString s = if s = eos then End else Word s

  datatype smoothing =
      AddK of real
    | Backoff of real

  type config = { order : int, smoothing : smoothing }

  val laplace : config = { order = 2, smoothing = AddK 1.0 }

  (* ----- generic sorting (Basis-only merge sort) ----- *)

  fun merge cmp (xs, ys) =
    case (xs, ys) of
        ([], _) => ys
      | (_, []) => xs
      | (x :: xs', y :: ys') =>
          (case cmp (x, y) of
               GREATER => y :: merge cmp (xs, ys')
             | _ => x :: merge cmp (xs', ys))

  fun msort cmp xs =
    let
      fun split [] = ([], [])
        | split [a] = ([a], [])
        | split (a :: b :: rest) =
            let val (l, r) = split rest in (a :: l, b :: r) end
    in
      case xs of
          [] => []
        | [_] => xs
        | _ =>
            let val (l, r) = split xs
            in merge cmp (msort cmp l, msort cmp r) end
    end

  (* Sorted, de-duplicated string list. *)
  fun sortedNub xs =
    let
      val sorted = msort String.compare xs
      fun dedup [] = []
        | dedup [x] = [x]
        | dedup (x :: y :: rest) =
            if x = y then dedup (y :: rest) else x :: dedup (y :: rest)
    in
      dedup sorted
    end

  (* ----- count tables: sorted assoc lists keyed by an encoded n-gram ----- *)

  fun encode Start = "s"
    | encode End = "e"
    | encode Unk = "u"
    | encode (Word w) = "w" ^ Int.toString (size w) ^ ":" ^ w

  fun key toks = String.concat (List.map encode toks)

  (* A count table maps a string key to an int. Stored sorted by key for
     deterministic structure; lookups are linear but corpora here are small. *)
  type table = (string * int) list

  fun lookup (tbl : table) k =
    case List.find (fn (k', _) => k' = k) tbl of
        SOME (_, c) => c
      | NONE => 0

  (* Tally a list of keys into a sorted (key, count) table. *)
  fun tally keys =
    let
      val sorted = msort String.compare keys
      fun group [] = []
        | group (x :: rest) =
            let
              fun take acc [] = (acc, [])
                | take acc (y :: ys) =
                    if y = x then take (acc + 1) ys else (acc, y :: ys)
              val (c, rest') = take 1 rest
            in
              (x, c) :: group rest'
            end
    in
      group sorted
    end

  (* ----- the model ----- *)

  type model =
    { order   : int
    , smooth  : smoothing
    , vocab   : string list          (* real tokens + eos, sorted, deduped *)
    , vocabN  : int                  (* |vocab| *)
    , real    : string list          (* real tokens only, for membership *)
      (* counts.(i) holds the (i+1)-gram counts, i = 0 .. order-1. Each entry is
         the count of a full i+1-gram; context counts are derived by summing or
         stored separately below. *)
    , grams   : table vector
      (* context counts: ctxCounts.(i) maps an i-gram *context* (length i) to
         its total occurrence as a prefix of an (i+1)-gram, for i = 0..order-1.
         ctxCounts.(0) at key "" is the unigram grand total. *)
    , ctx     : table vector
    , uniTotal : int                 (* total unigram tokens (incl eos) *)
    }

  fun order (m : model) = #order m
  fun vocab (m : model) = #vocab m

  (* Map a query token to its training identity: words seen in training and the
     markers keep their identity; any other word becomes the OOV class. *)
  fun normTok (m : model) (Word w) =
        if List.exists (fn x => x = w) (#real m) then Word w else Unk
    | normTok _ t = t

  (* Build per-order n-gram lists from a single padded sentence for a given
     order n: returns, for each k in 1..n, the list of k-gram key-strings and
     the list of (k-1)-context key-strings. We generate them together. *)

  fun padSentence n toks =
    List.tabulate (n - 1, fn _ => Start) @ toks @ [End]

  (* All k-length windows of a token list. *)
  fun windows k toks =
    let
      val len = List.length toks
      fun nth i = List.nth (toks, i)
      fun go i =
        if i + k > len then []
        else List.tabulate (k, fn j => nth (i + j)) :: go (i + 1)
    in
      if k <= 0 then [] else go 0
    end

  fun train (cfg : config) corpus =
    let
      val n = #order cfg
      val () = if n < 1 then raise Domain else ()
      val () =
        case #smoothing cfg of
            (* phrased so that nan fails too *)
            AddK k => if k > 0.0 andalso Real.isFinite k then () else raise Domain
          | Backoff d => if d > 0.0 andalso d < 1.0 then () else raise Domain

      (* Real vocabulary: every token appearing in any sentence. *)
      val allReal = List.concat corpus
      val realToks = sortedNub allReal
      val vocabList = sortedNub (eos :: allReal)
      val vocabN = List.length vocabList
      val sentences = List.map (List.map ofString) corpus

      (* For each order k in 1..n, collect k-gram keys and context keys across
         the whole corpus. Each sentence is padded to that order. *)
      fun gramsFor k =
        let
          val wins =
            List.concat (List.map (fn s => windows k (padSentence k s)) sentences)
        in
          tally (List.map key wins)
        end

      fun ctxFor k =
        (* contexts are the (k-1)-prefixes of the k-grams; tally their counts.
           For k = 1 the context is the empty list -> single key "" = total. *)
        let
          val wins =
            List.concat (List.map (fn s => windows k (padSentence k s)) sentences)
          val ctxs = List.map (fn w => key (List.take (w, k - 1))) wins
        in
          tally ctxs
        end

      val gramsVec = Vector.tabulate (n, fn i => gramsFor (i + 1))
      val ctxVec = Vector.tabulate (n, fn i => ctxFor (i + 1))

      (* Unigram grand total = total predicted tokens across corpus. *)
      val uniTotal =
        List.foldl (fn ((_, c), acc) => acc + c) 0 (Vector.sub (gramsVec, 0))
    in
      { order = n
      , smooth = #smoothing cfg
      , vocab = vocabList
      , vocabN = vocabN
      , real = realToks
      , grams = gramsVec
      , ctx = ctxVec
      , uniTotal = uniTotal
      }
    end

  fun trainN n corpus = train { order = n, smoothing = AddK 1.0 } corpus

  (* Prediction-space size: vocabulary plus the single OOV class. *)
  fun vfull (m : model) = #vocabN m + 1

  (* count of a full k-gram (k = length of toks). *)
  fun gramCount (m : model) toks =
    let val k = List.length toks
    in
      if k < 1 orelse k > #order m then 0
      else lookup (Vector.sub (#grams m, k - 1)) (key toks)
    end

  (* count of a context of length (k-1) as the prefix of a k-gram. *)
  fun ctxCount (m : model) (k, context) =
    if k < 1 orelse k > #order m then 0
    else lookup (Vector.sub (#ctx m, k - 1)) (key context)

  (* add-one smoothed unigram, a proper distribution over the prediction
     space. Used as the backoff base. *)
  fun uniProb (m : model) w =
    let
      val c = gramCount m [w]
    in
      (Real.fromInt c + 1.0)
        / (Real.fromInt (#uniTotal m) + Real.fromInt (vfull m))
    end

  (* Interpolated backoff probability of `w` given `context` (length = k-1),
     where the model order is n. d is the top mixing weight. *)
  fun backoffProb (m : model) d (k, context, w) =
    if k <= 1 then uniProb m w
    else
      let
        val cc = ctxCount m (k, context)
      in
        if cc = 0 then
          (* unseen context: pass all weight to the lower order *)
          backoffProb m d (k - 1, tl context, w)
        else
          let
            val full = gramCount m (context @ [w])
            val mle = Real.fromInt full / Real.fromInt cc
            val lower = backoffProb m d (k - 1, tl context, w)
          in
            d * mle + (1.0 - d) * lower
          end
      end

  fun addKProb (m : model) kk (context, w) =
    let
      val n = #order m
      val full = gramCount m (context @ [w])
      val cc = ctxCount m (n, context)
    in
      (Real.fromInt full + kk)
        / (Real.fromInt cc + kk * Real.fromInt (vfull m))
    end

  (* Reduce a raw query n-gram to (context, target) of the model's order, with
     left-padding by the start marker and truncation to the final `order`
     tokens, and OOV-normalisation of every token. *)
  fun prepare (m : model) raw =
    case raw of
        [] => raise Empty
      | _ =>
          let
            val n = #order m
            (* keep only the final n tokens *)
            val len = List.length raw
            val kept = if len > n then List.drop (raw, len - n) else raw
            (* left-pad with start markers up to length n *)
            val pad = n - List.length kept
            val padded =
              (List.tabulate (if pad > 0 then pad else 0, fn _ => Start))
              @ kept
            val normed = List.map (normTok m) padded
            val context = List.take (normed, n - 1)
            val target = List.last normed
          in
            (context, target)
          end

  fun probOf (m : model) raw =
    let
      val (context, target) = prepare m raw
      val n = #order m
    in
      case #smooth m of
          AddK kk => addKProb m kk (context, target)
        | Backoff d => backoffProb m d (n, context, target)
    end

  fun prob m raw = probOf m (List.map ofString raw)

  fun logprob m raw = Math.ln (prob m raw)

  (* Score a whole sentence: sum logprob over its padded n-grams (every window
     of length `order` of the padded sentence, i.e. each predicted token given
     its context). *)
  fun sentenceLogProb (m : model) sentence =
    let
      val n = #order m
      val padded = padSentence n (List.map ofString sentence)
      val wins = windows n padded
    in
      List.foldl (fn (w, acc) => acc + Math.ln (probOf m w)) 0.0 wins
    end

  (* Number of predicted tokens in a sentence: its real tokens plus one eos. *)
  fun predictedCount sentence = List.length sentence + 1

  fun perplexity (m : model) corpus =
    let
      val totalLP =
        List.foldl (fn (s, acc) => acc + sentenceLogProb m s) 0.0 corpus
      val totalN =
        List.foldl (fn (s, acc) => acc + predictedCount s) 0 corpus
    in
      if totalN = 0 then raise Domain
      else Math.exp (~ totalLP / Real.fromInt totalN)
    end
end
