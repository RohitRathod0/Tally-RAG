from tally_rag.retrieve import Chunk, apply_boost, rrf


def test_rrf_expected_order():
    # 'b' is 2nd and 1st -> best; 'a' is 1st and 3rd; 'c' 3rd and 2nd; 'd' only in one list.
    fused = [cid for cid, _ in rrf([["a", "b", "c"], ["b", "c", "a", "d"]])]
    assert fused == ["b", "a", "c", "d"]


def test_rrf_scores_use_k60():
    (cid, score), = rrf([["x"]])
    assert cid == "x" and abs(score - 1 / 61) < 1e-12


def _c(cid, version, rerank):
    return Chunk(cid, "d", "T", 1, 1, "S", "text", version, {"rerank": rerank})


def test_boost_breaks_tie_in_favour_of_tallyprime():
    ranked = apply_boost([_c("erp", "erp9", 2.0), _c("prime", "tallyprime", 2.0)])
    assert [c.chunk_id for c in ranked] == ["prime", "erp"]
    assert ranked[0].scores["final"] == 2.1


def test_boost_does_not_override_clear_winner():
    ranked = apply_boost([_c("prime", "tallyprime", 1.0), _c("erp", "erp9", 3.0)])
    assert [c.chunk_id for c in ranked] == ["erp", "prime"]
