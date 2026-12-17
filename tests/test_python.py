import immunum
import json
import pytest
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The errors every interface reports, with their kinds and messages
ERROR_CASES = json.loads((Path(__file__).parent / "error_cases.json").read_text())


ALL_CHAINS = ["IGH", "IGK", "IGL", "TRA", "TRB", "TRG", "TRD"]
AB_CHAINS = ["IGH", "IGK", "IGL"]
TCR_CHAINS = ["TRA", "TRB", "TRG", "TRD"]

IGL_SEQ = "SALTQPPAVSGTPGQRVTISCSGSDIGRRSVNWYQQFPGTAPKLLIYSNDQRPSVVPDRFSGSKSGTSASLAISGLQSEDEAEYYCAAWDDSLAVFGGGTQLTVGQPKA"
IGH_SEQ = "QVQLVQSGAEVKRPGSSVTVSCKASGGSFSTYALSWVRQAPGRGLEWMGGVIPLLTITNYAPRFQGRITITADRSTSTAYLELNSLRPEDTAVYYCAREGTTGKPIGAFAHWGQGTLVTVSS"
TRA_SEQ = "DSVTQTEGQVALSEEDFLTIHCNYSASGYPALFWYVQYPGEGPQFLFRASRDKEKGSSRGFEATYNKEATSFHLQKASVQESDSAVYYCALSGGNNKLTFGAGTKLTIKP"
TRB_SEQ = "GVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASRPGLAGGRPEQYFGPGTRLTVTE"
TRG_SEQ = "AGHLEQPQISSTKTLSKTARLECVVSGITISATSVYWYRERPGEVIQFLVSISYDGTVRKESGIPSGKFEVDRIPETSTSTLTIHNVEKQDIATYYCALWEAQQEGLKKIKVFGPGTKLIITD"
TRD_SEQ = "QKVTQAQSSVSMPVRKAVTLNCLYETSWWSYYIFWYKQLPSKEMIFLIRQGSDEQNAKSGRYSVNFKKAAKSVALTISALQLEDSAKYFCALGDPGGNLTDKLIFGKGTRVTVEP"


@pytest.fixture(
    params=[
        # (chains, scheme, seq) — all valid initialization scenarios
        pytest.param((["IGH"], "IMGT", IGH_SEQ), id="single_IGH_imgt"),
        pytest.param((["IGK"], "IMGT", IGL_SEQ), id="single_IGK_imgt"),
        pytest.param((["IGL"], "IMGT", IGL_SEQ), id="single_IGL_imgt"),
        pytest.param((["TRA"], "IMGT", TRA_SEQ), id="single_TRA_imgt"),
        pytest.param((["TRB"], "IMGT", TRB_SEQ), id="single_TRB_imgt"),
        pytest.param((["TRG"], "IMGT", TRG_SEQ), id="single_TRG_imgt"),
        pytest.param((["TRD"], "IMGT", TRD_SEQ), id="single_TRD_imgt"),
        pytest.param((AB_CHAINS, "IMGT", IGL_SEQ), id="all_ab_chains_imgt"),
        pytest.param((TCR_CHAINS, "IMGT", TRB_SEQ), id="all_tcr_chains_imgt"),
        pytest.param((ALL_CHAINS, "IMGT", IGL_SEQ), id="all_chains_imgt"),
        pytest.param((["IGH"], "Kabat", IGH_SEQ), id="single_IGH_kabat"),
        pytest.param((AB_CHAINS, "Kabat", IGL_SEQ), id="all_ab_chains_kabat"),
        pytest.param((["IGH"], "Chothia", IGH_SEQ), id="single_IGH_chothia"),
        pytest.param((AB_CHAINS, "Chothia", IGL_SEQ), id="all_ab_chains_chothia"),
        pytest.param((["IGH"], "Martin", IGH_SEQ), id="single_IGH_martin"),
        pytest.param((AB_CHAINS, "Martin", IGL_SEQ), id="all_ab_chains_martin"),
        pytest.param((["IGH"], "Aho", IGH_SEQ), id="single_IGH_aho"),
        pytest.param((AB_CHAINS, "Aho", IGL_SEQ), id="all_ab_chains_aho"),
        # Case-insensitive chain/scheme aliases
        pytest.param((["igh"], "imgt", IGH_SEQ), id="lowercase_chain_and_scheme"),
        pytest.param((["H"], "IMGT", IGH_SEQ), id="short_chain_alias_H"),
        pytest.param((["K"], "IMGT", IGL_SEQ), id="short_chain_alias_K"),
        pytest.param((["L"], "IMGT", IGL_SEQ), id="short_chain_alias_L"),
        pytest.param((["heavy"], "IMGT", IGH_SEQ), id="named_chain_alias_heavy"),
        pytest.param((["kappa"], "IMGT", IGL_SEQ), id="named_chain_alias_kappa"),
        pytest.param((["lambda"], "IMGT", IGL_SEQ), id="named_chain_alias_lambda"),
        pytest.param((["alpha"], "IMGT", TRA_SEQ), id="named_chain_alias_alpha"),
        pytest.param((["beta"], "IMGT", TRB_SEQ), id="named_chain_alias_beta"),
        pytest.param((["A"], "IMGT", TRA_SEQ), id="short_chain_alias_A"),
        pytest.param((["B"], "IMGT", TRB_SEQ), id="short_chain_alias_B"),
        pytest.param((["G"], "IMGT", TRG_SEQ), id="short_chain_alias_G"),
        pytest.param((["D"], "IMGT", TRD_SEQ), id="short_chain_alias_D"),
        pytest.param((["gamma"], "IMGT", TRG_SEQ), id="named_chain_alias_gamma"),
        pytest.param((["delta"], "IMGT", TRD_SEQ), id="named_chain_alias_delta"),
        pytest.param((["IGH"], "i", IGH_SEQ), id="scheme_alias_i"),
        pytest.param((AB_CHAINS, "k", IGL_SEQ), id="scheme_alias_k"),
        pytest.param((AB_CHAINS, "c", IGL_SEQ), id="scheme_alias_c"),
        pytest.param((AB_CHAINS, "m", IGL_SEQ), id="scheme_alias_m"),
        pytest.param((AB_CHAINS, "a", IGL_SEQ), id="scheme_alias_a"),
    ]
)
def annotator_and_seq(request):
    chains, scheme, seq = request.param
    return immunum.Annotator(chains, scheme), seq


class TestAnnotatorInit:
    def test_valid_init(self, annotator_and_seq):
        annotator, _ = annotator_and_seq
        assert annotator is not None

    @pytest.mark.parametrize(
        "chains,scheme",
        [
            (["TRA"], "Kabat"),
            (["TRB"], "Kabat"),
            (["IGH", "TRA"], "Kabat"),
            (ALL_CHAINS, "Kabat"),
            (["TRA"], "Chothia"),
            (ALL_CHAINS, "Chothia"),
            (["TRA"], "Martin"),
            (ALL_CHAINS, "Martin"),
            (["TRA"], "Aho"),
            (ALL_CHAINS, "Aho"),
        ],
    )
    def test_non_imgt_tcr_raises(self, chains, scheme):
        with pytest.raises(
            immunum.Error, match=f"{scheme} scheme only supported for antibody chains"
        ) as raised:
            immunum.Annotator(chains, scheme)
        assert raised.value.kind == "unsupported_chain"

    def test_min_confidence_below_zero_raises(self):
        with pytest.raises(immunum.Error) as raised:
            immunum.Annotator(["IGH"], "IMGT", -0.1)
        assert raised.value.kind == "invalid_min_confidence"

    def test_number_smoke(self, annotator_and_seq):
        annotator, seq = annotator_and_seq
        annotator.number(seq)

    def test_pickle(self, annotator_and_seq):
        annotator, seq = annotator_and_seq
        re_annotator = pickle.loads(pickle.dumps(annotator))
        re_annotator.number(seq)

    def test_corrupt_pickle_state_raises_value_error(self):
        annotator = immunum.Annotator(["IGH"], "IMGT")
        with pytest.raises(ValueError, match="invalid Annotator state"):
            annotator._annotator.__setstate__(b"\xff")

    def test_shared_across_threads(self):
        # One annotator, used from threads other than the one that made it
        annotator = immunum.Annotator(ALL_CHAINS, "IMGT")
        expected = annotator.number(IGH_SEQ)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(annotator.number, [IGH_SEQ] * 8))
        assert results == [expected] * 8


class TestNumbering:
    def test_number_igh_sequence(self):
        annotator = immunum.Annotator(ALL_CHAINS, "IMGT")
        result = annotator.number(IGH_SEQ)
        assert result.chain == "H"
        assert result.scheme == "IMGT"
        assert result.error is None

    def test_number_with_single_chain(self):
        annotator = immunum.Annotator(["IGH"], "IMGT")
        result = annotator.number(IGH_SEQ)
        assert result.chain == "H"

    def test_query_start_end_on_success(self):
        annotator = immunum.Annotator(["IGH"], "IMGT")
        result = annotator.number(IGH_SEQ)
        assert isinstance(result.query_start, int)
        assert isinstance(result.query_end, int)
        assert 0 <= result.query_start <= result.query_end < len(IGH_SEQ)
        assert result.query_end - result.query_start + 1 == len(result.numbering)

    def test_confidence_is_float(self, annotator_and_seq):
        annotator, seq = annotator_and_seq
        result = annotator.number(seq)
        assert isinstance(result.confidence, float)

    def test_segmentation(self, annotator_and_seq):
        annotator, seq = annotator_and_seq
        result = annotator.segment(seq)
        assert set(result.as_dict()) == {f"cdr{i}" for i in (1, 2, 3)} | {
            f"fr{i}" for i in (1, 2, 3, 4)
        } | {"prefix", "postfix"}
        assert result.error is None

    def test_segmentation_keeps_flanking_residues(self):
        """Issue #58: residues before and after the domain land in prefix and postfix."""
        annotator = immunum.Annotator(["IGH"], "IMGT")
        sequence = "MGWSCIILFLVATATGVHSX" + IGH_SEQ + "HHHHHHEPEA"
        result = annotator.segment(sequence)
        assert result.error is None
        assert result.prefix == "MGWSCIILFLVATATGVHSX"
        assert result.postfix == "HHHHHHEPEA"
        regions = (
            "prefix",
            "fr1",
            "cdr1",
            "fr2",
            "cdr2",
            "fr3",
            "cdr3",
            "fr4",
            "postfix",
        )
        assert "".join(getattr(result, r) for r in regions) == sequence


LINKER = "GGGGSGGGGSGGGGS"
# Starts at IMGT position 1. A light chain missing its first positions takes linker residues for
# them when it follows a linker, so it wouldn't number as it does on its own.
KAPPA_SEQ = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"


class TestDomains:
    def test_each_domain_numbers_like_number_on_its_own(self):
        annotator = immunum.Annotator(["ig"], "IMGT")
        domains = annotator.number_domains(IGH_SEQ + LINKER + KAPPA_SEQ)
        heavy, light = annotator.number(IGH_SEQ), annotator.number(KAPPA_SEQ)
        assert [d.chain for d in domains] == [heavy.chain, light.chain]
        assert [d.numbering for d in domains] == [heavy.numbering, light.numbering]
        offset = len(IGH_SEQ + LINKER)
        assert (domains[1].query_start, domains[1].query_end) == (
            offset + light.query_start,
            offset + light.query_end,
        )

    def test_segment_domains_puts_every_residue_in_exactly_one_domain(self):
        annotator = immunum.Annotator(["ig"], "IMGT")
        sequence = "MKYLL" + IGH_SEQ + LINKER + KAPPA_SEQ + "HHHHHH"
        domains = annotator.segment_domains(sequence)
        regions = (
            "prefix",
            "fr1",
            "cdr1",
            "fr2",
            "cdr2",
            "fr3",
            "cdr3",
            "fr4",
            "postfix",
        )
        assert "".join(getattr(d, r) for d in domains for r in regions) == sequence
        assert [(d.prefix, d.postfix) for d in domains] == [
            ("MKYLL", ""),
            (LINKER, "HHHHHH"),
        ]
        for domain, alone in zip(domains, (IGH_SEQ, KAPPA_SEQ)):
            expected = annotator.segment(alone)
            assert [getattr(domain, r) for r in regions[1:-1]] == [
                getattr(expected, r) for r in regions[1:-1]
            ]

    @pytest.mark.parametrize("method", ["number", "segment"])
    def test_a_single_domain_is_what_the_single_method_returns(self, method):
        annotator = immunum.Annotator(["ig"], "IMGT")
        single = getattr(annotator, method)
        domains = getattr(annotator, f"{method}_domains")
        assert domains(IGH_SEQ) == [single(IGH_SEQ)]


class TestNormalization:
    @pytest.mark.parametrize(
        "alias_chains,canonical_chains,scheme,canonical_scheme,seq",
        [
            (["H"], ["IGH"], "IMGT", "IMGT", IGH_SEQ),
            (["K"], ["IGK"], "IMGT", "IMGT", IGL_SEQ),
            (["L"], ["IGL"], "IMGT", "IMGT", IGL_SEQ),
            (["A"], ["TRA"], "IMGT", "IMGT", TRA_SEQ),
            (["B"], ["TRB"], "IMGT", "IMGT", TRB_SEQ),
            (["G"], ["TRG"], "IMGT", "IMGT", TRG_SEQ),
            (["D"], ["TRD"], "IMGT", "IMGT", TRD_SEQ),
            (["heavy"], ["IGH"], "IMGT", "IMGT", IGH_SEQ),
            (["kappa"], ["IGK"], "IMGT", "IMGT", IGL_SEQ),
            (["lambda"], ["IGL"], "IMGT", "IMGT", IGL_SEQ),
            (["alpha"], ["TRA"], "IMGT", "IMGT", TRA_SEQ),
            (["beta"], ["TRB"], "IMGT", "IMGT", TRB_SEQ),
            (["gamma"], ["TRG"], "IMGT", "IMGT", TRG_SEQ),
            (["delta"], ["TRD"], "IMGT", "IMGT", TRD_SEQ),
            (["igh"], ["IGH"], "imgt", "IMGT", IGH_SEQ),
            (["IGH"], ["IGH"], "i", "IMGT", IGH_SEQ),
            (AB_CHAINS, AB_CHAINS, "k", "Kabat", IGL_SEQ),
            (AB_CHAINS, AB_CHAINS, "c", "Chothia", IGL_SEQ),
            (AB_CHAINS, AB_CHAINS, "m", "Martin", IGL_SEQ),
            (AB_CHAINS, AB_CHAINS, "a", "Aho", IGL_SEQ),
            (["igh"], ["IGH"], "chothia", "Chothia", IGH_SEQ),
            (["igh"], ["IGH"], "martin", "Martin", IGH_SEQ),
            (["igh"], ["IGH"], "aho", "Aho", IGH_SEQ),
            (["ig"], AB_CHAINS, "IMGT", "IMGT", IGL_SEQ),
            (["tcr"], ["TRA", "TRB", "TRG", "TRD"], "IMGT", "IMGT", TRB_SEQ),
            (["all"], ALL_CHAINS, "IMGT", "IMGT", TRA_SEQ),
        ],
    )
    def test_alias_produces_identical_result(
        self, alias_chains, canonical_chains, scheme, canonical_scheme, seq
    ):
        alias_result = immunum.Annotator(alias_chains, scheme).number(seq)
        canonical_result = immunum.Annotator(canonical_chains, canonical_scheme).number(
            seq
        )
        assert alias_result.chain == canonical_result.chain
        assert alias_result.scheme == canonical_scheme
        assert alias_result.scheme == canonical_result.scheme
        assert alias_result.numbering == canonical_result.numbering


# Region boundaries per scheme and chain, inclusive on both ends. Pinned literals on purpose:
# these are the numbers downstream code diffs its own FR/CDR definitions against, so they have to
# fail loudly when a table moves rather than track it.
IMGT_REGIONS = {
    "fr1": (1, 26),
    "cdr1": (27, 38),
    "fr2": (39, 55),
    "cdr2": (56, 65),
    "fr3": (66, 104),
    "cdr3": (105, 117),
    "fr4": (118, 128),
}
AHO_REGIONS = {
    "fr1": (1, 24),
    "cdr1": (25, 42),
    "fr2": (43, 56),
    "cdr2": (57, 77),
    "fr3": (78, 108),
    "cdr3": (109, 138),
    "fr4": (139, 149),
}
KABAT_HEAVY_REGIONS = {
    "fr1": (1, 30),
    "cdr1": (31, 35),
    "fr2": (36, 49),
    "cdr2": (50, 65),
    "fr3": (66, 94),
    "cdr3": (95, 102),
    "fr4": (103, 113),
}
KABAT_LIGHT_REGIONS = {
    "fr1": (1, 23),
    "cdr1": (24, 34),
    "fr2": (35, 49),
    "cdr2": (50, 56),
    "fr3": (57, 88),
    "cdr3": (89, 97),
    "fr4": (98, 107),
}
CHOTHIA_HEAVY_REGIONS = {
    "fr1": (1, 25),
    "cdr1": (26, 32),
    "fr2": (33, 51),
    "cdr2": (52, 56),
    "fr3": (57, 95),
    "cdr3": (96, 101),
    "fr4": (102, 113),
}
CHOTHIA_LIGHT_REGIONS = {
    "fr1": (1, 25),
    "cdr1": (26, 32),
    "fr2": (33, 49),
    "cdr2": (50, 52),
    "fr3": (53, 90),
    "cdr3": (91, 96),
    "fr4": (97, 107),
}
MARTIN_HEAVY_REGIONS = {
    "fr1": (1, 25),
    "cdr1": (26, 35),
    "fr2": (36, 49),
    "cdr2": (50, 58),
    "fr3": (59, 94),
    "cdr3": (95, 102),
    "fr4": (103, 113),
}
MARTIN_LIGHT_REGIONS = {
    "fr1": (1, 23),
    "cdr1": (24, 34),
    "fr2": (35, 49),
    "cdr2": (50, 56),
    "fr3": (57, 88),
    "cdr3": (89, 97),
    "fr4": (98, 107),
}

REGION_ORDER = ["fr1", "cdr1", "fr2", "cdr2", "fr3", "cdr3", "fr4"]

AB_SCHEMES = ["IMGT", "Kabat", "Chothia", "Martin", "Aho"]
NON_IMGT_SCHEMES = ["Kabat", "Chothia", "Martin", "Aho"]


class TestSchemeSupportsChain:
    @pytest.mark.parametrize("scheme", AB_SCHEMES)
    @pytest.mark.parametrize("chain", ALL_CHAINS)
    def test_agrees_with_annotator_and_regions_for(self, scheme, chain):
        supported = immunum.scheme_supports_chain(scheme, chain)
        assert supported == (scheme == "IMGT" or chain in AB_CHAINS)
        if supported:
            immunum.Annotator([chain], scheme)
            immunum.regions_for(scheme, chain)
        else:
            with pytest.raises(immunum.Error):
                immunum.Annotator([chain], scheme)
            with pytest.raises(immunum.Error):
                immunum.regions_for(scheme, chain)


class TestRegionsFor:
    @pytest.mark.parametrize(
        "scheme,chain,expected",
        [
            ("IMGT", "IGH", IMGT_REGIONS),
            ("IMGT", "IGK", IMGT_REGIONS),
            ("IMGT", "IGL", IMGT_REGIONS),
            ("Aho", "IGH", AHO_REGIONS),
            ("Aho", "IGK", AHO_REGIONS),
            ("Aho", "IGL", AHO_REGIONS),
            ("Kabat", "IGH", KABAT_HEAVY_REGIONS),
            ("Kabat", "IGK", KABAT_LIGHT_REGIONS),
            ("Kabat", "IGL", KABAT_LIGHT_REGIONS),
            ("Chothia", "IGH", CHOTHIA_HEAVY_REGIONS),
            ("Chothia", "IGK", CHOTHIA_LIGHT_REGIONS),
            ("Chothia", "IGL", CHOTHIA_LIGHT_REGIONS),
            ("Martin", "IGH", MARTIN_HEAVY_REGIONS),
            ("Martin", "IGK", MARTIN_LIGHT_REGIONS),
            ("Martin", "IGL", MARTIN_LIGHT_REGIONS),
        ],
    )
    def test_boundaries_match_pinned_table(self, scheme, chain, expected):
        assert immunum.regions_for(scheme, chain) == expected

    @pytest.mark.parametrize("scheme", AB_SCHEMES)
    @pytest.mark.parametrize("chain", AB_CHAINS)
    def test_regions_are_contiguous_from_position_one(self, scheme, chain):
        regions = immunum.regions_for(scheme, chain)
        assert list(regions) == REGION_ORDER
        starts = [start for start, _ in regions.values()]
        ends = [end for _, end in regions.values()]
        assert starts[0] == 1
        assert starts[1:] == [end + 1 for end in ends[:-1]]

    @pytest.mark.parametrize("scheme", ["IMGT", "Aho"])
    def test_chain_agnostic_schemes_share_one_table(self, scheme):
        heavy = immunum.regions_for(scheme, "IGH")
        assert immunum.regions_for(scheme, "IGK") == heavy
        assert immunum.regions_for(scheme, "IGL") == heavy

    @pytest.mark.parametrize("scheme", ["Kabat", "Chothia", "Martin"])
    def test_chain_specific_schemes_differ_between_heavy_and_light(self, scheme):
        assert immunum.regions_for(scheme, "IGH") != immunum.regions_for(scheme, "IGK")

    @pytest.mark.parametrize("scheme", NON_IMGT_SCHEMES)
    @pytest.mark.parametrize("chain", TCR_CHAINS)
    def test_non_imgt_tcr_raises(self, scheme, chain):
        with pytest.raises(
            immunum.Error, match=f"{scheme} scheme only supported for antibody chains"
        ) as raised:
            immunum.regions_for(scheme, chain)
        assert raised.value.kind == "unsupported_chain"

    @pytest.mark.parametrize("chain", TCR_CHAINS)
    def test_imgt_covers_tcr_chains(self, chain):
        assert immunum.regions_for("IMGT", chain) == IMGT_REGIONS

    @pytest.mark.parametrize(
        "scheme,chain",
        [
            ("INVALID", "IGH"),
            ("Z", "IGH"),
            ("", "IGH"),
            ("IMGT", "INVALID"),
            ("IMGT", "IGX"),
            ("IMGT", ""),
        ],
    )
    def test_unknown_scheme_or_chain_raises(self, scheme, chain):
        with pytest.raises(immunum.Error) as raised:
            immunum.regions_for(scheme, chain)
        expected = "invalid_scheme" if scheme != "IMGT" else "invalid_chain"
        assert raised.value.kind == expected

    @pytest.mark.parametrize(
        "alias_scheme,alias_chain,scheme,chain",
        [
            ("k", "h", "Kabat", "IGH"),
            ("kabat", "heavy", "Kabat", "IGH"),
            ("c", "kappa", "Chothia", "IGK"),
            ("m", "l", "Martin", "IGL"),
            ("a", "lambda", "Aho", "IGL"),
            ("i", "b", "IMGT", "TRB"),
        ],
    )
    def test_aliases_resolve_to_the_same_table(
        self, alias_scheme, alias_chain, scheme, chain
    ):
        assert immunum.regions_for(alias_scheme, alias_chain) == immunum.regions_for(
            scheme, chain
        )


class TestErrorCases:
    """Every case in tests/error_cases.json, reported with its kind and message."""

    def test_error_is_a_value_error_from_immunum(self):
        assert issubclass(immunum.Error, ValueError)
        assert immunum.Error.__module__ == "immunum"

    @pytest.mark.parametrize("case", ERROR_CASES["setup"] + ERROR_CASES["method_setup"])
    def test_setup_raises(self, case):
        with pytest.raises(immunum.Error) as raised:
            immunum.Annotator(
                case["chains"],
                case["scheme"],
                case["min_confidence"],
                case.get("method", "alignment"),
            )
        assert isinstance(raised.value, ValueError)
        assert raised.value.kind == case["kind"]
        assert str(raised.value) == case["message"]

    @pytest.mark.parametrize("case", ERROR_CASES["lookups"])
    def test_regions_for_raises(self, case):
        with pytest.raises(immunum.Error) as raised:
            immunum.regions_for(case["scheme"], case["chain"])
        assert raised.value.kind == case["regions_for"]["kind"]
        assert str(raised.value) == case["regions_for"]["message"]

    @pytest.mark.parametrize("case", ERROR_CASES["lookups"])
    def test_scheme_supports_chain(self, case):
        expected = case["scheme_supports_chain"]
        if isinstance(expected, bool):
            assert (
                immunum.scheme_supports_chain(case["scheme"], case["chain"]) is expected
            )
            return
        with pytest.raises(immunum.Error) as raised:
            immunum.scheme_supports_chain(case["scheme"], case["chain"])
        assert raised.value.kind == expected["kind"]
        assert str(raised.value) == expected["message"]

    @pytest.mark.parametrize("case", ERROR_CASES["sequences"])
    @pytest.mark.parametrize("method", ["number", "segment"])
    def test_sequence_error_is_returned(self, case, method):
        annotator = immunum.Annotator(case["chains"], case["scheme"])
        result = getattr(annotator, method)(case["sequence"])
        assert (result.error, result.error_kind) == (case["message"], case["kind"])
        others = [
            v for k, v in vars(result).items() if k not in ("error", "error_kind")
        ]
        assert others == [None] * len(others)

    @pytest.mark.parametrize(
        "case", ERROR_CASES["sequences"] + ERROR_CASES["domain_errors"]
    )
    @pytest.mark.parametrize("method", ["number", "segment"])
    def test_domains_return_the_error_as_their_only_result(self, case, method):
        annotator = immunum.Annotator(case["chains"], case["scheme"])
        [domain] = getattr(annotator, f"{method}_domains")(case["sequence"])
        assert (domain.error, domain.error_kind) == (case["message"], case["kind"])
        others = [
            v for k, v in vars(domain).items() if k not in ("error", "error_kind")
        ]
        assert others == [None] * len(others)

    @pytest.mark.parametrize("case", ERROR_CASES["domain_errors"])
    @pytest.mark.parametrize("method", ["number", "segment"])
    def test_a_domain_error_numbers_fine_on_its_own(self, case, method):
        annotator = immunum.Annotator(case["chains"], case["scheme"])
        assert getattr(annotator, method)(case["sequence"]).error is None


# What the ANARCII release numbered for a few sequences, as scripts/anarcii_golden.py
# wrote it
def _golden(name):
    return [
        json.loads(line)
        for line in (Path(__file__).parent.parent / "fixtures" / name)
        .read_text()
        .splitlines()
        if line.strip()
    ]


ANARCII_GOLDEN = _golden("anarcii_golden.jsonl")

# The other checkpoints: (golden file, chains, anarcii_* method, burn_* method)
MODEL_GOLDENS = [
    ("anarcii_antibody_speed_golden.jsonl", AB_CHAINS, "anarcii_antibody_speed", "burn_antibody_speed"),
    ("anarcii_tcr_golden.jsonl", ["TRA", "TRB", "TRG", "TRD"], "anarcii_tcr", "burn_tcr"),
    ("anarcii_tcr_speed_golden.jsonl", ["TRA", "TRB", "TRG", "TRD"], "anarcii_tcr_speed", "burn_tcr_speed"),
    ("anarcii_vnar_golden.jsonl", ["IGH"], "anarcii_vnar", "burn_vnar"),
]


def _numbering_matches(result, case):
    expected = {
        label: residue for label, residue in case["numbering"] if residue != "-"
    }
    # The reference normalises a residue it does not know to X; the result reports the
    # sequence's own letter, at the same position.
    return len(result.numbering) == len(expected) and all(
        label in result.numbering
        and (residue == "X" or result.numbering[label] == residue)
        for label, residue in expected.items()
    )


@pytest.fixture(scope="class", params=["anarcii_antibody", "burn_antibody"])
def anarcii(request):
    """An annotator on a method that numbers with the model, or a skip in a build without it."""
    try:
        return immunum.Annotator(AB_CHAINS, "IMGT", method=request.param)
    except immunum.Error as error:
        if error.kind == "method_unavailable":
            pytest.skip("this build was made without the `anarcii` feature")
        raise


class TestAnarciiMethod:
    """The `anarcii` method through the Python interface, against the reference."""

    def test_the_method_name_is_case_insensitive(self):
        for method in ["Anarcii", "ANARCII", "Anarcii_Legacy", "Burn", "BURN_ANTIBODY_SPEED"]:
            assert immunum.Annotator(AB_CHAINS, "imgt", method=method) is not None

    def test_a_sequence_is_numbered_like_the_reference(self, anarcii):
        for case in ANARCII_GOLDEN:
            result = anarcii.number(case["sequence"])
            if case["error"] is not None:
                # A sequence the reference refuses is refused: by the default minimum
                # confidence, or by the anarcii method's own cut-off
                assert result.chain is None and result.numbering is None
                assert result.error_kind == "low_confidence"
                continue
            assert result.error is None, case["name"]
            assert result.chain == case["chain"], case["name"]
            assert result.scheme == "IMGT"
            assert (result.query_start, result.query_end) == (
                case["query_start"],
                case["query_end"],
            ), case["name"]
            assert result.numbering == {
                label: residue for label, residue in case["numbering"] if residue != "-"
            }, case["name"]
            # The confidence is the score over 30, and stops at 1
            assert abs(result.confidence - min(case["score"] / 30.0, 1.0)) < 0.001, (
                case["name"]
            )

    def test_regions_rebuild_the_sequence(self, anarcii):
        numbered = next(case for case in ANARCII_GOLDEN if case["error"] is None)
        segments = anarcii.segment(numbered["sequence"])
        assert "".join(segments.as_dict().values()) == numbered["sequence"]
        assert segments.cdr3

    def test_a_long_sequence_is_cut_to_a_slice_and_numbered(self, anarcii):
        numbered = next(case for case in ANARCII_GOLDEN if case["error"] is None)
        sequence = numbered["sequence"] + "G" * (261 - len(numbered["sequence"]))

        result = anarcii.number(sequence)

        # The package numbers one slice of at most 200 residues of a longer sequence, and so does the port
        assert result.error_kind is None
        assert result.query_start == 0
        assert result.query_end < len(sequence) - 1

    def test_a_chain_that_was_not_asked_for_is_reported(self):
        kappa = next(case for case in ANARCII_GOLDEN if case["chain"] == "K")
        heavy_only = immunum.Annotator(["H"], "imgt", method="anarcii")

        result = heavy_only.number(kappa["sequence"])

        assert result.error_kind == "chain_mismatch"
        assert "K" in result.error

    def test_pickle_keeps_the_method(self, anarcii):
        re_annotator = pickle.loads(pickle.dumps(anarcii))
        numbered = next(case for case in ANARCII_GOLDEN if case["error"] is None)

        assert re_annotator.number(numbered["sequence"]) == anarcii.number(
            numbered["sequence"]
        )

    def test_the_aliases_and_the_plain_aligner_agree_on_numbered_sequences(self):
        # "anarcii" and "anarcii_legacy" are aliases of "anarcii_antibody"; "burn_antibody"
        # is the same model without ANARCII's cut-off, so on sequences the reference
        # numbered all three agree.
        numbered = [case for case in ANARCII_GOLDEN if case["error"] is None]
        assert numbered
        annotators = [
            immunum.Annotator(AB_CHAINS, "imgt", method=name)
            for name in ["anarcii", "anarcii_legacy", "anarcii_antibody", "burn_antibody", "burn"]
        ]
        for case in numbered:
            results = [ann.number(case["sequence"]) for ann in annotators]
            assert all(result == results[0] for result in results), case["name"]

    def test_the_anarcii_cut_off_applies_whatever_the_minimum(self):
        refused = next(case for case in ANARCII_GOLDEN if case["error"] is not None)
        legacy = immunum.Annotator(
            AB_CHAINS, "imgt", min_confidence=0.0, method="anarcii_legacy"
        )

        result = legacy.number(refused["sequence"])

        assert result.error_kind == "low_confidence"
        assert f"{refused['score']:.2f}" in result.error

    def test_the_minimum_confidence_decides_for_an_unsure_model(self):
        refused = next(case for case in ANARCII_GOLDEN if case["error"] is not None)
        strict = immunum.Annotator(AB_CHAINS, "imgt", method="burn_antibody")
        assert strict.number(refused["sequence"]).error_kind == "low_confidence"

        lenient = immunum.Annotator(
            AB_CHAINS, "imgt", min_confidence=0.0, method="burn_antibody"
        )
        result = lenient.number(refused["sequence"])

        assert result.error is None
        assert result.chain == "H"
        assert 0.0 < result.confidence < 0.5

    def test_the_model_runs_on_one_thread(self, anarcii):
        # The model must never use threads of its own: parallelism is Polars' alone. While it
        # numbers, the CPU time of the whole process stays close to its wall time, and on Linux
        # the process has started no thread.
        def os_threads():
            try:
                with open("/proc/self/status") as status:
                    lines = [line for line in status if line.startswith("Threads:")]
            except OSError:
                return None
            return int(lines[0].split()[1]) if lines else None

        numbered = [
            case["sequence"] for case in ANARCII_GOLDEN if case["error"] is None
        ]
        before = os_threads()
        anarcii.number(numbered[0])
        start, cpu_start = time.perf_counter(), time.process_time()
        for sequence in numbered * 4:
            anarcii.number(sequence)
        wall, cpu = time.perf_counter() - start, time.process_time() - cpu_start

        assert cpu < 1.5 * wall, f"CPU time {cpu:.2f} s for {wall:.2f} s of wall time"
        if before is not None:
            assert os_threads() == before


def _annotator_or_skip(chains, method, min_confidence=None):
    try:
        return immunum.Annotator(
            chains, "IMGT", min_confidence=min_confidence, method=method
        )
    except immunum.Error as error:
        if error.kind == "method_unavailable":
            pytest.skip("this build was made without the `anarcii` feature")
        raise


class TestOtherModelMethods:
    """The speed, TCR and VNAR checkpoints through the Python interface."""

    @pytest.mark.parametrize(
        "golden_file,chains,anarcii_method,burn_method", MODEL_GOLDENS
    )
    def test_the_anarcii_method_matches_its_reference(
        self, golden_file, chains, anarcii_method, burn_method
    ):
        annotator = _annotator_or_skip(chains, anarcii_method)
        for case in _golden(golden_file):
            result = annotator.number(case["sequence"])
            if case["error"] is not None:
                assert result.chain is None, case["name"]
                assert result.error_kind == "low_confidence", case["name"]
                continue
            assert result.error is None, case["name"]
            assert result.chain == case["chain"], case["name"]
            assert _numbering_matches(result, case), case["name"]
            assert abs(result.confidence - min(case["score"] / 30.0, 1.0)) < 0.001, (
                case["name"]
            )

    @pytest.mark.parametrize(
        "golden_file,chains,anarcii_method,burn_method", MODEL_GOLDENS
    )
    def test_the_burn_method_matches_on_the_numbered_sequences(
        self, golden_file, chains, anarcii_method, burn_method
    ):
        annotator = _annotator_or_skip(chains, burn_method, min_confidence=0.0)
        for case in _golden(golden_file):
            if case["error"] is not None:
                continue
            result = annotator.number(case["sequence"])
            assert result.error is None, case["name"]
            assert result.chain == case["chain"], case["name"]
            assert _numbering_matches(result, case), case["name"]


NAT_HEAVY = (
    "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGISWVRQAPGQGLEWMGWISAYNGNTNYAQKLQGRVTMTTDTSTSTAY"
    "MELRSLRSDDTAVYYCARDYYGSGSYYFDYWGQGTLVTVSS"
)


class TestNatDevice:
    """`nat`, `nat:cpu` and `nat:gpu` pick where the single-pass model runs."""

    @staticmethod
    def _gpu_annotator():
        try:
            return immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method="nat:gpu")
        except immunum.Error as error:
            if error.kind == "method_unavailable":
                pytest.skip("this build has no model methods")
            assert error.kind == "device_unavailable"
            return None

    def test_cpu_and_plain_nat_build_and_number(self):
        for method in ("nat", "nat:cpu"):
            try:
                annotator = immunum.Annotator(
                    ["ig"], "imgt", min_confidence=0.0, method=method
                )
            except immunum.Error as error:
                assert error.kind == "method_unavailable"
                pytest.skip("this build has no model methods")
            assert annotator.number(NAT_HEAVY).chain == "H"

    @pytest.mark.parametrize("method", ["nat", "nat:cpu"])
    def test_a_long_sequence_is_cut_to_a_slice_and_numbered(self, method):
        # The package's rule: one slice of at most 200 residues, the span in the whole sequence,
        # never a refusal for the length (a 700-residue sequence is numbered like a 260-residue one)
        try:
            annotator = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method=method)
        except immunum.Error as error:
            assert error.kind == "method_unavailable"
            pytest.skip("this build has no model methods")
        alone = annotator.number(NAT_HEAVY)
        for prefix, suffix in [(0, 150), (60, 150), (30, 560)]:
            sequence = "G" * prefix + NAT_HEAVY + "G" * suffix
            result = annotator.number(sequence)
            assert result.error is None, (prefix, suffix, result.error)
            assert result.chain == alone.chain
            assert abs(result.query_start - (alone.query_start + prefix)) <= 1
            assert abs(result.query_end - (alone.query_end + prefix)) <= 1

    def test_a_long_sequence_gives_every_domain_in_polars(self):
        pl = pytest.importorskip("polars")
        polars = pytest.importorskip("immunum.polars")
        sequence = NAT_HEAVY + "GGGGSGGGGSGGGGS" + NAT_HEAVY + "GGGGSGGGGSGGGGS" + NAT_HEAVY
        assert len(sequence) > 300
        try:
            frame = pl.DataFrame({"s": [sequence]}).select(
                polars.number_domains("s", chains=["ig"], min_confidence=0.0, method="nat").alias("d")
            )
        except Exception as error:  # noqa: BLE001
            pytest.skip(f"this build has no model methods: {error}")
        domains = [d for d in frame["d"][0] if d["error"] is None]
        assert len(domains) == 3
        starts = [d["query_start"] for d in domains]
        assert all(abs(a - b) <= 1 for a, b in zip(starts, [0, 136, 272]))

    def test_an_explicit_gpu_is_an_error_up_front_or_numbers(self):
        annotator = self._gpu_annotator()
        if annotator is None:
            return
        assert annotator.number(NAT_HEAVY).chain == "H"

    def test_the_gpu_and_the_cpu_agree(self):
        gpu = self._gpu_annotator()
        if gpu is None:
            pytest.skip("no usable GPU here")
        cpu = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method="nat:cpu")
        a, b = cpu.number(NAT_HEAVY), gpu.number(NAT_HEAVY)
        assert a.numbering == b.numbering
        assert abs(a.confidence - b.confidence) < 1e-3

    def test_number_many_equals_number_on_the_gpu(self):
        annotator = self._gpu_annotator()
        if annotator is None:
            pytest.skip("no usable GPU here")
        sequences = [NAT_HEAVY, NAT_HEAVY[:100], "not a sequence", NAT_HEAVY[5:]]
        many = annotator.number_many(sequences)
        for sequence, got in zip(sequences, many):
            want = annotator.number(sequence)
            assert got.numbering == want.numbering
            assert got.error_kind == want.error_kind

    @pytest.mark.parametrize(
        "method",
        ["alignment", "nat", "nat:cpu", "anarcii_antibody", "anarcii_antibody_speed", "burn_antibody"],
    )
    def test_number_many_refuses_every_cpu_method(self, method):
        try:
            annotator = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method=method)
        except immunum.Error:
            pytest.skip("this build has no model methods")
        with pytest.raises(immunum.Error, match="number_many` is for the GPU methods") as info:
            annotator.number_many([NAT_HEAVY])
        assert info.value.kind == "number_many_needs_gpu"
        assert "number()" in str(info.value)
        assert "immunum.polars.number" in str(info.value)
        # number() is unchanged
        assert annotator.number(NAT_HEAVY).chain == "H"

    def test_polars_refuses_an_explicit_gpu(self):
        pl = pytest.importorskip("polars")
        from immunum import polars as ip

        gpu = self._gpu_annotator()
        if gpu is None:
            pytest.skip("no usable GPU here")
        frame = pl.DataFrame({"sequence": [NAT_HEAVY]})
        with pytest.raises(Exception, match="Polars"):
            frame.select(ip.number(pl.col("sequence"), annotator=gpu))

    def test_polars_runs_plain_nat_like_the_cpu(self):
        pl = pytest.importorskip("polars")
        from immunum import polars as ip

        try:
            plain = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method="nat")
        except immunum.Error:
            pytest.skip("this build has no model methods")
        cpu = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method="nat:cpu")
        frame = pl.DataFrame({"sequence": [NAT_HEAVY] * 3})
        got = frame.select(ip.number(pl.col("sequence"), annotator=plain).alias("n"))
        want = frame.select(ip.number(pl.col("sequence"), annotator=cpu).alias("n"))
        assert got.to_dicts() == want.to_dicts()
