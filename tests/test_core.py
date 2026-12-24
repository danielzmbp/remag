"""Focused tests for top-level pipeline orchestration."""

from argparse import Namespace
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.mark.parametrize("graph_minimum", [1000, 3000])
def test_filtering_receives_save_filtered_contigs_flag(tmp_path, graph_minimum):
    """Core forwards the save-filtered-contigs request to filtering."""
    from remag.core import main

    args = Namespace(
        output=str(tmp_path / "out"),
        verbose=False,
        fasta=str(tmp_path / "contigs.fasta"),
        min_contig_length=1000,
        graph_min_contig_length=graph_minimum,
        hyenadna_batch_size=256,
        save_filtered_contigs=True,
        skip_bacterial_filter=False,
        filter_only=True,
        keep_intermediate=False,
    )

    with (
        patch(
            "remag.core.filter_bacterial_contigs", return_value=args.fasta
        ) as mock_filter,
        patch("remag.core.get_features") as features,
        patch("remag.core.cluster_contigs") as cluster,
        patch("remag.core.rescue_fragmented_bins") as rescue,
    ):
        main(args)
        features.assert_not_called()
        cluster.assert_not_called()
        rescue.assert_not_called()

    mock_filter.assert_called_once_with(
        args.fasta,
        args.output,
        min_contig_length=args.min_contig_length,
        hyenadna_batch_size=args.hyenadna_batch_size,
        save_filtered_contigs=True,
    )


def test_annotation_failure_stops_pipeline(tmp_path):
    from remag.core import main

    args = Namespace(
        output=str(tmp_path),
        fasta=str(tmp_path / "input.fa"),
        verbose=False,
        skip_bacterial_filter=True,
        min_contig_length=1,
        num_augmentations=1,
        cores=1,
        bam=None,
        tsv=None,
    )
    clusters = pd.DataFrame({"contig": ["c"], "cluster": ["bin_0"]})
    with (
        patch("remag.core.setup_logging"),
        patch("remag.core.get_features", return_value=(pd.DataFrame([[1]]), {})),
        patch("remag.core.train_siamese_network"),
        patch("remag.core.generate_embeddings"),
        patch(
            "remag.core.load_or_generate_gene_mappings",
            side_effect=RuntimeError("annotation failed"),
        ),
        patch("remag.core.cluster_contigs", return_value=(clusters, None)) as cluster,
        patch("remag.core.rescue_fragmented_bins") as rescue,
        patch("remag.core.save_clusters_as_fasta") as save,
    ):
        with pytest.raises(SystemExit) as caught:
            main(args)

    assert caught.value.code == 1
    cluster.assert_not_called()
    rescue.assert_not_called()
    save.assert_not_called()
    assert not (tmp_path / "core_gene_duplication_results.json").exists()


def test_filter_failure_stops_pipeline(tmp_path):
    from remag.core import main

    args = Namespace(
        output=str(tmp_path / "out"),
        fasta=str(tmp_path / "input.fa"),
        verbose=False,
        skip_bacterial_filter=False,
        filter_only=True,
        min_contig_length=1000,
        bam=None,
        tsv=None,
    )
    with (
        patch(
            "remag.core.filter_bacterial_contigs",
            side_effect=RuntimeError("classifier failed"),
        ),
        patch("remag.core.get_features") as features,
    ):
        with pytest.raises(SystemExit) as caught:
            main(args)

    assert caught.value.code == 1
    features.assert_not_called()
